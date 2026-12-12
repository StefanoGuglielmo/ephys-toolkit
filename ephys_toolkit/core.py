from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_BEHAVIOR_FPS = 30.02
DEFAULT_WINDOW_S = 3.0
DEFAULT_MIN_WINDOW_S = 0.5
DEFAULT_BLOCK_S = 30.0

SYNC_EDGE_MARGIN_S = 0.5
SEGMENT = 0
MUA_DIRNAME = "mua"


DEFAULT_EPOCH_TYPE = "from_start"
TIMESTAMPS_FILE = "video_timestamps.csv"
MAX_CLOCK_DEVIATION = 0.02


def read_csv_auto(path) -> pd.DataFrame:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as fh:
        header = fh.readline()

    sep = max(("\t", ";", ","), key=header.count) if any(s in header for s in ("\t", ";", ",")) else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resolve_mouse_dir(path) -> Path:
    path = Path(path)
    return path.parent if path.name.lower() == "processed" else path


def find_processed_lfp(mouse_dir) -> Path | None:
    cand = resolve_mouse_dir(mouse_dir) / "processed" / "lfp"
    return cand if cand.is_dir() else None


def find_processed_spike(mouse_dir) -> Path | None:
    cand = resolve_mouse_dir(mouse_dir) / "processed" / "spike"
    return cand if cand.is_dir() else None


def find_saved_detection(mouse_dir) -> Path | None:
    cand = resolve_mouse_dir(mouse_dir) / "processed" / MUA_DIRNAME
    return cand if (cand / "mua_events.npz").exists() else None


def load_recording(folder):
    import spikeinterface as si
    return si.load(Path(folder))


def load_metadata(lfp_dir) -> tuple[dict, Path | None]:
    lfp_dir = Path(lfp_dir)
    for cand in (lfp_dir / "meta.json",
                 lfp_dir.parent / "preprocessing_metadata.json",
                 lfp_dir.parent / "lfp_metadata.json"):
        if cand.exists():
            try:
                meta = json.loads(cand.read_text())
            except json.JSONDecodeError:
                continue
            if "synchronization" in meta or "anatomical_assignment" in meta:
                return meta, cand
    return {}, None


def channel_regions(channels: list[str], meta: dict) -> dict[str, str]:
    anat = meta.get("anatomical_assignment", {})
    out = {c: "other" for c in channels}
    assignment = anat.get("regions")
    if assignment is None:
        assignment = {key[:-len("_channels")].upper(): chs for key, chs in anat.items() if key.endswith("_channels")}
    for region, chs in assignment.items():
        for c in chs:
            if c in out:
                out[c] = region
    return out


def region_names(regions: dict) -> list[str]:
    return list(dict.fromkeys(r for r in regions.values() if r and r != "other"))


def default_lfp_sources(channels: list[str], regions: dict) -> list[str]:
    return region_names(regions) or list(channels[:2])


FPS_COLUMNS = ("fps", "video_fps", "frame_rate")


def read_led_info(path) -> tuple[int, float | None]:
    df = read_csv_auto(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "frame" not in cols:
        raise ValueError(f"LED_info.csv has no 'Frame' column (found: {list(df.columns)}).")
    fps = None
    for key in FPS_COLUMNS:
        if key in cols:
            v = pd.to_numeric(df[cols[key]], errors="coerce").iloc[0]
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"LED_info.csv: '{cols[key]}' must be a positive number (found {df[cols[key]].iloc[0]!r}).")
            fps = float(v)
            break
    return int(df[cols["frame"]].iloc[0]), fps


def read_led_frame(path) -> int:
    return read_led_info(path)[0]


def read_led_frames(path) -> np.ndarray:
    df = read_csv_auto(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "frame" not in cols:
        raise ValueError(f"LED_info.csv has no 'Frame' column (found: {list(df.columns)}).")
    v = pd.to_numeric(df[cols["frame"]], errors="coerce").dropna().to_numpy()
    if len(v) > 1 and np.any(np.diff(v) <= 0):
        raise ValueError("LED_info.csv: the LED frames must be in increasing order.")
    return v.astype(np.int64)


def read_video_timestamps(path) -> tuple[np.ndarray, np.ndarray]:
    df = read_csv_auto(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    tcol = next((cols[k] for k in ("time_s", "timestamp_s", "timestamp", "time") if k in cols), None)
    if tcol is None:
        raise ValueError(f"{Path(path).name} needs a 'time_s' column (found: {list(df.columns)}).")
    t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    f = (pd.to_numeric(df[cols["frame"]], errors="coerce").to_numpy(float) if "frame" in cols
         else np.arange(len(df), dtype=float))
    ok = np.isfinite(t) & np.isfinite(f)
    f, t = f[ok], t[ok]
    if len(t) < 2 or np.any(np.diff(f) <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError(f"{Path(path).name}: frames and times must both increase.")
    return f, t


def _interp(x, xp, fp):
    shape = np.shape(x)
    x = np.atleast_1d(np.asarray(x, float))
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y.reshape(shape)


@dataclass
class VideoClock:
    """Video frame <-> seconds since the (first) LED onset in the processed recording.

    t(frame) = offset + scale * (c(frame) - c(led_frame)), with c the camera clock: frame / fps, or the
    per-frame timestamps when given. scale and offset come from a fit to the LED events seen by both
    systems; with one event they are 1 and 0.
    """
    led_frame: int
    fps: float
    scale: float = 1.0
    offset: float = 0.0
    ts_frames: np.ndarray | None = None
    ts_times: np.ndarray | None = None
    report: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    @property
    def uniform(self) -> bool:
        return self.ts_frames is None and self.scale == 1.0 and self.offset == 0.0

    def _cam(self, f):
        f = np.asarray(f, float)
        return f / self.fps if self.ts_frames is None else _interp(f, self.ts_frames, self.ts_times)

    def frame_to_time(self, f):
        if self.uniform:
            return (np.asarray(f, float) - self.led_frame) / self.fps
        return self.offset + self.scale * (self._cam(f) - self._cam(self.led_frame))

    def time_to_frame(self, t):
        if self.uniform:
            return np.asarray(t, float) * self.fps + self.led_frame
        c = self._cam(self.led_frame) + (np.asarray(t, float) - self.offset) / self.scale
        return c * self.fps if self.ts_frames is None else _interp(c, self.ts_times, self.ts_frames)


def fit_video_clock(led_frames, events_s, fps: float, timestamps=None, max_dev: float = MAX_CLOCK_DEVIATION) -> VideoClock:
    led_frames = np.asarray(led_frames, np.int64)
    events_s = np.asarray(events_s if events_s is not None else [0.0], float)
    ts_f, ts_t = timestamps if timestamps is not None else (None, None)
    clock = VideoClock(int(led_frames[0]), float(fps), ts_frames=ts_f, ts_times=ts_t)
    rep = {"video_sync_mode": "single LED event" + (", frame timestamps" if ts_f is not None else ""),
           "video_sync_n_events": 1, "video_clock_scale": 1.0, "video_clock_offset_ms": 0.0, "video_sync_residual_ms": np.nan}
    n_v, n_e = len(led_frames), len(events_s)
    if n_v > 1 or n_e > 1:
        if n_v != n_e:
            clock.warnings.append(f"{n_v} LED events in LED_info.csv but {n_e} in the recording: they cannot be paired, so "
                                  "only the first one is used and clock drift is NOT corrected.")
        else:
            x = clock._cam(led_frames) - clock._cam(led_frames[0])
            y = events_s - events_s[0]
            scale, offset = np.polyfit(x, y, 1)
            frame_s = 1.0 / fps
            if abs(scale - 1) > max_dev:
                clock.warnings.append(f"The LED events give a video clock {100 * (scale - 1):+.2f}% off the recording clock: "
                                      "the events are probably not paired correctly (or the fps is wrong). Drift NOT corrected.")
            else:
                clock.scale, clock.offset = float(scale), float(offset)
                res = y - (offset + scale * x)
                rep.update(video_sync_mode=f"{n_v} LED events" + (", frame timestamps" if ts_f is not None else ""),
                           video_sync_n_events=n_v, video_clock_scale=float(scale),
                           video_camera_drift_ppm=1e6 * (1 / float(scale) - 1), video_clock_offset_ms=1e3 * float(offset),
                           video_sync_residual_ms=1e3 * float(np.max(np.abs(res))) if n_v > 2 else np.nan)
                if n_v > 2 and np.max(np.abs(res)) > 1.5 * frame_s:
                    clock.warnings.append(f"LED events deviate up to {1e3 * np.max(np.abs(res)):.0f} ms from a straight-line "
                                          "clock fit (> 1.5 frames): check for dropped frames or a missed LED event.")
    last = led_frames[-1] if n_v > 1 else (ts_f[-1] if ts_f is not None else None)
    if last is not None and not clock.uniform:
        rep["video_sync_correction_at_last_event_ms"] = 1e3 * float(
            clock.frame_to_time(last) - (last - clock.led_frame) / fps)
    rep["video_fps_effective"] = float(fps / clock.scale) if ts_f is None else float(
        (len(ts_t) - 1) / (ts_t[-1] - ts_t[0]) / clock.scale)
    clock.report = rep
    return clock


def load_video_clock(mouse_dir, fps: float, led_frame: int | None = None, meta: dict | None = None,
                     log=print) -> VideoClock | None:
    mouse_dir = resolve_mouse_dir(mouse_dir)
    led_path = mouse_dir / "LED_info.csv"
    frames = read_led_frames(led_path) if led_path.exists() else np.zeros(0, np.int64)
    if led_frame is None and not len(frames):
        return None
    extra = []
    if led_frame is not None and (not len(frames) or int(led_frame) != int(frames[0])):
        if len(frames) > 1:
            extra.append(f"The LED frame given ({led_frame}) differs from LED_info.csv ({frames[0]}): "
                         "only that frame is used, clock drift NOT corrected.")
        frames = np.array([int(led_frame)])
    if meta is None:
        spike_dir = find_processed_spike(mouse_dir)
        meta = load_metadata(spike_dir)[0] if spike_dir is not None else {}
    events = meta.get("synchronization", {}).get("events_s")
    ts_path = mouse_dir / TIMESTAMPS_FILE
    ts = read_video_timestamps(ts_path) if ts_path.exists() else None
    clock = fit_video_clock(frames, events if len(frames) > 1 else None, fps, ts)
    clock.warnings = extra + clock.warnings
    r = clock.report
    if not clock.uniform:
        log(f"Video clock: {r['video_sync_mode']}, camera {abs(r.get('video_camera_drift_ppm', 0)):.0f} ppm "
            f"{'fast' if r.get('video_camera_drift_ppm', 0) > 0 else 'slow'}, effective {r['video_fps_effective']:.4f} fps"
            + (f", correction {r['video_sync_correction_at_last_event_ms']:+.0f} ms at the last event"
               if "video_sync_correction_at_last_event_ms" in r else ""))
    return clock


def read_scorer(path, fps: float = DEFAULT_BEHAVIOR_FPS) -> pd.DataFrame:
    df = read_csv_auto(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "label" not in df.columns:
        raise ValueError(f"Scorer file has no 'label' column (found: {list(df.columns)}).")
    if "start_frame" not in df.columns or "end_frame" not in df.columns:
        if "start_time_s" in df.columns and "end_time_s" in df.columns:
            df["start_frame"] = np.round(df["start_time_s"] * fps).astype(int)
            df["end_frame"] = np.round(df["end_time_s"] * fps).astype(int)
        else:
            raise ValueError("Scorer file needs start_frame/end_frame (or start_time_s/end_time_s).")
    df["label"] = df["label"].astype(str)
    return df


def sync_qc(meta: dict, ephys_duration_s: float, frame_offset: int | None, fps: float,
            margin_s: float = SYNC_EDGE_MARGIN_S, clock: VideoClock | None = None) -> dict:
    sync = meta.get("synchronization", {})
    start_s = sync.get("start_time_s")
    behavior_s = None if frame_offset is None else frame_offset / fps
    raw_duration = None if start_s is None else start_s + ephys_duration_s
    return {
        "ephys_sync_channel": sync.get("channel"),
        "ephys_sync_threshold": sync.get("threshold"),
        "ephys_sync_start_time_s": start_s,
        "ephys_duration_after_led_s": ephys_duration_s,
        "behavior_sync_frame": frame_offset,
        "behavior_sync_time_s": behavior_s,
        "flag_ephys_sync_suspect": (start_s is None or start_s < margin_s
                                    or start_s > raw_duration - margin_s),
        "flag_behavior_sync_suspect": (frame_offset is None or frame_offset <= 0
                                       or behavior_s < margin_s),
        **(clock.report if clock is not None else {}),
    }


def _sync_warnings(qc: dict, name: str) -> list[str]:
    return [f"{name}: {msg} - verify manually."
            for key, msg in (("flag_ephys_sync_suspect", "ephys sync time looks suspicious"),
                             ("flag_behavior_sync_suspect", "behaviour sync frame looks suspicious"))
            if qc[key]]


@dataclass
class TimeBase:
    fs: float
    n_samples: int

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs


def build_epoch_windows(segments: pd.DataFrame, *, frame_offset: int, fps: float, fs: float,
                        n_samples: int, epoch_type: str = "centered",
                        window_s: float = DEFAULT_WINDOW_S, labels=None,
                        min_samples: int = 0, recording: str = "", clock: VideoClock | None = None) -> pd.DataFrame:
    if epoch_type not in ("centered", "segment"):
        raise ValueError("epoch_type must be 'centered' or 'segment'.")
    seg = segments.copy()
    seg["segment_index"] = seg.index
    if labels is not None:
        seg = seg[seg["label"].isin(list(labels))]

    start_f = seg["start_frame"].to_numpy(dtype=float) - frame_offset
    end_f = seg["end_frame"].to_numpy(dtype=float) - frame_offset
    if clock is None or clock.uniform:
        start_s, end_s = start_f / fps, end_f / fps
        if epoch_type == "centered":
            center_s = (start_f + end_f) / 2 / fps
            start = np.round((center_s - window_s / 2) * fs).astype(int)
            end = start + int(round(window_s * fs))
        else:
            start = np.round(start_f / fps * fs).astype(int)
            end = np.round(end_f / fps * fs).astype(int)
    else:
        start_s = clock.frame_to_time(seg["start_frame"].to_numpy(dtype=float))
        end_s = clock.frame_to_time(seg["end_frame"].to_numpy(dtype=float))
        if epoch_type == "centered":
            start = np.round(((start_s + end_s) / 2 - window_s / 2) * fs).astype(int)
            end = start + int(round(window_s * fs))
        else:
            start = np.round(start_s * fs).astype(int)
            end = np.round(end_s * fs).astype(int)

    status = np.full(len(seg), "ok", dtype=object)
    status[(end - start) < min_samples] = "too_short"
    status[end > n_samples] = "truncated_end"
    status[start < 0] = "truncated_start"
    status[start_f < 0] = "before_led"

    return pd.DataFrame({
        "recording": recording,
        "segment_index": seg["segment_index"].to_numpy(),
        "label": seg["label"].to_numpy(),
        "behavior_start_frame": start_f,
        "behavior_end_frame": end_f,
        "behavior_start_s": start_s,
        "behavior_end_s": end_s,
        "sample_start": start,
        "sample_end": end,
        "start_s_since_led": start / fs,
        "end_s_since_led": end / fs,
        "sampling_frequency_hz": fs,
        "behavior_fps": fps,
        "window_duration_s": (end - start) / fs,
        "status": status,
    }).reset_index(drop=True)


def interval_to_samples(start_s, end_s, fs: float, n_samples: int,
                        time_ref: str = "led", led_offset_s: float = 0.0) -> tuple[int, int]:
    shift = led_offset_s if time_ref == "video" else 0.0
    t0 = (0.0 if start_s is None else float(start_s)) - shift
    t1 = n_samples / fs if end_s is None else float(end_s) - shift
    if t0 < 0:
        raise ValueError("Interval starts before the LED event (before the recording begins).")
    s0, s1 = int(round(t0 * fs)), min(int(round(t1 * fs)), n_samples)
    if s1 <= s0:
        raise ValueError(f"Empty interval (recording is {n_samples / fs:.1f} s long after the LED).")
    return s0, s1


def single_window(sample_start: int, sample_end: int, fs: float, label: str,
                  recording: str = "") -> pd.DataFrame:
    return pd.DataFrame([{
        "recording": recording, "segment_index": 0, "label": label,
        "behavior_start_frame": np.nan, "behavior_end_frame": np.nan,
        "behavior_start_s": np.nan, "behavior_end_s": np.nan, "sample_start": sample_start, "sample_end": sample_end,
        "start_s_since_led": sample_start / fs, "end_s_since_led": sample_end / fs,
        "sampling_frequency_hz": fs, "behavior_fps": np.nan,
        "window_duration_s": (sample_end - sample_start) / fs, "status": "ok",
    }])


def split_into_blocks(windows: pd.DataFrame, fs: float, block_s: float | None) -> pd.DataFrame:
    if not block_s or block_s <= 0:
        return windows
    out = []
    for _, w in windows.iterrows():
        s0, s1 = int(w["sample_start"]), int(w["sample_end"])
        blk = int(round(block_s * fs))
        n = (s1 - s0) // blk
        if w["status"] != "ok" or n < 2:
            out.append(w.to_frame().T)
            continue
        edges = s0 + blk * np.arange(n + 1)
        edges[-1] = s1
        for k in range(n):
            r = w.copy()
            r["segment_index"] = k
            r["sample_start"], r["sample_end"] = int(edges[k]), int(edges[k + 1])
            r["start_s_since_led"], r["end_s_since_led"] = edges[k] / fs, edges[k + 1] / fs
            r["window_duration_s"] = (edges[k + 1] - edges[k]) / fs
            out.append(r.to_frame().T)
    df = pd.concat(out, ignore_index=True)
    for c in windows.columns:
        try:
            df[c] = df[c].astype(windows[c].dtype)
        except (TypeError, ValueError):
            pass
    return df


def anchor_to_exploration_start(windows: pd.DataFrame, fs: float, window_s: float | None,
                                keep_short: bool = False, log=print):
    w = windows.copy()
    ok = (w["status"] == "ok") & w["behavior_start_frame"].notna()
    if not ok.any():
        return w
    expected = np.round(w.loc[ok, "behavior_start_s"] * fs if "behavior_start_s" in w
                        else w.loc[ok, "behavior_start_frame"] / w.loc[ok, "behavior_fps"] * fs)
    dev_ms = (w.loc[ok, "sample_start"] - expected).abs().max() / fs * 1e3
    log(f"Epoch start check: window start vs start of exploration (scorer csv): max deviation {dev_ms:.2f} ms")
    if dev_ms > 1e3 / float(w.loc[ok, "behavior_fps"].iloc[0]) + 1:
        log("WARNING: the windows do not start at the exploration start (> 1 video frame): check the sync.")
    dur = (w.loc[ok, "sample_end"] - w.loc[ok, "sample_start"]) / fs
    q = dur.quantile([0, 0.25, 0.5, 0.75, 1]).round(1).tolist()
    log(f"Segment durations (s): min {q[0]}, 25% {q[1]}, median {q[2]}, 75% {q[3]}, max {q[4]}"
        + (f" | {int((dur < window_s - 0.05).sum())} of {len(dur)} are shorter than {window_s:g} s"
           if window_s is not None else ""))
    if window_s is not None:
        need = int(round(window_s * fs))
        slack = int(round(fs / float(w.loc[ok, "behavior_fps"].iloc[0])))
        short = ok & ((w["sample_end"] - w["sample_start"]) < need - slack)
        if not keep_short:
            w.loc[short, "status"] = "shorter_than_window"
        keep = ok & ~short
        w.loc[keep, "sample_end"] = w.loc[keep, "sample_start"] + need
    return w


def build_windows(mouse_dir, det, *, mode: str = "whole", interval=(None, None),
                  time_ref: str = "led", scorer_path=None, labels=None, epoch_type: str = DEFAULT_EPOCH_TYPE,
                  window_s: float = DEFAULT_WINDOW_S, fps: float = DEFAULT_BEHAVIOR_FPS,
                  led_frame: int | None = None, min_window_s: float = DEFAULT_MIN_WINDOW_S,
                  block_s: float | None = -1, log=print):
    mouse_dir = resolve_mouse_dir(mouse_dir)
    fs, n = det.fs, det.n_samples
    name = mouse_dir.name
    meta = {}
    spike_dir = find_processed_spike(mouse_dir)
    if spike_dir is not None:
        meta, _ = load_metadata(spike_dir)

    if led_frame is None and (mouse_dir / "LED_info.csv").exists():
        led_frame = read_led_frame(mouse_dir / "LED_info.csv")
    clock = load_video_clock(mouse_dir, fps, led_frame, meta, log) if led_frame is not None else None
    qc = sync_qc(meta, n / fs, led_frame, fps, clock=clock)
    warns = _sync_warnings(qc, name) + [f"{name}: {w}" for w in (clock.warnings if clock else [])]

    if mode == "whole":
        windows = single_window(0, n, fs, "whole_recording", name)
    elif mode == "interval":
        if time_ref == "video" and led_frame is None:
            raise ValueError("Video-time interval needs the LED frame (LED_info.csv).")
        if time_ref == "video" and not clock.uniform:
            iv = [None if v is None else float(clock.frame_to_time(float(v) * fps)) for v in interval]
            s0, s1 = interval_to_samples(*iv, fs, n, "led")
        else:
            s0, s1 = interval_to_samples(*interval, fs, n, time_ref, (led_frame or 0) / fps)
        windows = single_window(s0, s1, fs, "interval", name)
        log(f"interval = {s0 / fs:.2f}-{s1 / fs:.2f} s since LED")
    elif mode == "epochs":
        if led_frame is None:
            raise ValueError("Epoch analysis needs the LED frame (LED_info.csv).")
        scorer_path = Path(scorer_path) if scorer_path else mouse_dir / "exploration_segments.csv"
        segments = read_scorer(scorer_path, fps)
        la_type = "segment" if epoch_type in ("from_start", "from_start_max", "segment") else epoch_type
        windows = build_epoch_windows(
            segments, frame_offset=led_frame, fps=fps, fs=fs, n_samples=n, epoch_type=la_type,
            window_s=window_s, labels=labels, min_samples=int(round(min_window_s * fs)), recording=name, clock=clock)
        if epoch_type in ("from_start", "from_start_max", "segment"):
            windows = anchor_to_exploration_start(
                windows, fs, window_s if epoch_type in ("from_start", "from_start_max") else None,
                keep_short=(epoch_type == "from_start_max"), log=log)
        counts = windows["status"].value_counts().to_dict()
        log(f"{len(windows)} epochs from {scorer_path.name}: {counts}")
        bad = len(windows) - counts.get("ok", 0)
        if bad:
            warns.append(f"{name}: {bad} of {len(windows)} epochs excluded "
                         f"({ {k: v for k, v in counts.items() if k != 'ok'} }).")
    else:
        raise ValueError("mode must be 'whole', 'interval' or 'epochs'.")
    if mode in ("whole", "interval"):
        bs = DEFAULT_BLOCK_S if block_s == -1 else block_s
        nb = len(split_into_blocks(windows, fs, bs)) if bs else 1
        if nb > 1:
            windows = split_into_blocks(windows, fs, bs)
            log(f"{mode}: cut into {nb} consecutive blocks of ~{bs:g} s (the SEM of means is the variability between blocks)")
    return windows, led_frame, qc, warns


def benjamini_hochberg(p) -> np.ndarray:
    """FDR-adjusted p-values (q); NaN entries are ignored and stay NaN."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return q
    o = ok[np.argsort(p[ok])]
    m = len(o)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    q[o] = np.minimum(adj, 1.0)
    return q


def parse_tokens(text: str) -> list[str]:
    return [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]


def load_lfp_traces(mouse_dir):
    mouse_dir = resolve_mouse_dir(mouse_dir)
    lfp_dir = find_processed_lfp(mouse_dir)
    if lfp_dir is None:
        raise FileNotFoundError(f"No saved LFP found: expected {mouse_dir / 'processed' / 'lfp'}")
    rec = load_recording(lfp_dir)
    fs = float(rec.get_sampling_frequency())
    channels = [str(c) for c in rec.channel_ids]
    meta, _ = load_metadata(lfp_dir)
    regions = channel_regions(channels, meta)
    data = rec.get_traces(segment_index=SEGMENT)
    return data, fs, channels, regions, meta


def build_lfp_sources(data: np.ndarray, channels: list[str], regions: dict, tokens) -> dict:
    out = {}
    for tok in tokens or default_lfp_sources(channels, regions):
        if tok in region_names(regions):
            idx = [i for i, c in enumerate(channels) if regions.get(c) == tok]
            if not idx:
                raise ValueError(f"No LFP channel is assigned to {tok} in the preprocessing metadata.")
            out[f"{tok}_avg"] = (data[:, idx].mean(axis=1, dtype=np.float64), tok)
        elif tok in channels:
            out[tok] = (data[:, channels.index(tok)].astype(np.float64), regions.get(tok, "other"))
        else:
            raise ValueError(f"LFP source '{tok}' is neither a region nor a channel. Regions: {region_names(regions)}. Channels: {channels}")
    if not out:
        raise ValueError("Give at least one LFP source (a region name or a channel).")
    return out


def narrow_width(n_groups: int, n_series: int = 1, lo: float = 4.2, hi: float = 11.0) -> float:
    return float(np.clip(1.8 + n_groups * (0.45 + 0.30 * n_series), lo, hi))


def dot_panel(ax, groups, series, cmap, mean, err=None, pts=None, sig=None, spread=0.24, size=7, legend_label=True):
    err, pts, sig = err or {}, pts or {}, sig or {}
    rng = np.random.default_rng(0)
    n = len(series)
    for si, s in enumerate(series):
        off = (si - (n - 1) / 2) * spread
        xs, ys, es = [], [], []
        for gi, g in enumerate(groups):
            m = mean.get((g, s), np.nan)
            if not np.isfinite(m):
                continue
            v = np.asarray(pts.get((g, s), []), float)
            v = v[np.isfinite(v)]
            if len(v):
                ax.scatter(gi + off + rng.uniform(-0.05, 0.05, len(v)), v, s=9, color=cmap[s], alpha=0.35, lw=0, zorder=2)
            xs.append(gi + off)
            ys.append(m)
            es.append(err.get((g, s), 0.0) if np.isfinite(err.get((g, s), 0.0)) else 0.0)
            if sig.get((g, s)):
                ax.annotate("*", (gi + off, m), xytext=(0, 5 + size), textcoords="offset points", ha="center", fontsize=11)
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt="o", color=cmap[s], mec="k", mew=0.6, ms=size, capsize=2, lw=1.2, zorder=3,
                        label=str(s) if legend_label else None)
    ax.set_xticks(range(len(groups)))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.grid(axis="y", color="0.9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(y=0.18)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)


MIN_PANEL_W, MIN_PANEL_H = 3.0, 2.1
SAVE_KW = dict(bbox_inches="tight", pad_inches=0.12, facecolor="white")


def grid_geometry(fig):
    rows = cols = 1
    for ax in fig.axes:
        try:
            gs = ax.get_subplotspec().get_topmost_subplotspec().get_gridspec()
            r, c = gs.get_geometry()
        except Exception:
            continue
        rows, cols = max(rows, r), max(cols, c)
    return rows, cols


def ensure_readable_size(fig):
    rows, cols = grid_geometry(fig)
    w, h = fig.get_size_inches()
    polar = any(ax.name == "polar" for ax in fig.axes)
    pw, ph = (3.4, 3.4) if polar else (MIN_PANEL_W, MIN_PANEL_H)
    nw, nh = max(w, cols * pw + 1.0), max(h, rows * ph + 1.0)
    nw, nh = min(nw, 40.0), min(nh, 60.0)
    if (nw, nh) != (w, h):
        fig.set_size_inches(nw, nh, forward=False)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.tight_layout()
        except Exception:
            pass


def tight_size(fig, pad: float = 0.12):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    return (float(min(max(bb.width, 1.0), 4 * w)) + 2 * pad, float(min(max(bb.height, 1.0), 4 * h)) + 2 * pad)

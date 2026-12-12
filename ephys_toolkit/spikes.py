from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from . import core
from .core import (DEFAULT_EPOCH_TYPE, DEFAULT_MIN_WINDOW_S, MUA_DIRNAME, SEGMENT,
                   build_windows, find_processed_spike, find_saved_detection, load_recording)


DEFAULT_THRESHOLD_SD = 5.0
DEFAULT_POLARITY = "negative"
DEFAULT_DEAD_MS = 1.0
DEFAULT_BLOCK_S = 10.0
DEFAULT_ART_FRAC = 0.75
DEFAULT_ART_MIN_CH = 6

DEFAULT_ART_WINDOW_MS = 1.0
DEFAULT_MERGE_MS = 0.5
MAD_TO_SIGMA = 0.6745


@dataclass
class MuaDetection:
    mouse: str
    fs: float
    n_samples: int
    channels: list
    regions: dict
    sigma_uV: np.ndarray
    threshold_uV: np.ndarray
    samples: np.ndarray
    ch: np.ndarray
    amp_uV: np.ndarray
    artifact: np.ndarray
    block_s: float
    block_sigma: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def good(self) -> np.ndarray:
        return ~self.artifact


def estimate_noise(rec, block_s: float = DEFAULT_BLOCK_S, log=print) -> np.ndarray:
    fs = float(rec.get_sampling_frequency())
    n = rec.get_num_frames(segment_index=SEGMENT)
    bs = int(round(block_s * fs))
    starts = np.arange(0, n, bs)
    out = np.empty((len(starts), rec.get_num_channels()), dtype=np.float32)
    for i, s0 in enumerate(starts):
        x = rec.get_traces(start_frame=int(s0), end_frame=int(min(s0 + bs, n)), segment_index=SEGMENT)
        out[i] = np.median(np.abs(x), axis=0) / MAD_TO_SIGMA
        if i and i % max(1, len(starts) // 5) == 0:
            log(f"  noise estimate: {i}/{len(starts)} blocks")
    return out


def detect_events(rec, threshold_sd: float = DEFAULT_THRESHOLD_SD, polarity: str = DEFAULT_POLARITY,
                  dead_ms: float = DEFAULT_DEAD_MS, block_s: float = DEFAULT_BLOCK_S, log=print):
    if polarity not in ("negative", "positive", "both"):
        raise ValueError("polarity must be 'negative', 'positive' or 'both'.")
    fs = float(rec.get_sampling_frequency())
    n = rec.get_num_frames(segment_index=SEGMENT)
    n_ch = rec.get_num_channels()

    log("Pass 1/2: noise estimate on the entire recording ...")
    block_sigma = estimate_noise(rec, block_s, log)
    sigma = np.median(block_sigma, axis=0)
    thr = threshold_sd * sigma
    log("Noise sigma (uV): " + ", ".join(f"{s:.1f}" for s in sigma))

    dead = max(1, int(round(dead_ms * 1e-3 * fs)))
    margin = 2 * dead + 1
    bs = int(round(block_s * fs))
    starts = np.arange(0, n, bs)
    S, C, A = [], [], []
    log("Pass 2/2: event detection on the entire recording ...")
    for i, s0 in enumerate(starts):
        s1 = int(min(s0 + bs, n))
        r0, r1 = int(max(0, s0 - margin)), int(min(n, s1 + margin))
        x = rec.get_traces(start_frame=r0, end_frame=r1, segment_index=SEGMENT)
        for c in range(n_ch):
            y = x[:, c]
            z = -y if polarity == "negative" else (y if polarity == "positive" else np.abs(y))
            pk, _ = signal.find_peaks(z, height=thr[c], distance=dead)
            if pk.size:
                g = pk + r0
                keep = (g >= s0) & (g < s1)
                S.append(g[keep].astype(np.int64))
                C.append(np.full(keep.sum(), c, dtype=np.int16))
                A.append(y[pk[keep]].astype(np.float32))
        if i and i % max(1, len(starts) // 5) == 0:
            log(f"  detection: {i}/{len(starts)} blocks")
    if S:
        samples, ch, amp = np.concatenate(S), np.concatenate(C), np.concatenate(A)
        order = np.argsort(samples, kind="stable")
        samples, ch, amp = samples[order], ch[order], amp[order]
    else:
        samples, ch, amp = np.zeros(0, np.int64), np.zeros(0, np.int16), np.zeros(0, np.float32)
    return dict(samples=samples, ch=ch, amp=amp, sigma=sigma, threshold=thr, block_sigma=block_sigma)


def flag_artifacts(samples: np.ndarray, ch: np.ndarray, n_ch: int, fs: float,
                   frac: float = DEFAULT_ART_FRAC, window_ms: float = DEFAULT_ART_WINDOW_MS,
                   min_channels: int = DEFAULT_ART_MIN_CH) -> np.ndarray:
    if len(samples) == 0:
        return np.zeros(0, dtype=bool)
    need = max(int(np.ceil(frac * n_ch)), min_channels)
    if need > n_ch:
        return np.zeros(len(samples), dtype=bool)
    w = max(1, int(round(window_ms * 1e-3 * fs)))
    b = samples // w
    pairs = np.unique(b * n_ch + ch.astype(np.int64))
    pb, pc = pairs // n_ch, pairs % n_ch
    keys = np.unique(np.concatenate([pb - 1, pb, pb + 1]) * n_ch + np.concatenate([pc, pc, pc]))
    ub, cnt = np.unique(keys // n_ch, return_counts=True)
    return cnt[np.searchsorted(ub, b)] >= need


def run_detection(mouse_dir, *, threshold_sd: float = DEFAULT_THRESHOLD_SD,
                  polarity: str = DEFAULT_POLARITY, dead_ms: float = DEFAULT_DEAD_MS,
                  block_s: float = DEFAULT_BLOCK_S, reject_artifacts: bool = True,
                  art_frac: float = DEFAULT_ART_FRAC, art_min_channels: int = DEFAULT_ART_MIN_CH,
                  art_window_ms: float = DEFAULT_ART_WINDOW_MS, save: bool = True,
                  log=print) -> MuaDetection:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    spike_dir = find_processed_spike(mouse_dir)
    if spike_dir is None:
        raise FileNotFoundError(f"No spike recording found: expected {mouse_dir / 'processed' / 'spike'}")
    rec = load_recording(spike_dir)
    fs = float(rec.get_sampling_frequency())
    n = rec.get_num_frames(segment_index=SEGMENT)
    channels = [str(c) for c in rec.channel_ids]
    meta, meta_file = core.load_metadata(spike_dir)
    regions = core.channel_regions(channels, meta)
    log(f"[{mouse_dir.name}] spike band {fs:.2f} Hz, {n / fs / 60:.2f} min, {len(channels)} channels")

    d = detect_events(rec, threshold_sd, polarity, dead_ms, block_s, log)
    need = max(int(np.ceil(art_frac * len(channels))), art_min_channels)
    if reject_artifacts and need > len(channels):
        log(f"WARNING: artifact rejection is inactive: it needs coincident events on {need} channels but the recording "
            f"has {len(channels)}. Lower the minimum number of channels, or check for artifacts manually.")
    if reject_artifacts:
        artifact = flag_artifacts(d["samples"], d["ch"], len(channels), fs, art_frac, art_window_ms,
                                  art_min_channels)
    else:
        artifact = np.zeros(len(d["samples"]), dtype=bool)
    log(f"{len(d['samples']):,} events detected, {int(artifact.sum()):,} rejected as artifacts "
        f"({artifact.mean() * 100 if len(artifact) else 0:.2f}%)")

    det = MuaDetection(
        mouse=mouse_dir.name, fs=fs, n_samples=n, channels=channels, regions=regions,
        sigma_uV=d["sigma"], threshold_uV=d["threshold"], samples=d["samples"], ch=d["ch"],
        amp_uV=d["amp"], artifact=artifact, block_s=block_s, block_sigma=d["block_sigma"],
        params={"threshold_sd": threshold_sd, "polarity": polarity, "dead_ms": dead_ms,
                "reject_artifacts": reject_artifacts, "art_frac": art_frac,
                "art_min_channels": art_min_channels, "art_window_ms": art_window_ms,
                "detection_scope": "entire recording"})
    if save:
        out = save_detection(det, mouse_dir / "processed" / MUA_DIRNAME)
        log(f"Detection saved to {out}")
    return det


def save_detection(det: MuaDetection, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"mouse": det.mouse, "fs": det.fs, "n_samples": det.n_samples, "channels": det.channels,
            "regions": det.regions, "block_s": det.block_s, "params": det.params}
    np.savez_compressed(out_dir / "mua_events.npz", samples=det.samples, ch=det.ch, amp_uV=det.amp_uV,
                        artifact=det.artifact, sigma_uV=det.sigma_uV, threshold_uV=det.threshold_uV,
                        block_sigma=det.block_sigma, info=np.array(json.dumps(info)))
    (out_dir / "mua_params.json").write_text(json.dumps(info, indent=2))
    return out_dir


def load_detection(path) -> MuaDetection:
    path = Path(path)
    if not (path / "mua_events.npz").exists():
        found = find_saved_detection(path)
        if found is None:
            raise FileNotFoundError(f"No saved detection in {path}")
        path = found
    z = np.load(path / "mua_events.npz", allow_pickle=False)
    info = json.loads(str(z["info"]))
    return MuaDetection(
        mouse=info["mouse"], fs=info["fs"], n_samples=info["n_samples"], channels=info["channels"],
        regions=info["regions"], sigma_uV=z["sigma_uV"], threshold_uV=z["threshold_uV"],
        samples=z["samples"], ch=z["ch"], amp_uV=z["amp_uV"], artifact=z["artifact"],
        block_s=info["block_s"], block_sigma=z["block_sigma"], params=info["params"])


def channel_table(det: MuaDetection) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(det.channels):
        m = det.ch == i
        n_good, n_art = int((m & det.good).sum()), int((m & det.artifact).sum())
        bsig = det.block_sigma[:, i]
        rows.append({
            "channel": c, "region": det.regions.get(c, "other"),
            "sigma_uV": float(det.sigma_uV[i]), "threshold_uV": float(det.threshold_uV[i]),
            "n_events": n_good, "n_artifact": n_art,
            "artifact_frac": n_art / max(n_good + n_art, 1),
            "rate_hz": n_good / det.duration_s,
            "noise_max_over_median": float(bsig.max() / np.median(bsig)),
        })
    df = pd.DataFrame(rows)
    med = df["rate_hz"].median()
    flags = []
    for _, r in df.iterrows():
        f = []
        if r["noise_max_over_median"] > 1.5:
            f.append("noisy periods")
        if r["rate_hz"] < 0.2:
            f.append("silent/dead")
        if med > 0 and r["rate_hz"] > 5 * med:
            f.append("rate >> other channels")
        if r["artifact_frac"] > 0.1:
            f.append("many artifacts")
        flags.append("; ".join(f))
    df["flag"] = flags
    return df


def block_rates(det: MuaDetection) -> np.ndarray:
    n_ch = len(det.channels)
    bs = int(round(det.block_s * det.fs))
    n_blocks = det.block_sigma.shape[0]
    g = det.good
    idx = np.minimum(det.samples[g] // bs, n_blocks - 1) * n_ch + det.ch[g].astype(np.int64)
    counts = np.bincount(idx, minlength=n_blocks * n_ch).reshape(n_blocks, n_ch)
    widths = np.minimum(bs, det.n_samples - np.arange(n_blocks) * bs) / det.fs
    return counts / widths[:, None]


def extract_waveforms(rec, det: MuaDetection, n_per_channel: int = 200, pre_ms: float = 0.5,
                      post_ms: float = 1.0, seed: int = 0, log=print) -> dict:
    fs = det.fs
    pre, post = int(round(pre_ms * 1e-3 * fs)), int(round(post_ms * 1e-3 * fs))
    ids = {str(c): c for c in rec.channel_ids}
    rng = np.random.default_rng(seed)
    out = {}
    for i, c in enumerate(det.channels):
        idx = np.flatnonzero(det.good & (det.ch == i) & (det.samples >= pre) & (det.samples + post <= det.n_samples))
        if len(idx) > n_per_channel:
            idx = np.sort(rng.choice(idx, n_per_channel, replace=False))
        W = np.empty((len(idx), pre + post), dtype=np.float32)
        for k, s in enumerate(det.samples[idx]):
            W[k] = rec.get_traces(start_frame=int(s - pre), end_frame=int(s + post),
                                  channel_ids=[ids[c]], segment_index=SEGMENT)[:, 0]
        out[c] = W
    log(f"Waveforms extracted for {len(out)} channels")
    return {"t_ms": (np.arange(pre + post) - pre) / fs * 1e3, "waveforms": out}


def parse_custom_groups(text: str, channels: list[str]) -> dict[str, list[str]]:
    groups = {}
    for part in text.replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Group '{part}': use the form NAME=CH1,CH2,...")
        name, chs = part.split("=", 1)
        chs = [c.strip() for c in chs.split(",") if c.strip()]
        missing = [c for c in chs if c not in channels]
        if missing:
            raise ValueError(f"Group '{name.strip()}': unknown channels {missing}. Available: {channels}")
        groups[name.strip()] = chs
    return groups


def build_groups(channels: list[str], regions: dict, custom: dict | None = None,
                 exclude=()) -> dict:
    exclude = set(exclude)
    unknown = exclude - set(channels)
    if unknown:
        raise ValueError(f"Excluded channels not in the recording: {sorted(unknown)}")
    keep = [i for i, c in enumerate(channels) if c not in exclude]
    groups = {channels[i]: {"kind": "channel", "idx": [i], "region": regions.get(channels[i], "other")}
              for i in keep}
    for r in core.region_names(regions):
        idx = [i for i in keep if regions.get(channels[i]) == r]
        if idx:
            groups[r] = {"kind": "region", "idx": idx, "region": r}
    for name, chs in (custom or {}).items():
        if name in groups:
            raise ValueError(f"Group name '{name}' is already used (channels and regions are reserved).")
        idx = [channels.index(c) for c in chs if c not in exclude]
        if not idx:
            raise ValueError(f"Group '{name}' has no channel left after the exclusions.")
        groups[name] = {"kind": "custom", "idx": idx, "region": ""}
    return groups


def merge_coincident(samples: np.ndarray, window_samples: int) -> np.ndarray:
    if len(samples) < 2:
        return samples
    first = np.concatenate([[True], np.diff(samples) > window_samples])
    return samples[first]


def group_event_times(det: MuaDetection, groups: dict, merge_ms: float = DEFAULT_MERGE_MS) -> dict:
    if hasattr(det, "group_times"):
        return det.group_times(groups)
    w = max(1, int(round(merge_ms * 1e-3 * det.fs)))
    out = {}
    for name, g in groups.items():
        m = det.good & np.isin(det.ch, g["idx"])
        t = det.samples[m]
        out[name] = merge_coincident(t, w) if len(g["idx"]) > 1 else t
    return out


def null_rate_stats(times: np.ndarray, n_samples: int, fs: float, win_samples: int,
                    min_windows: int = 10) -> tuple[float, float]:
    n_win = n_samples // max(win_samples, 1)
    if n_win < min_windows:
        return np.nan, np.nan
    idx = np.searchsorted(times, np.arange(n_win + 1) * win_samples)
    rates = np.diff(idx) / (win_samples / fs)
    return float(rates.mean()), float(rates.std(ddof=1))


@dataclass
class SpikeResult:
    recording: str
    fs: float
    det: MuaDetection
    groups: dict
    windows: pd.DataFrame
    rates: pd.DataFrame
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def analyze_windows(det: MuaDetection, windows: pd.DataFrame, groups: dict,
                    merge_ms: float = DEFAULT_MERGE_MS, recording: str = "") -> pd.DataFrame:
    ok = windows[windows["status"] == "ok"].reset_index(drop=True)
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    times = group_event_times(det, groups, merge_ms)
    s0 = ok["sample_start"].to_numpy(dtype=np.int64)
    s1 = ok["sample_end"].to_numpy(dtype=np.int64)
    dur = (s1 - s0) / det.fs
    frames = []
    for name, g in groups.items():
        t = times[name]
        n_ev = np.searchsorted(t, s1) - np.searchsorted(t, s0)
        rate = n_ev / dur
        whole = len(t) / det.duration_s
        z = np.full(len(ok), np.nan)
        cache = {}
        for k, d in enumerate(np.round(dur, 1)):
            if d not in cache:
                cache[d] = null_rate_stats(t, det.n_samples, det.fs, int(round(d * det.fs)))
            mu, sd = cache[d]
            if sd and np.isfinite(sd) and sd > 0:
                z[k] = (rate[k] - mu) / sd
        frames.append(pd.DataFrame({
            "recording": recording, "window_id": ok["segment_index"].to_numpy(),
            "label": ok["label"].to_numpy(), "group": name, "kind": g["kind"], "region": g["region"],
            "n_events": n_ev, "duration_s": dur, "rate_hz": rate,
            "n_members": len(g["idx"]), "rate_per_member_hz": rate / max(len(g["idx"]), 1),
            "rate_fold": rate / whole if whole > 0 else np.nan, "rate_z": z,
            "sample_start": s0, "sample_end": s1}))
    return pd.concat(frames, ignore_index=True)


def analyze_mua(mouse_dir, det: MuaDetection, *, mode: str = "whole", interval=(None, None),
                time_ref: str = "led", scorer_path=None, labels=None, epoch_type: str = DEFAULT_EPOCH_TYPE,
                window_s: float = core.DEFAULT_WINDOW_S, fps: float = core.DEFAULT_BEHAVIOR_FPS,
                led_frame: int | None = None, merge_ms: float = DEFAULT_MERGE_MS,
                custom_groups: dict | None = None, exclude_channels=(), groups: dict | None = None,
                min_window_s: float = DEFAULT_MIN_WINDOW_S, log=print) -> SpikeResult:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    windows, led_frame, qc, warns = build_windows(
        mouse_dir, det, mode=mode, interval=interval, time_ref=time_ref, scorer_path=scorer_path,
        labels=labels, epoch_type=epoch_type, window_s=window_s, fps=fps, led_frame=led_frame,
        min_window_s=min_window_s, log=log)
    if groups is None:
        groups = build_groups(det.channels, det.regions, custom_groups, exclude_channels)
    if exclude_channels:
        log(f"Channels excluded from all groups: {sorted(exclude_channels)}")
    rates = analyze_windows(det, windows, groups, merge_ms, recording=det.mouse)
    for w in warns:
        log("WARNING: " + w)
    return SpikeResult(
        recording=det.mouse, fs=det.fs, det=det, groups=groups, windows=windows, rates=rates, sync=qc,
        warnings=warns,
        params={"mode": mode, "interval": list(interval), "time_ref": time_ref, "epoch_type": epoch_type,
                "window_s": window_s, "labels": labels, "behavior_fps": fps, "led_frame": led_frame,
                "merge_ms": merge_ms, "custom_groups": custom_groups or {},
                "excluded_channels": sorted(exclude_channels),
                "scorer_file": str(scorer_path) if mode == "epochs" else None,
                "detection": det.params})


def summarize(result: SpikeResult) -> pd.DataFrame:
    r = result.rates
    return (r.groupby(["recording", "label", "group", "kind", "region"], as_index=False, sort=False)
            .agg(n_windows=("window_id", "size"),
                 n_members=("n_members", "first"),
                 rate_mean=("rate_hz", "mean"), rate_sem=("rate_hz", "sem"),
                 rate_per_member_mean=("rate_per_member_hz", "mean"),
                 fold_mean=("rate_fold", "mean"), fold_sem=("rate_fold", "sem"),
                 z_mean=("rate_z", "mean"), z_sem=("rate_z", "sem")))


def binned_rate(times: np.ndarray, n_samples: int, fs: float, bin_s: float) -> tuple[np.ndarray, np.ndarray]:
    bs = max(1, int(round(bin_s * fs)))
    n_bins = int(np.ceil(n_samples / bs))
    idx = np.searchsorted(times, np.minimum(np.arange(n_bins + 1) * bs, n_samples))
    widths = np.diff(np.minimum(np.arange(n_bins + 1) * bs, n_samples)) / fs
    return (np.arange(n_bins) + 0.5) * bin_s, np.diff(idx) / widths


def segments_for_plot(windows: pd.DataFrame) -> pd.DataFrame:
    w = windows[windows["behavior_start_frame"].notna() & (windows["status"] != "before_led")]
    if "behavior_start_s" in w:
        start, end = w["behavior_start_s"], w["behavior_end_s"]
    else:
        start, end = w["behavior_start_frame"] / w["behavior_fps"], w["behavior_end_frame"] / w["behavior_fps"]
    return pd.DataFrame({"segment_index": w["segment_index"], "label": w["label"], "start_s": start, "end_s": end})


@dataclass
class Peth:
    t: np.ndarray
    bin_s: float
    align: str
    epochs: pd.DataFrame
    rates: dict
    whole_rate: dict
    null_mean: dict
    null_sd: dict
    members: dict = field(default_factory=dict)


def compute_peth(det: MuaDetection, groups: dict, windows: pd.DataFrame, *, align: str = "start",
                 pre_s: float = 5.0, post_s: float = 5.0, bin_s: float = 0.25,
                 merge_ms: float = DEFAULT_MERGE_MS, labels=None) -> Peth:
    if align not in ("start", "end", "center"):
        raise ValueError("align must be 'start', 'end' or 'center'.")
    seg = segments_for_plot(windows)
    if labels is not None:
        seg = seg[seg["label"].isin(list(labels))]
    if seg.empty:
        raise ValueError("No behaviour segment to align to (PETH needs the 'epochs' mode).")
    a = {"start": seg["start_s"], "end": seg["end_s"], "center": (seg["start_s"] + seg["end_s"]) / 2}[align]
    a = a.to_numpy()
    n_bins = int(round((pre_s + post_s) / bin_s))
    rel = -pre_s + np.arange(n_bins + 1) * bin_s
    edges = np.round((a[:, None] + rel[None, :]) * det.fs).astype(np.int64)
    inside = (edges[:, :-1] >= 0) & (edges[:, 1:] <= det.n_samples)
    times = group_event_times(det, groups, merge_ms)
    bin_samples = int(round(bin_s * det.fs))
    rates, whole, nm, nsd = {}, {}, {}, {}
    for name, t in times.items():
        counts = np.diff(np.searchsorted(t, edges.ravel()).reshape(edges.shape), axis=1)
        r = counts / bin_s
        r[~inside] = np.nan
        rates[name] = r
        whole[name] = len(t) / det.duration_s
        nm[name], nsd[name] = null_rate_stats(t, det.n_samples, det.fs, bin_samples, min_windows=30)
    return Peth(t=rel[:-1] + bin_s / 2, bin_s=bin_s, align=align,
                epochs=pd.DataFrame({"segment_index": seg["segment_index"].to_numpy(),
                                     "label": seg["label"].to_numpy(), "align_s": a}),
                rates=rates, whole_rate=whole, null_mean=nm, null_sd=nsd,
                members={k: len(v["idx"]) for k, v in groups.items()})


def peth_dataframe(peth: Peth) -> pd.DataFrame:
    frames = []
    for g, r in peth.rates.items():
        df = pd.DataFrame(r, columns=peth.t)
        df.insert(0, "segment_index", peth.epochs["segment_index"].to_numpy())
        df.insert(1, "label", peth.epochs["label"].to_numpy())
        m = df.melt(id_vars=["segment_index", "label"], var_name="time_s", value_name="rate_hz")
        m.insert(0, "group", g)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def export_results(result: SpikeResult, out_dir, peth: Peth | None = None, include_spikes: bool = True) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    det = result.det
    summ = summarize(result)
    wide = summ.pivot_table(index=["group", "kind", "region"], columns="label", sort=False,
                            values=["n_windows", "rate_mean", "fold_mean", "z_mean"])
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    files = {
        "rates_long.csv": result.rates, "rates_wide.csv": wide.reset_index(), "summary.csv": summ,
        "windows.csv": result.windows,
        "sync_qc.csv": pd.DataFrame([{"recording": result.recording, **result.sync}]),
    }
    if hasattr(det, "unit_table"):
        files["units_table.csv"] = det.unit_table
        rows = []
        for n in det.names:
            T, S = det.templates[n], det.template_std[n]
            for c, ch in enumerate(det.unit_channels[n]):
                rows.append(pd.DataFrame({"unit": n, "channel": ch, "t_ms": det.t_ms, "mean": T[:, c], "sd": S[:, c]}))
        if rows:
            files["unit_templates.csv"] = pd.concat(rows, ignore_index=True)
        if include_spikes:
            files["spike_times.csv"] = pd.DataFrame({
                "unit": np.concatenate([[n] * len(det.times[n]) for n in det.names]) if det.names else [],
                "region": np.concatenate([[det.regions[n]] * len(det.times[n]) for n in det.names]) if det.names else [],
                "time_s": np.concatenate([det.times[n] / det.fs for n in det.names]) if det.names else []})
    else:
        files["channel_table.csv"] = channel_table(det)
        if include_spikes:
            g = det.good
            files["mua_events.csv"] = pd.DataFrame({
                "time_s": det.samples[g] / det.fs, "channel": np.array(det.channels)[det.ch[g]],
                "region": [det.regions.get(det.channels[i], "other") for i in det.ch[g]], "amp_uV": det.amp_uV[g]})
    if peth is not None:
        files["peth.csv"] = peth_dataframe(peth)
    paths = []
    for fname, df in files.items():
        p = out_dir / fname
        df.to_csv(p, index=False)
        paths.append(p)
    p = out_dir / "params.json"
    p.write_text(json.dumps({result.recording: result.params}, indent=2, default=str))
    paths.append(p)
    return paths

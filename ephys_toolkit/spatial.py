from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import re

import numpy as np
import pandas as pd
from scipy import ndimage

from . import core, spikes as sa
from .core import dot_panel, narrow_width

WK_KEYS = ("mode", "interval", "time_ref", "scorer_path", "labels", "epoch_type", "window_s", "fps", "led_frame",
           "min_window_s")

DEFAULT_LIK_THR = 0.6
DEFAULT_MAX_GAP_S = 0.3
DEFAULT_SMOOTH_S = 0.1
DEFAULT_MAX_SPEED = 100.0
DEFAULT_MIN_HEAD_CM = 0.5
DEFAULT_BIN_CM = 2.5
DEFAULT_SMOOTH_CM = 3.0
DEFAULT_MIN_OCC_S = 0.2
DEFAULT_SPEED_MIN = 2.0
DEFAULT_HD_BIN = 6.0
DEFAULT_HD_SMOOTH = 12.0
DEFAULT_MIN_SPIKES = 50
DEFAULT_N_SURR = 500
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_PEAK_HZ = 1.0
DEFAULT_STAB_BLOCK_S = 60.0
DEFAULT_DECODE_BIN_S = 0.25
DEFAULT_MIN_SHIFT_S = 20.0


@dataclass
class DLCData:
    path: str
    model: str
    frames: np.ndarray
    parts: dict

    @property
    def names(self) -> list[str]:
        return list(self.parts)


def read_dlc(path) -> DLCData:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as fh:
        head = [fh.readline() for _ in range(4)]
    if len(head) < 3 or not head[1].strip():
        raise ValueError(f"{path.name} does not look like a DeepLabCut csv (expected 3 header rows).")
    sep = max(("\t", ";", ","), key=head[1].count)
    first = head[1].split(sep)[0].strip().lower()
    if first == "individuals":
        raise ValueError("This is a multi-animal DeepLabCut file ('individuals' row). Only single-animal files are supported: "
                         "save one animal at a time.")
    if first != "bodyparts":
        raise ValueError(f"{path.name}: the second row should start with 'bodyparts' (found '{head[1].split(sep)[0]}').")
    df = pd.read_csv(path, sep=sep, skiprows=1, header=[0, 1], index_col=0, encoding="utf-8-sig")
    model = head[0].split(sep)[1].strip() if len(head[0].split(sep)) > 1 else ""
    names = list(dict.fromkeys(df.columns.get_level_values(0)))
    parts = {}
    for n in names:
        try:
            parts[n] = {"x": df[(n, "x")].to_numpy(float), "y": df[(n, "y")].to_numpy(float),
                        "lik": df[(n, "likelihood")].to_numpy(float)}
        except KeyError as e:
            raise ValueError(f"Body part '{n}' has no {e} column.") from None
    idx = pd.to_numeric(pd.Series(df.index), errors="coerce").to_numpy()
    frames = idx.astype(np.int64) if np.isfinite(idx).all() and len(idx) and np.all(np.diff(idx) > 0) else np.arange(len(df))
    return DLCData(str(path), model, frames, parts)


_FRAME_COLS = ("frame", "frame_idx", "frame_index", "frames", "frame_number")
_LIK_SUFFIXES = ("likelihood", "score", "confidence", "lik", "p")


def read_flat_tracking(path) -> DLCData:
    path = Path(path)
    df = core.read_csv_auto(path)
    low = {c.lower(): c for c in df.columns}
    if "track" in low and df[low["track"]].dropna().nunique() > 1:
        raise ValueError(f"{path.name} contains several tracks (animals). Export one animal at a time.")
    coords = {}
    for c in df.columns:
        m = re.fullmatch(r"(.+?)[._ ](x|y)", c.strip(), flags=re.IGNORECASE)
        if m:
            coords.setdefault(m.group(1), {})[m.group(2).lower()] = c
    parts = {}
    for name, xy in coords.items():
        if set(xy) != {"x", "y"}:
            continue
        lik_col = next((low[f"{name}{sep}{suf}".lower()] for suf in _LIK_SUFFIXES for sep in "._ "
                        if f"{name}{sep}{suf}".lower() in low), None)
        x = pd.to_numeric(df[xy["x"]], errors="coerce").to_numpy(float)
        y = pd.to_numeric(df[xy["y"]], errors="coerce").to_numpy(float)
        lik = (pd.to_numeric(df[lik_col], errors="coerce").to_numpy(float) if lik_col
               else np.where(np.isfinite(x) & np.isfinite(y), 1.0, 0.0))
        parts[name] = {"x": x, "y": y, "lik": lik}
    if not parts:
        raise ValueError(f"{path.name}: no '<part>_x' / '<part>_y' (or '<part>.x' / '<part>.y') column pairs found.")
    fcol = next((low[k] for k in _FRAME_COLS if k in low), None)
    if fcol is None:
        frames = np.arange(len(df))
    else:
        frames = pd.to_numeric(df[fcol], errors="coerce").to_numpy()
        if not np.isfinite(frames).all():
            raise ValueError(f"{path.name}: the '{fcol}' column has empty or non-numeric values.")
        frames = frames.astype(np.int64)
        order = np.argsort(frames, kind="stable")
        frames = frames[order]
        if np.any(np.diff(frames) == 0):
            raise ValueError(f"{path.name}: some frames appear more than once (several animals or instances per frame).")
        parts = {n: {k: v[order] for k, v in d.items()} for n, d in parts.items()}
    return DLCData(str(path), "flat csv", frames, parts)


def read_tracking(path) -> DLCData:
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as fh:
        fh.readline()
        second = fh.readline()
    sep = max(("\t", ";", ","), key=second.count)
    if second.split(sep)[0].strip().lower() in ("bodyparts", "individuals"):
        return read_dlc(path)
    return read_flat_tracking(path)


def find_dlc_csv(mouse_dir) -> Path | None:
    mouse_dir = Path(mouse_dir)
    hits = [p for p in list(mouse_dir.glob("*DLC*.csv")) + list(mouse_dir.glob("*/*DLC*.csv")) if p.is_file()]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def guess_parts(names: list[str]) -> dict:
    low = {n: n.lower() for n in names}

    def pick(*keys, exclude=()):
        return [n for n, l in low.items() if any(k in l for k in keys) and not any(e in l for e in exclude)]
    nose = pick("nose", "naso", "snout", "muso")
    ears = pick("ear", "orecch")
    body = pick("body", "corpo", "center", "centre", "centro", "back", "spine", "torso", exclude=("coda", "tail"))
    return {"position": (body or nose or names)[0], "head_from": ears or body[:1], "head_to": nose[:1] or [names[0]]}


def _nan_runs(isnan: np.ndarray):
    d = np.diff(np.concatenate([[0], isnan.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _fill_short_gaps(v: np.ndarray, max_gap: int) -> np.ndarray:
    v = np.asarray(v, float).copy()
    for s, e in zip(*_nan_runs(~np.isfinite(v))):
        if s > 0 and e < len(v) and e - s <= max_gap:
            v[s:e] = np.interp(np.arange(s, e), [s - 1, e], [v[s - 1], v[e]])
    return v


def _nan_gauss(v: np.ndarray, sigma: float) -> np.ndarray:
    v = np.asarray(v, float)
    if sigma <= 0:
        return v.copy()
    ok = np.isfinite(v)
    num = ndimage.gaussian_filter1d(np.where(ok, v, 0.0), sigma, mode="nearest")
    den = ndimage.gaussian_filter1d(ok.astype(float), sigma, mode="nearest")
    out = np.full(len(v), np.nan)
    m = ok & (den > 1e-6)
    out[m] = num[m] / den[m]
    return out


def _remove_jumps(x: np.ndarray, y: np.ndarray, max_step_px: float, passes: int = 2):
    x, y = x.copy(), y.copy()
    n_removed = 0
    for _ in range(passes):
        iv = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        if len(iv) < 3:
            break
        gap = np.diff(iv)
        step = np.hypot(np.diff(x[iv]), np.diff(y[iv])) / gap
        far = step > max_step_px
        bad = np.zeros(len(iv), bool)
        bad[1:-1] = far[:-1] & far[1:]
        bad[0] = far[0] and len(iv) > 2 and not far[1]
        bad[-1] = far[-1] and len(iv) > 2 and not far[-2]
        if not bad.any():
            break
        x[iv[bad]] = np.nan
        y[iv[bad]] = np.nan
        n_removed += int(bad.sum())
    return x, y, n_removed


@dataclass
class Tracking:
    mouse: str
    dlc_path: str
    fps: float
    led_frame: int
    t_s: np.ndarray
    frame: np.ndarray
    x_cm: np.ndarray
    y_cm: np.ndarray
    speed_cm_s: np.ndarray
    hd_deg: np.ndarray
    head_len_cm: np.ndarray
    arena: dict
    qc: pd.DataFrame
    clean_px: dict
    t_range: tuple = (None, None)
    params: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    uniform_clock: bool = True
    sync: dict = field(default_factory=dict)

    def frames_at(self, t: np.ndarray) -> np.ndarray:
        """Index of the frame nearest to each time (s since LED); -1 outside the tracking."""
        t = np.asarray(t, float)
        if self.uniform_clock:
            fi = np.floor(t * self.fps + 0.5).astype(np.int64)
        else:
            j = np.clip(np.searchsorted(self.t_s, t), 1, self.n - 1)
            fi = np.where(np.abs(t - self.t_s[j - 1]) <= np.abs(self.t_s[j] - t), j - 1, j)
            half = 0.5 / self.fps
            fi[(t < self.t_s[0] - half) | (t > self.t_s[-1] + half)] = -1
        fi[(fi < 0) | (fi >= self.n)] = -1
        return fi

    def first_frame_at_or_after(self, t: float) -> int:
        return int(np.ceil(t * self.fps)) if self.uniform_clock else int(np.searchsorted(self.t_s, t))

    @property
    def n(self) -> int:
        return len(self.t_s)

    @property
    def n_range(self) -> int:
        a, b = self.t_range
        m = np.ones(self.n, bool)
        if a is not None:
            m &= self.t_s >= a
        if b is not None:
            m &= self.t_s < b
        return int(m.sum())

    @property
    def duration_s(self) -> float:
        return self.n_range / self.fps


def parse_border(text: str):
    nums = [float(v) for v in re.findall(r"-?\d+(?:[.,]\d+)?", (text or "").replace(",", " ").replace(";", " "))]
    if not nums:
        return None
    if len(nums) % 2 or len(nums) < 6:
        raise ValueError("The border needs at least 3 points: x1,y1; x2,y2; x3,y3 ...")
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]


def process_tracking(dlc: DLCData, *, fps: float, led_frame: int | None, position_part: str, head_from: list[str],
                     head_to: list[str], arena_w_cm: float | None = None, arena_h_cm: float | None = None,
                     px_per_cm: float | None = None, bounds_px=None, lik_thr: float = DEFAULT_LIK_THR,
                     max_gap_s: float = DEFAULT_MAX_GAP_S, smooth_s: float = DEFAULT_SMOOTH_S,
                     hd_smooth_s: float = DEFAULT_SMOOTH_S, max_speed_cm_s: float = DEFAULT_MAX_SPEED,
                     min_head_cm: float = DEFAULT_MIN_HEAD_CM, speed_window_s: float = 0.2, mouse: str = "",
                     t_range=(None, None), border_px=None, clock=None, log=print) -> Tracking:
    warns: list[str] = []
    if clock is not None:
        if led_frame is None:
            led_frame = clock.led_frame
        elif int(led_frame) != clock.led_frame:
            raise ValueError(f"The LED frame ({led_frame}) differs from the one of the video clock ({clock.led_frame}).")
        warns += clock.warnings
    for p in [position_part, *head_from, *head_to]:
        if p not in dlc.parts:
            raise ValueError(f"Body part '{p}' is not in the file ({', '.join(dlc.names)}).")
    if not head_from or not head_to:
        raise ValueError("Choose the body parts of the head vector (from / to).")
    fps = float(fps)
    n_all = len(dlc.frames)
    full = np.arange(int(dlc.frames[0]), int(dlc.frames[-1]) + 1)
    if len(full) != n_all:
        warns.append(f"{len(full) - n_all} frame numbers are missing in the csv: filled with empty (NaN) rows.")
    pos = np.searchsorted(full, dlc.frames)
    raw = {}
    for n, d in dlc.parts.items():
        a = {k: np.full(len(full), np.nan) for k in ("x", "y", "lik")}
        for k in a:
            a[k][pos] = d[k]
        raw[n] = a
    if led_frame is None:
        warns.append("No LED frame given: the csv is NOT cut (t = 0 is the first frame of the video).")
        led_frame = int(full[0])
    i0 = int(np.searchsorted(full, led_frame))
    if i0 >= len(full):
        raise ValueError(f"The LED frame ({led_frame}) is after the last frame of the csv ({int(full[-1])}).")
    frame = full[i0:]
    n = len(frame)
    uniform = clock is None or clock.uniform
    t_s = (frame - led_frame) / fps if uniform else clock.frame_to_time(frame)
    fps_nominal = fps
    if not uniform:
        fps = float(1.0 / np.median(np.diff(t_s)))
        log(f"Video clock corrected ({clock.report.get('video_sync_mode')}): {fps:.4f} frames per second of recording time.")
    log(f"Tracking: {len(full)} frames in the csv, cut at the LED frame {led_frame} -> {n} frames "
        f"({n / fps / 60:.2f} min) with t = 0 at the LED.")
    max_gap = int(round(max_gap_s * fps))
    sig = smooth_s * fps

    r0, r1 = t_range if t_range is not None else (None, None)
    in_rng = np.ones(n, bool)
    if r0 is not None:
        in_rng &= t_s >= r0
    if r1 is not None:
        in_rng &= t_s < r1
    if not in_rng.any():
        raise ValueError("The chosen interval contains no video frame (check start / end and the time reference).")
    if not in_rng.all():
        log(f"Only the interval {r0 if r0 is not None else 0:g}-{'end' if r1 is None else format(r1, 'g')} s is tracked "
            f"({int(in_rng.sum())} of {n} frames); frames outside are left empty.")

    border = None
    if border_px is not None and len(border_px) >= 3:
        from matplotlib.path import Path as _Path
        border = _Path(np.asarray(border_px, float))

    def lik_ok(a):
        m = (a["lik"][i0:] >= lik_thr) & np.isfinite(a["x"][i0:]) & np.isfinite(a["y"][i0:]) & in_rng
        if border is not None:
            m[m] = border.contains_points(np.c_[a["x"][i0:][m], a["y"][i0:][m]])
        return m
    pp = raw[position_part]
    m0 = lik_ok(pp)
    if m0.sum() < 100:
        raise ValueError(f"Only {int(m0.sum())} frames of '{position_part}' have likelihood >= {lik_thr}: lower the "
                         "threshold or choose another body part.")
    px0, py0 = pp["x"][i0:][m0], pp["y"][i0:][m0]
    if bounds_px is None and border is not None:
        bounds_px = (border.vertices[:, 0].min(), border.vertices[:, 0].max(), border.vertices[:, 1].min(), border.vertices[:, 1].max())
    if bounds_px is not None:
        x0, x1, y0, y1 = (float(v) for v in bounds_px)
        if not (x1 > x0 and y1 > y0):
            raise ValueError("Arena bounds must be x0 < x1 and y0 < y1 (pixels).")
        src_b = "given" if border_px is None or len(border_px) < 3 else "bounding box of the border"
    else:
        x0, x1 = (float(v) for v in np.percentile(px0, [0.2, 99.8]))
        y0, y1 = (float(v) for v in np.percentile(py0, [0.2, 99.8]))
        src_b = "extent of the tracked body (0.2-99.8 percentile): enter the arena walls (px) if the mouse did not visit all of it"
    if px_per_cm and px_per_cm > 0:
        s = float(px_per_cm)
    else:
        if not (arena_w_cm and arena_h_cm):
            raise ValueError("Enter the arena width and height (cm), or the pixels per cm.")
        sx, sy = (x1 - x0) / arena_w_cm, (y1 - y0) / arena_h_cm
        s = 0.5 * (sx + sy)
        if abs(sx - sy) / s > 0.10:
            warns.append(f"The arena is {sx:.2f} px/cm wide but {sy:.2f} px/cm high ({100 * abs(sx - sy) / s:.0f}% different): the "
                         "bounds or the size do not match the video (lens distortion, wrong walls?). The mean is used.")
    W, H = (x1 - x0) / s, (y1 - y0) / s
    arena = {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "px_per_cm": s, "width_cm": W, "height_cm": H, "bounds": src_b}
    log(f"Arena: {W:.1f} x {H:.1f} cm, {s:.2f} px/cm (bounds: {src_b}).")
    max_step = max_speed_cm_s * s / fps
    clean, qc_rows = {}, []
    for name, a in raw.items():
        ok = lik_ok(a)
        x, y = a["x"][i0:].copy(), a["y"][i0:].copy()
        x[~ok], y[~ok] = np.nan, np.nan
        x, y, n_jump = _remove_jumps(x, y, max_step)
        x, y = _fill_short_gaps(x, max_gap), _fill_short_gaps(y, max_gap)
        x, y = _nan_gauss(x, sig), _nan_gauss(y, sig)
        clean[name] = (x, y)
        fin = np.isfinite(x)
        st, en = _nan_runs(~fin)
        fin_r = fin[in_rng]
        st, en = _nan_runs(~fin_r)
        qc_rows.append({"body_part": name, "frames": int(in_rng.sum()), "likelihood_median": float(np.nanmedian(a["lik"][i0:][in_rng])),
                        "pct_likelihood_ok": 100 * float(ok[in_rng].mean()), "n_jumps_removed": n_jump,
                        "pct_valid_after_interp": 100 * float(fin_r.mean()),
                        "longest_gap_s": float((en - st).max() / fps) if len(st) else 0.0})
    qc = pd.DataFrame(qc_rows)
    for r in qc.itertuples():
        if r.body_part in (position_part, *head_from, *head_to) and r.pct_valid_after_interp < 50:
            warns.append(f"'{r.body_part}' is valid in only {r.pct_valid_after_interp:.0f}% of the frames after cleaning.")

    xp, yp = clean[position_part]
    x_cm, y_cm = (xp - x0) / s, (yp - y0) / s
    k = max(int(round(speed_window_s * fps / 2)), 1)

    def shifted(v, sh):
        out = np.full(len(v), np.nan)
        if sh > 0:
            out[:-sh] = v[sh:]
        else:
            out[-sh:] = v[:sh]
        return out
    dt = 2 * k / fps if uniform else shifted(t_s, k) - shifted(t_s, -k)
    vx, vy = (shifted(x_cm, k) - shifted(x_cm, -k)) / dt, (shifted(y_cm, k) - shifted(y_cm, -k)) / dt
    speed = np.hypot(vx, vy)

    def mean_part(names):
        xs = np.stack([clean[p][0] for p in names])
        ys = np.stack([clean[p][1] for p in names])
        return xs.mean(axis=0), ys.mean(axis=0)
    ax_, ay_ = mean_part(head_from)
    bx_, by_ = mean_part(head_to)
    hx, hy = (bx_ - ax_) / s, (by_ - ay_) / s
    length = np.hypot(hx, hy)
    ok = np.isfinite(length) & (length >= min_head_cm)
    ux, uy = np.where(ok, hx / np.where(length > 0, length, 1), np.nan), np.where(ok, -hy / np.where(length > 0, length, 1), np.nan)
    hs = hd_smooth_s * fps
    ux, uy = _nan_gauss(ux, hs), _nan_gauss(uy, hs)
    hd = np.degrees(np.arctan2(uy, ux)) % 360.0
    hd[~np.isfinite(ux) | ~np.isfinite(uy)] = np.nan
    if np.isfinite(length).any() and np.nanmedian(length) < 2 * min_head_cm:
        warns.append(f"The head vector is very short (median {np.nanmedian(length):.2f} cm): check the body parts and the "
                     "calibration, the direction will be noisy.")
    pct_hd = 100 * float(np.isfinite(hd[in_rng]).mean())
    log(f"Valid frames: position {100 * float(np.isfinite(x_cm[in_rng]).mean()):.1f}%, head direction {pct_hd:.1f}%.")
    params = {"dlc_file": dlc.path, "dlc_model": dlc.model, "fps": fps_nominal, "fps_effective": fps, "led_frame": int(led_frame), "position_part": position_part,
              "head_from": list(head_from), "head_to": list(head_to), "likelihood_threshold": lik_thr, "max_gap_s": max_gap_s,
              "smooth_s": smooth_s, "hd_smooth_s": hd_smooth_s, "max_speed_cm_s": max_speed_cm_s, "min_head_cm": min_head_cm,
              "border_px": border_px, "arena_width_cm": arena_w_cm, "arena_height_cm": arena_h_cm, "px_per_cm_given": px_per_cm,
              "bounds_px_given": list(bounds_px) if bounds_px is not None else None, "speed_window_s": speed_window_s,
              "interval_start_s": r0, "interval_end_s": r1}
    return Tracking(mouse=mouse or Path(dlc.path).stem, dlc_path=dlc.path, fps=fps, led_frame=int(led_frame), t_s=t_s, frame=frame,
                    x_cm=x_cm, y_cm=y_cm, speed_cm_s=speed, hd_deg=hd, head_len_cm=length, arena=arena, qc=qc, clean_px=clean,
                    params=params, warnings=warns, t_range=(r0, r1), uniform_clock=uniform,
                    sync=dict(clock.report) if clock is not None else {})


def interval_to_t_range(interval, time_ref: str, led_frame, fps: float, clock=None):
    a, b = interval
    if time_ref == "video" and clock is not None and not clock.uniform:
        return tuple(None if v is None else float(clock.frame_to_time(float(v) * fps)) for v in (a, b))
    shift = (led_frame or 0) / fps if time_ref == "video" else 0.0
    return (None if a is None else float(a) - shift, None if b is None else float(b) - shift)


def tracking_table(tr: Tracking) -> pd.DataFrame:
    r0, r1 = tr.t_range
    m = np.ones(tr.n, bool)
    if r0 is not None:
        m &= tr.t_s >= r0
    if r1 is not None:
        m &= tr.t_s < r1
    return pd.DataFrame({"frame": tr.frame, "t_s": tr.t_s, "x_cm": tr.x_cm, "y_cm": tr.y_cm, "speed_cm_s": tr.speed_cm_s,
                         "head_direction_deg": tr.hd_deg, "head_length_cm": tr.head_len_cm})[m]


@dataclass
class SpatialResult:
    recording: str
    fs_spike: float
    fps: float
    windows: pd.DataFrame
    stats: pd.DataFrame
    x_edges: np.ndarray
    y_edges: np.ndarray
    hd_edges: np.ndarray
    occ: dict
    hd_occ: dict
    maps: dict
    hd: dict
    nulls: dict
    spikes: dict
    groups: dict
    track: Tracking | None = None
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    epoch_info: pd.DataFrame = field(default_factory=pd.DataFrame)
    fields: pd.DataFrame = field(default_factory=pd.DataFrame)
    expected: dict = field(default_factory=dict)
    speed_curves: dict = field(default_factory=dict)
    decode: dict = field(default_factory=dict)
    remap: pd.DataFrame = field(default_factory=pd.DataFrame)
    pv_remap: dict = field(default_factory=dict)
    class_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def _info_bits(R: np.ndarray, p: np.ndarray):
    R = np.nan_to_num(R, nan=0.0)
    mean = (p * R).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(R > 0, p * R * np.log2(np.where(R > 0, R, 1.0) / mean[..., None]), 0.0)
        bits_s = term.sum(axis=-1)
        return np.where(mean > 0, bits_s / mean, np.nan), bits_s, mean


def _smooth_rate(counts, occ, valid, sigma, axes_sigma):
    c = ndimage.gaussian_filter(counts * valid, axes_sigma, mode="constant")
    o = ndimage.gaussian_filter(occ * valid, axes_sigma[-occ.ndim:] if np.ndim(axes_sigma) else axes_sigma, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(o > 0, c / o, np.nan)
    return np.where(valid, R, np.nan)


def _corr(a, b, min_bins=10):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_bins or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _coherence(R):
    valid = np.isfinite(R)
    K = np.ones((3, 3))
    K[1, 1] = 0
    num = ndimage.convolve(np.where(valid, R, 0.0), K, mode="constant")
    den = ndimage.convolve(valid.astype(float), K, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        nm = np.where(den > 0, num / den, np.nan)
    return _corr(R, nm)


def _hd_width(R, bin_deg):
    v = np.isfinite(R)
    if v.sum() < 3:
        return np.nan
    r = np.where(v, R, np.nanmin(R))
    thr = r.min() + 0.5 * (r.max() - r.min())
    above = r >= thr
    if above.all():
        return 360.0
    k = int(np.argmax(r))
    n = len(r)
    w = 1
    i = (k + 1) % n
    while above[i] and w < n:
        w += 1
        i = (i + 1) % n
    i = (k - 1) % n
    while above[i] and w < n:
        w += 1
        i = (i - 1) % n
    return float(w * bin_deg)


def _hd_curve_stats(R, occ, centers_rad, bin_deg):
    v = np.isfinite(R) & (occ > 0)
    if v.sum() < 5 or np.nansum(R[v]) <= 0:
        return dict(mvl=np.nan, pref=np.nan, peak=np.nan, info=np.nan, width=np.nan)
    r = np.where(v, R, 0.0)
    z = (r * np.exp(1j * centers_rad)).sum() / r.sum()
    p = np.where(v, occ, 0.0) / occ[v].sum()
    info = float(_info_bits(r, p)[0])
    return dict(mvl=float(abs(z)), pref=float(np.degrees(np.angle(z)) % 360), peak=float(np.nanmax(R)), info=info,
                width=_hd_width(R, bin_deg))


def _vcorr(A, B):
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt((A ** 2).sum(axis=1) * (B ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (A * B).sum(axis=1) / den, np.nan)


def _stack_counts(fl, pos, half, nbins):
    S = fl.shape[0]
    idx = (fl + np.arange(S)[:, None] * nbins).ravel()
    tot = np.bincount(idx, minlength=S * nbins).reshape(S, nbins).astype(float)
    h1 = np.bincount(idx, weights=(pos < half).ravel().astype(float), minlength=S * nbins).reshape(S, nbins)
    return tot, h1, tot - h1


def _p_emp(null, obs):
    null = null[np.isfinite(null)]
    if len(null) < 2 or not np.isfinite(obs):
        return np.nan
    return (1 + float((null >= obs).sum())) / (1 + len(null))


def _field_table(R, bin_cm, frac, min_bins, x_edges, y_edges):
    valid = np.isfinite(R)
    if not valid.any() or np.nanmax(R) <= 0:
        return []
    lab, n = ndimage.label(np.where(valid, R, 0) >= frac * np.nanmax(R), structure=np.ones((3, 3)))
    xc, yc = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(xc, yc)
    out, inside = [], np.zeros(R.shape, bool)
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_bins:
            continue
        w = R[m]
        out.append({"centroid_x_cm": float((X[m] * w).sum() / w.sum()), "centroid_y_cm": float((Y[m] * w).sum() / w.sum()),
                    "area_cm2": float(m.sum() * bin_cm ** 2), "peak_rate_hz": float(w.max()), "mean_rate_hz": float(w.mean())})
        inside |= m
    out_mean = float(np.nanmean(R[valid & ~inside])) if (valid & ~inside).any() else np.nan
    for i, f in enumerate(out, 1):
        f["field"], f["mean_rate_outside_hz"] = i, out_mean
    return out


def _speed_curve(cnt_frames, speed, in_win, fps, vmax):
    ok = in_win & np.isfinite(speed)
    edges = np.linspace(0, vmax, 11)
    b = np.clip(np.digitize(speed[ok], edges) - 1, 0, 9)
    occ = np.bincount(b, minlength=10) / fps
    sp = np.bincount(b, weights=cnt_frames[ok], minlength=10)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(occ > 0.5, sp / occ, np.nan)
    return (edges[:-1] + edges[1:]) / 2, rate


def _decode(counts, rates, valid, dt):
    lam = np.maximum(rates[:, valid], 1e-3) * dt
    ll = counts @ np.log(lam) - lam.sum(axis=0)[None, :]
    return np.flatnonzero(valid)[np.argmax(ll, axis=1)]


def _circ_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def run_spatial(mouse_dir, src, groups: dict, track: Tracking, *, merge_ms: float = sa.DEFAULT_MERGE_MS,
                bin_cm: float = DEFAULT_BIN_CM, smooth_cm: float = DEFAULT_SMOOTH_CM, min_occ_s: float = DEFAULT_MIN_OCC_S,
                speed_min_cm_s: float = DEFAULT_SPEED_MIN, hd_bin_deg: float = DEFAULT_HD_BIN,
                hd_smooth_deg: float = DEFAULT_HD_SMOOTH, min_spikes: int = DEFAULT_MIN_SPIKES,
                n_surrogates: int = DEFAULT_N_SURR, min_shift_s: float = DEFAULT_MIN_SHIFT_S, field_frac: float = 0.2,
                min_field_bins: int = 9, alpha: float = DEFAULT_ALPHA, min_peak_hz: float = DEFAULT_MIN_PEAK_HZ,
                stab_block_s: float = DEFAULT_STAB_BLOCK_S, do_decode: bool = True, decode_bin_s: float = DEFAULT_DECODE_BIN_S,
                do_place: bool = True, do_hd: bool = True, seed: int = 0, log=print, **wk) -> SpatialResult:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    windows, led_frame, qc, warns = core.build_windows(mouse_dir, src, log=log, **{k: wk[k] for k in WK_KEYS if k in wk})
    warns = list(warns) + list(track.warnings)
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    if led_frame is not None and track.led_frame != led_frame:
        warns.append(f"The tracking was cut at LED frame {track.led_frame} but the windows use LED frame {led_frame}: "
                     "re-process the tracking with the same LED frame.")
    if track.sync.get("video_clock_scale", 1.0) != qc.get("video_clock_scale", 1.0) or \
            track.sync.get("video_sync_mode") != qc.get("video_sync_mode", track.sync.get("video_sync_mode")):
        warns.append("The tracking and the analysis windows use different video clocks (e.g. LED events added after the "
                     "tracking was processed): re-process the tracking.")
    fs, fps, N = float(src.fs), float(track.fps), track.n
    times = sa.group_event_times(src, groups, merge_ms)
    rng = np.random.default_rng(seed)

    A = track.arena
    nx, ny = int(np.ceil(A["width_cm"] / bin_cm)), int(np.ceil(A["height_cm"] / bin_cm))
    nxy = nx * ny
    x_edges, y_edges = np.arange(nx + 1) * bin_cm, np.arange(ny + 1) * bin_cm
    nb_hd = int(round(360.0 / hd_bin_deg))
    hd_edges = np.linspace(0, 360, nb_hd + 1)
    hd_deg_c = (hd_edges[:-1] + hd_edges[1:]) / 2
    hd_centers = np.radians(hd_deg_c)
    sig_xy, sig_hd = smooth_cm / bin_cm, hd_smooth_deg / hd_bin_deg
    xc_all, yc_all = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2)

    x, y, hd, sp = track.x_cm, track.y_cm, track.hd_deg, track.speed_cm_s
    in_arena = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < nx * bin_cm) & (y >= 0) & (y < ny * bin_cm)
    flat = np.full(N, -1, np.int64)
    flat[in_arena] = (y[in_arena] // bin_cm).astype(np.int64) * nx + (x[in_arena] // bin_cm).astype(np.int64)
    hbin = np.full(N, -1, np.int64)
    fh = np.isfinite(hd)
    hbin[fh] = np.minimum((hd[fh] // hd_bin_deg).astype(np.int64), nb_hd - 1)
    fast = np.ones(N, bool) if speed_min_cm_s <= 0 else (np.isfinite(sp) & (sp >= speed_min_cm_s))
    dt = 1.0 / fps
    min_shift = int(min_shift_s * fps)
    Bf = max(int(stab_block_s * fps), 1)
    vmax_speed = float(np.nanpercentile(sp[np.isfinite(sp)], 99)) if np.isfinite(sp).any() else 30.0

    frame_idx = {}
    for g in groups:
        fi = track.frames_at(times[g] / fs)
        frame_idx[g] = fi[fi >= 0]
    cnt_frames = {g: np.bincount(frame_idx[g], minlength=N).astype(np.float32) for g in groups}
    sig_speed = 0.4 * fps

    rows, maps, hds, nulls, spk, occs, hd_occs, einfo = [], {}, {}, {}, {}, {}, {}, []
    expected, speed_curves, field_rows, decode = {}, {}, [], {}
    for lab, d in ok.groupby("label", sort=True):
        wlo, whi = d["sample_start"].to_numpy(np.int64), d["sample_end"].to_numpy(np.int64)
        in_win = np.zeros(N, bool)
        for a, b in zip(wlo, whi):
            i0, i1 = track.first_frame_at_or_after(a / fs), track.first_frame_at_or_after(b / fs)
            in_win[max(i0, 0):min(i1, N)] = True
        einfo.append(pd.DataFrame({"recording": src.mouse, "label": lab, "epoch": np.arange(1, len(d) + 1),
                                   "start_s": wlo / fs, "end_s": whi / fs, "duration_s": (whi - wlo) / fs}))
        inc = {"place": in_win & (flat >= 0) & fast, "hd": in_win & (hbin >= 0) & fast}
        both = inc["place"] & inc["hd"]
        occ_xy = np.bincount(flat[inc["place"]], minlength=nxy).reshape(ny, nx) * dt
        occ_hd = np.bincount(hbin[inc["hd"]], minlength=nb_hd) * dt
        occ_j = np.bincount(flat[both] * nb_hd + hbin[both], minlength=nxy * nb_hd).reshape(nxy, nb_hd) * dt
        occs[lab], hd_occs[lab] = occ_xy, occ_hd
        valid_xy, valid_hd = occ_xy >= min_occ_s, occ_hd >= min_occ_s
        p_xy = np.where(valid_xy, occ_xy, 0.0).ravel()
        p_xy = p_xy / p_xy.sum() if p_xy.sum() > 0 else p_xy
        p_hd = np.where(valid_hd, occ_hd, 0.0)
        p_hd = p_hd / p_hd.sum() if p_hd.sum() > 0 else p_hd
        lists = {k: np.flatnonzero(v) for k, v in inc.items()}
        rank = {k: np.cumsum(v) - 1 for k, v in inc.items()}
        M = {k: len(v) for k, v in lists.items()}
        half = {k: M[k] // 2 for k in M}

        occ_h = {"place": [np.bincount(flat[lists["place"][sl]], minlength=nxy).reshape(ny, nx) * dt for sl in (slice(0, half["place"]), slice(half["place"], None))],
                 "hd": [np.bincount(hbin[lists["hd"][sl]], minlength=nb_hd) * dt for sl in (slice(0, half["hd"]), slice(half["hd"], None))]}
        par = {k: (np.arange(M[k]) // Bf) % 2 for k in M}
        occ_b = {"place": [np.bincount(flat[lists["place"][par["place"] == q]], minlength=nxy).reshape(ny, nx) * dt for q in (0, 1)]}
        shifts = {}
        for k in inc:
            ms = min(min_shift, M[k] // 4)
            if n_surrogates > 0 and M[k] > 8 and ms < min_shift:
                warns.append(f"[{lab}] only {M[k] / fps:.0f} s analysed ({k}): shuffle shifts limited to >= {ms / fps:.1f} s.")
            shifts[k] = rng.integers(max(ms, 1), max(M[k] - ms, 2), n_surrogates) if n_surrogates > 0 and M[k] > 8 else np.array([], int)
        log(f"[{lab}] time analysed: place {M['place'] / fps:.0f} s, head direction {M['hd'] / fps:.0f} s "
            f"({int(valid_xy.sum())} of {nxy} bins visited >= {min_occ_s:g} s, {100 * valid_xy.sum() / nxy:.0f}% of the arena)")
        if M["place"] < 30 * fps and do_place:
            warns.append(f"[{lab}] less than 30 s of valid, moving behaviour: the maps are unreliable.")
        elif do_place and valid_xy.sum() < 0.5 * nxy:
            warns.append(f"[{lab}] only {100 * valid_xy.sum() / nxy:.0f}% of the arena bins are visited long enough: place fields outside are not testable "
                         "(the bin count / arena size may also not match the video).")
        for g, spec in groups.items():
            fidx = frame_idx[g]
            row = {"recording": src.mouse, "label": lab, "group": g, "kind": spec["kind"], "region": spec.get("region", ""),
                   "n_windows": len(wlo), "time_place_s": M["place"] / fps, "time_hd_s": M["hd"] / fps,
                   "arena_coverage_pct": 100 * float(valid_xy.sum()) / nxy}

            okf = in_win & np.isfinite(sp)
            if okf.sum() > 20 * fps and cnt_frames[g][okf].sum() > 10:
                cs = _nan_gauss(np.where(okf, cnt_frames[g], np.nan), sig_speed)
                ss = _nan_gauss(np.where(okf, sp, np.nan), sig_speed)
                m = np.isfinite(cs) & np.isfinite(ss)
                row["speed_score"] = _corr(cs[m], ss[m], 30)
                speed_curves[(lab, g)] = _speed_curve(cnt_frames[g], sp, in_win, fps, vmax_speed)

            sp_p = fidx[inc["place"][fidx]]
            row.update(n_spikes_place=len(sp_p), mean_rate_hz=len(sp_p) / (M["place"] / fps) if M["place"] else np.nan)
            enough_p = do_place and len(sp_p) >= min_spikes and valid_xy.any()
            Rmap = Rh = None
            if enough_p:
                rk = rank["place"][sp_p]
                cnt = np.bincount(flat[sp_p], minlength=nxy).reshape(ny, nx).astype(float)
                Rmap = _smooth_rate(cnt, occ_xy, valid_xy, sig_xy, sig_xy)
                info, info_s, _ = _info_bits(Rmap.ravel(), p_xy)
                Rf = np.nan_to_num(Rmap.ravel())
                sparsity = float((p_xy * Rf).sum() ** 2 / (p_xy * Rf ** 2).sum()) if (p_xy * Rf ** 2).sum() > 0 else np.nan
                ftab = _field_table(Rmap, bin_cm, field_frac, min_field_bins, x_edges, y_edges)
                for f_ in ftab:
                    field_rows.append({"recording": src.mouse, "label": lab, "group": g, "kind": spec["kind"], "region": spec.get("region", ""), **f_})
                pk = int(np.nanargmax(Rmap))
                first = rk < half["place"]
                c1 = np.bincount(flat[sp_p[first]], minlength=nxy).reshape(ny, nx).astype(float)
                c2 = cnt - c1
                v1, v2 = occ_h["place"][0] >= min_occ_s / 2, occ_h["place"][1] >= min_occ_s / 2
                R1 = _smooth_rate(c1, occ_h["place"][0], v1, sig_xy, sig_xy)
                R2 = _smooth_rate(c2, occ_h["place"][1], v2, sig_xy, sig_xy)
                stab = _corr(R1, R2)
                parity = par["place"][rk]
                cb = [np.bincount(flat[sp_p[parity == q]], minlength=nxy).reshape(ny, nx).astype(float) for q in (0, 1)]
                Rb = [_smooth_rate(cb[q], occ_b["place"][q], occ_b["place"][q] >= min_occ_s / 2, sig_xy, sig_xy) for q in (0, 1)]
                maps[(lab, g)] = {"rate": Rmap, "counts": cnt, "half1": R1, "half2": R2, "block_even": Rb[0], "block_odd": Rb[1]}
                null_info, null_stab = np.full(len(shifts["place"]), np.nan), np.full(len(shifts["place"]), np.nan)
                mst = (v1 & v2).ravel()
                for c0 in range(0, len(shifts["place"]), 50):
                    sh = shifts["place"][c0:c0 + 50]
                    pos = (rk[None, :] + sh[:, None]) % M["place"]
                    tot, h1, h2 = _stack_counts(flat[lists["place"][pos]], pos, half["place"], nxy)
                    Rs = _smooth_rate(tot.reshape(-1, ny, nx), occ_xy, valid_xy, sig_xy, (0, sig_xy, sig_xy))
                    null_info[c0:c0 + 50] = _info_bits(Rs.reshape(len(sh), -1), p_xy)[0]
                    R1s = _smooth_rate(h1.reshape(-1, ny, nx), occ_h["place"][0], v1, sig_xy, (0, sig_xy, sig_xy)).reshape(len(sh), -1)
                    R2s = _smooth_rate(h2.reshape(-1, ny, nx), occ_h["place"][1], v2, sig_xy, (0, sig_xy, sig_xy)).reshape(len(sh), -1)
                    if mst.sum() >= 10:
                        null_stab[c0:c0 + 50] = _vcorr(R1s[:, mst], R2s[:, mst])
                nv = null_info[np.isfinite(null_info)]
                nulls.setdefault((lab, g), {}).update(info=nv, stab=null_stab[np.isfinite(null_stab)])
                row.update(peak_rate_hz=float(np.nanmax(Rmap)), peak_x_cm=float((pk % nx + 0.5) * bin_cm),
                           peak_y_cm=float((pk // nx + 0.5) * bin_cm), info_bits_spike=float(info), info_bits_s=float(info_s),
                           sparsity=sparsity, n_fields=len(ftab), field_area_cm2=max([f_["area_cm2"] for f_ in ftab], default=np.nan),
                           coherence=_coherence(Rmap), stability=stab, stability_blocks=_corr(Rb[0], Rb[1]),
                           info_null_mean=float(nv.mean()) if len(nv) > 1 else np.nan,
                           info_null_95=float(np.percentile(nv, 95)) if len(nv) > 1 else np.nan,
                           info_z=float((info - nv.mean()) / nv.std(ddof=1)) if len(nv) > 1 and nv.std(ddof=1) > 0 else np.nan,
                           info_p_surr=_p_emp(nv, info), stab_p_surr=_p_emp(null_stab, stab))
                spk[(lab, g)] = {"t_s": sp_p / fps if track.uniform_clock else track.t_s[sp_p], "x_cm": x[sp_p], "y_cm": y[sp_p], "hd_deg": hd[sp_p]}

            sp_h = fidx[inc["hd"][fidx]]
            row.update(n_spikes_hd=len(sp_h))
            enough_h = do_hd and len(sp_h) >= min_spikes and valid_hd.any()
            if enough_h:
                rk = rank["hd"][sp_h]
                ch = np.bincount(hbin[sp_h], minlength=nb_hd).astype(float)

                def hcurve(c, o, v):
                    nu = ndimage.gaussian_filter1d(c * v, sig_hd, axis=-1, mode="wrap")
                    de = ndimage.gaussian_filter1d(o * v, sig_hd, mode="wrap")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return np.where(v & (de > 0), nu / de, np.nan)
                Rh = hcurve(ch, occ_hd, valid_hd)
                st = _hd_curve_stats(Rh, occ_hd * valid_hd, hd_centers, hd_bin_deg)
                first = rk < half["hd"]
                h1c = np.bincount(hbin[sp_h[first]], minlength=nb_hd).astype(float)
                v1, v2 = occ_h["hd"][0] >= min_occ_s / 2, occ_h["hd"][1] >= min_occ_s / 2
                hh = [hcurve(h1c, occ_h["hd"][0], v1), hcurve(ch - h1c, occ_h["hd"][1], v2)]
                hds[(lab, g)] = {"rate": Rh, "counts": ch, "half1": hh[0], "half2": hh[1]}
                null_mvl, null_inf, null_hs = (np.full(len(shifts["hd"]), np.nan) for _ in range(3))
                mh = v1 & v2
                for c0 in range(0, len(shifts["hd"]), 100):
                    sh = shifts["hd"][c0:c0 + 100]
                    pos = (rk[None, :] + sh[:, None]) % M["hd"]
                    tot, h1, h2 = _stack_counts(hbin[lists["hd"][pos]], pos, half["hd"], nb_hd)
                    Rs = np.nan_to_num(hcurve(tot, occ_hd, valid_hd), nan=0.0)
                    totr = Rs.sum(axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        null_mvl[c0:c0 + 100] = np.where(totr > 0, np.abs((Rs * np.exp(1j * hd_centers)).sum(axis=1)) / totr, np.nan)
                    null_inf[c0:c0 + 100] = _info_bits(Rs, p_hd)[0]
                    if mh.sum() >= 5:
                        null_hs[c0:c0 + 100] = _vcorr(hcurve(h1, occ_h["hd"][0], v1)[:, mh], hcurve(h2, occ_h["hd"][1], v2)[:, mh])
                nv, ni = null_mvl[np.isfinite(null_mvl)], null_inf[np.isfinite(null_inf)]
                nulls.setdefault((lab, g), {}).update(mvl=nv, hd_info=ni, hd_stab=null_hs[np.isfinite(null_hs)])
                pref_halves = [_hd_curve_stats(hh[i], occ_h["hd"][i] * (occ_h["hd"][i] >= min_occ_s / 2), hd_centers, hd_bin_deg)["pref"] for i in (0, 1)]
                row.update(mean_rate_hd_hz=len(sp_h) / (M["hd"] / fps), pref_dir_deg=st["pref"], mvl=st["mvl"],
                           hd_peak_rate_hz=st["peak"], hd_info_bits_spike=st["info"], hd_width_deg=st["width"],
                           hd_stability=_corr(hh[0], hh[1], 5), hd_pref_shift_halves_deg=abs(float(_circ_diff(pref_halves[0], pref_halves[1]))),
                           mvl_null_95=float(np.percentile(nv, 95)) if len(nv) > 1 else np.nan,
                           mvl_null_99=float(np.percentile(nv, 99)) if len(nv) > 1 else np.nan,
                           mvl_z=float((st["mvl"] - nv.mean()) / nv.std(ddof=1)) if len(nv) > 1 and nv.std(ddof=1) > 0 else np.nan,
                           mvl_p_surr=_p_emp(nv, st["mvl"]), hd_info_p_surr=_p_emp(ni, st["info"]), hd_stab_p_surr=_p_emp(null_hs, _corr(hh[0], hh[1], 5)))

            if Rmap is not None and Rh is not None and (occ_j > 0).any():
                with np.errstate(divide="ignore", invalid="ignore"):
                    okp = np.isfinite(Rmap.ravel())
                    num_h = (occ_j[okp] * Rmap.ravel()[okp][:, None]).sum(axis=0)
                    den_h = occ_j[okp].sum(axis=0)
                    exp_h = np.where(den_h > 0, num_h / den_h, np.nan)
                    okh = np.isfinite(Rh)
                    num_p = (occ_j[:, okh] * Rh[okh][None, :]).sum(axis=1)
                    den_p = occ_j[:, okh].sum(axis=1)
                    exp_p = np.where(den_p > 0, num_p / den_p, np.nan).reshape(ny, nx)
                exp_p = np.where(valid_xy, exp_p, np.nan)
                expected[(lab, g)] = {"hd_from_place": exp_h, "place_from_hd": exp_p}
                row.update(hd_explained_by_place_r=_corr(Rh, exp_h, 5), place_explained_by_hd_r=_corr(Rmap, exp_p),
                           mvl_expected_from_place=_hd_curve_stats(exp_h, occ_hd * valid_hd, hd_centers, hd_bin_deg)["mvl"],
                           info_expected_from_hd=float(_info_bits(np.nan_to_num(exp_p.ravel()), p_xy)[0]))
            row["low_n_place"] = not enough_p
            row["low_n_hd"] = not enough_h
            rows.append(row)

        if do_decode and do_place:
            dec_groups = [g for g in groups if groups[g]["kind"] == "unit"] or list(groups)
            dec_groups = [g for g in dec_groups if (lab, g) in maps]
            if len(dec_groups) >= 5:
                try:
                    decode[lab] = _decode_population(dec_groups, cnt_frames, lists["place"], flat, hbin, x, y, hd, nxy, ny, nx,
                                                     nb_hd, bin_cm, fps, min_occ_s, sig_xy, sig_hd, decode_bin_s, Bf, min_shift_s,
                                                     rng, valid_xy, xc_all, yc_all, hd_deg_c)
                    log(f"  [{lab}] decoding: {len(dec_groups)} units, median position error {decode[lab]['median_err_cm']:.1f} cm "
                        f"(shuffled {decode[lab]['null_median_cm']:.1f} cm)")
                except Exception as e:
                    warns.append(f"[{lab}] decoding not done: {e}")
            elif len(dec_groups):
                warns.append(f"[{lab}] decoding needs at least 5 units with a place map ({len(dec_groups)} available).")
        log(f"  [{lab}] {len(groups)} groups done")
    if n_surrogates and len(groups) / (n_surrogates + 1) > alpha:
        warns.append(f"{n_surrogates} shuffles are too few for {len(groups)} units: the smallest possible p is 1/{n_surrogates + 1} and after the "
                     f"FDR correction no unit can reach q < {alpha:g}. Use at least {int(np.ceil(len(groups) / alpha))} shuffles.")
    stats = pd.DataFrame(rows)
    for c in ("peak_rate_hz", "info_bits_spike", "mvl", "info_p_surr", "mvl_p_surr", "stab_p_surr", "hd_stab_p_surr", "speed_score",
              "stability", "hd_stability"):
        if c not in stats:
            stats[c] = np.nan
    stats = _classify(stats, alpha, min_peak_hz)
    n_low = int((stats["low_n_place"] & stats["low_n_hd"]).sum())
    if n_low:
        warns.append(f"{n_low} label x group combinations have fewer than {min_spikes} spikes in the time analysed: left empty.")
    for w in warns:
        log("WARNING: " + w)
    params = {"mode": wk.get("mode"), "labels": wk.get("labels"), "epoch_type": wk.get("epoch_type"),
              "window_s": wk.get("window_s"), "merge_ms": merge_ms, "bin_cm": bin_cm, "smooth_cm": smooth_cm,
              "min_occupancy_s": min_occ_s, "speed_min_cm_s": speed_min_cm_s, "hd_bin_deg": hd_bin_deg,
              "hd_smooth_deg": hd_smooth_deg, "min_spikes": min_spikes, "n_surrogates": n_surrogates, "min_shift_s": min_shift_s,
              "field_fraction": field_frac, "min_field_bins": min_field_bins, "fdr_level": alpha, "min_peak_hz": min_peak_hz,
              "stability_block_s": stab_block_s, "decode_bin_s": decode_bin_s, "place": do_place, "head_direction": do_hd, "seed": seed,
              "groups": list(groups), "spike_source": "single units" if hasattr(src, "unit_channels") else "multiunit",
              "tracking": track.params, "arena": track.arena}
    res = SpatialResult(recording=src.mouse, fs_spike=fs, fps=fps, windows=windows, stats=stats, x_edges=x_edges,
                        y_edges=y_edges, hd_edges=hd_edges, occ=occs, hd_occ=hd_occs, maps=maps, hd=hds, nulls=nulls,
                        spikes=spk, groups=groups, track=track, params=params, sync=qc, warnings=warns,
                        epoch_info=pd.concat(einfo, ignore_index=True), fields=pd.DataFrame(field_rows), expected=expected,
                        speed_curves=speed_curves, decode=decode)
    res.remap, res.pv_remap = _remapping(res)
    res.class_summary = _class_summary(res.stats, alpha)
    return res


def _classify(st: pd.DataFrame, alpha: float, min_peak_hz: float) -> pd.DataFrame:
    st = st.copy()
    st["info_q"], st["mvl_q"] = np.nan, np.nan
    for lab, idx in st.groupby("label").groups.items():
        st.loc[idx, "info_q"] = core.benjamini_hochberg(st.loc[idx, "info_p_surr"].to_numpy(float))
        st.loc[idx, "mvl_q"] = core.benjamini_hochberg(st.loc[idx, "mvl_p_surr"].to_numpy(float))
    for c in ("stab_p_surr", "hd_stab_p_surr", "peak_rate_hz"):
        if c not in st:
            st[c] = np.nan
    st["place_cell"] = ((st["info_q"] < alpha) & (st["stab_p_surr"] < 0.05) & (st["peak_rate_hz"] >= min_peak_hz)).fillna(False).astype(bool)
    st["hd_cell"] = ((st["mvl_q"] < alpha) & (st["hd_stab_p_surr"] < 0.05)).fillna(False).astype(bool)
    st["cell_type"] = np.where(st["place_cell"] & st["hd_cell"], "conjunctive", np.where(st["place_cell"], "place",
                                                                                       np.where(st["hd_cell"], "head direction", "")))
    return st


def _class_summary(st: pd.DataFrame, alpha: float) -> pd.DataFrame:
    from scipy.stats import binomtest
    rows = []
    for (lab, reg, kind), d in st.groupby(["label", "region", "kind"]):
        for what, col, testcol, lowcol in (("place", "place_cell", "info_p_surr", "low_n_place"), ("head direction", "hd_cell", "mvl_p_surr", "low_n_hd")):
            tested = d[~d[lowcol].astype(bool)]
            n = len(tested)
            if not n:
                continue
            k = int(tested[col].sum())
            k_raw = int((tested[testcol] < 0.05).sum())
            rows.append({"label": lab, "region": reg, "kind": kind, "cell type": what, "units tested": n, "pass all criteria": k,
                         "fraction": k / n, "pass the shuffle test alone (p<0.05)": k_raw, "expected by chance (5%)": 0.05 * n,
                         "binomial p (shuffle test alone vs 5%)": float(binomtest(k_raw, n, 0.05, alternative="greater").pvalue)})
    return pd.DataFrame(rows)


def _remapping(res):
    labs = sorted(res.stats["label"].unique())
    rows, pvs = [], {}
    for i, a in enumerate(labs):
        for b in labs[i + 1:]:
            Ra, Rb = [], []
            for g in res.groups:
                if (a, g) in res.maps and (b, g) in res.maps:
                    ma, mb = res.maps[(a, g)]["rate"], res.maps[(b, g)]["rate"]
                    sa_ = res.stats[(res.stats["label"] == a) & (res.stats["group"] == g)].iloc[0]
                    sb_ = res.stats[(res.stats["label"] == b) & (res.stats["group"] == g)].iloc[0]
                    rate_sum = sb_["mean_rate_hz"] + sa_["mean_rate_hz"]
                    m = np.isfinite(ma) & np.isfinite(mb)
                    r = {"label_a": a, "label_b": b, "group": g, "kind": sa_["kind"], "region": sa_["region"],
                         "spatial_corr": _corr(ma, mb), "stability_a": sa_["stability"], "stability_b": sb_["stability"],
                         "peak_rate_a_hz": sa_["peak_rate_hz"], "peak_rate_b_hz": sb_["peak_rate_hz"],
                         "mean_rate_index": (sb_["mean_rate_hz"] - sa_["mean_rate_hz"]) / rate_sum if rate_sum > 0 else np.nan,
                         "peak_shift_cm": float(np.hypot(sb_["peak_x_cm"] - sa_["peak_x_cm"], sb_["peak_y_cm"] - sa_["peak_y_cm"])),
                         "bins_compared": int(m.sum())}
                    if (a, g) in res.hd and (b, g) in res.hd:
                        r["hd_curve_corr"] = _corr(res.hd[(a, g)]["rate"], res.hd[(b, g)]["rate"], 5)
                        r["pref_dir_shift_deg"] = abs(float(_circ_diff(sb_["pref_dir_deg"], sa_["pref_dir_deg"])))
                    rows.append(r)
                    Ra.append(ma)
                    Rb.append(mb)
            if len(Ra) >= 5:
                A_, B_ = np.stack(Ra), np.stack(Rb)
                pv = np.full(A_.shape[1:], np.nan)
                for iy in range(pv.shape[0]):
                    for ix in range(pv.shape[1]):
                        va, vb = A_[:, iy, ix], B_[:, iy, ix]
                        m = np.isfinite(va) & np.isfinite(vb)
                        if m.sum() >= 5:
                            pv[iy, ix] = _corr(va[m], vb[m], 5)
                pvs[(a, b)] = pv
    return pd.DataFrame(rows), pvs


def _decode_population(dec_groups, cnt_frames, frames, flat, hbin, x, y, hd, nxy, ny, nx, nb_hd, bin_cm, fps, min_occ_s,
                       sig_xy, sig_hd, bin_s, Bf, min_shift_s, rng, valid_xy, xc, yc, hd_c, n_fold=4, n_null=100):
    k = max(int(round(bin_s * fps)), 1)
    n_ch = len(frames) // k
    if n_ch < 20:
        raise ValueError("too little analysed time")
    idx = frames[:n_ch * k].reshape(n_ch, k)
    contiguous = (idx[:, -1] - idx[:, 0]) == (k - 1)
    idx = idx[contiguous]
    fold = ((idx[:, 0] // Bf) % n_fold)
    cnt = np.stack([cnt_frames[g][idx].sum(axis=1) for g in dec_groups], axis=1)
    cf = flat[idx]
    pos_xy = np.stack([np.nanmean(x[idx], axis=1), np.nanmean(y[idx], axis=1)], axis=1)
    ux, uy = np.nanmean(np.cos(np.radians(hd[idx])), axis=1), np.nanmean(np.sin(np.radians(hd[idx])), axis=1)
    true_hd = np.degrees(np.arctan2(uy, ux)) % 360
    good = np.isfinite(pos_xy).all(axis=1) & np.isfinite(true_hd) & (cf >= 0).all(axis=1)
    dt = 1.0 / fps
    est_xy = np.full((len(idx), 2), np.nan)
    est_hd = np.full(len(idx), np.nan)
    for f in range(n_fold):
        tr_fr = np.concatenate([frames[(frames // Bf) % n_fold == q] for q in range(n_fold) if q != f])
        te = good & (fold == f)
        if not te.any():
            continue
        ok_tr = flat[tr_fr] >= 0
        occ = np.bincount(flat[tr_fr][ok_tr], minlength=nxy).reshape(ny, nx) * dt
        valid = occ >= min_occ_s / 2
        okh = hbin[tr_fr] >= 0
        occ_h = np.bincount(hbin[tr_fr][okh], minlength=nb_hd) * dt
        val_h = occ_h >= min_occ_s / 2
        Rxy = np.zeros((len(dec_groups), nxy))
        Rhd = np.zeros((len(dec_groups), nb_hd))
        for i, g in enumerate(dec_groups):
            c_xy = np.bincount(flat[tr_fr][ok_tr], weights=cnt_frames[g][tr_fr][ok_tr], minlength=nxy).reshape(ny, nx)
            Rxy[i] = np.nan_to_num(_smooth_rate(c_xy, occ, valid, sig_xy, sig_xy)).ravel()
            c_h = np.bincount(hbin[tr_fr][okh], weights=cnt_frames[g][tr_fr][okh], minlength=nb_hd)
            nu = ndimage.gaussian_filter1d(c_h * val_h, sig_hd, mode="wrap")
            de = ndimage.gaussian_filter1d(occ_h * val_h, sig_hd, mode="wrap")
            Rhd[i] = np.nan_to_num(np.where(val_h & (de > 0), nu / np.where(de > 0, de, 1), np.nan))
        b = _decode(cnt[te], Rxy, valid.ravel(), bin_s)
        est_xy[te] = np.stack([xc.ravel()[b], yc.ravel()[b]], axis=1)
        bh = _decode(cnt[te], Rhd, val_h, bin_s)
        est_hd[te] = hd_c[bh]
    g_ = good & np.isfinite(est_xy[:, 0])
    err = np.hypot(*(est_xy[g_] - pos_xy[g_]).T)
    herr = np.abs(_circ_diff(est_hd[g_], true_hd[g_]))

    tt = np.flatnonzero(g_)
    ms = max(int(min_shift_s / bin_s), 1)
    n_null_med, h_null_med = [], []
    if len(tt) > 2 * ms + 2:
        for _ in range(n_null):
            sh = int(rng.integers(ms, len(tt) - ms))
            n_null_med.append(float(np.median(np.hypot(*(est_xy[tt][(np.arange(len(tt)) + sh) % len(tt)] - pos_xy[tt]).T))))
            h_null_med.append(float(np.median(np.abs(_circ_diff(est_hd[tt][(np.arange(len(tt)) + sh) % len(tt)], true_hd[tt])))))
    n_null_med, h_null_med = np.array(n_null_med), np.array(h_null_med)
    med, hmed = float(np.median(err)), float(np.median(herr))
    return {"t_s": idx[:, 0][g_] / fps, "true_xy": pos_xy[g_], "est_xy": est_xy[g_], "err_cm": err, "true_hd": true_hd[g_],
            "est_hd": est_hd[g_], "err_hd_deg": herr, "fold": fold[g_], "median_err_cm": med, "median_err_hd_deg": hmed,
            "null_median_cm": float(np.median(n_null_med)) if len(n_null_med) else np.nan,
            "null_median_hd_deg": float(np.median(h_null_med)) if len(h_null_med) else np.nan,
            "p_pos": (1 + float((n_null_med <= med).sum())) / (1 + len(n_null_med)) if len(n_null_med) else np.nan,
            "p_hd": (1 + float((h_null_med <= hmed).sum())) / (1 + len(h_null_med)) if len(h_null_med) else np.nan,
            "null_pos": n_null_med, "null_hd": h_null_med, "n_units": len(dec_groups), "units": list(dec_groups), "bin_s": bin_s,
            "n_bins": int(g_.sum()),
            "median_err_by_fold_cm": [float(np.median(err[fold[g_] == f])) for f in range(n_fold) if (fold[g_] == f).any()]}


def maps_table(res: SpatialResult) -> pd.DataFrame:
    xc, yc = (res.x_edges[:-1] + res.x_edges[1:]) / 2, (res.y_edges[:-1] + res.y_edges[1:]) / 2
    X, Y = np.meshgrid(xc, yc)
    parts = []
    for (lab, g), m in res.maps.items():
        parts.append(pd.DataFrame({"label": lab, "group": g, "x_cm": X.ravel(), "y_cm": Y.ravel(), "rate_hz": m["rate"].ravel(),
                                   "spikes_in_bin": m["counts"].ravel(), "occupancy_s": res.occ[lab].ravel()}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def hd_table(res: SpatialResult) -> pd.DataFrame:
    c = (res.hd_edges[:-1] + res.hd_edges[1:]) / 2
    parts = [pd.DataFrame({"label": lab, "group": g, "direction_deg": c, "rate_hz": m["rate"], "spikes_in_bin": m["counts"],
                           "occupancy_s": res.hd_occ[lab]}) for (lab, g), m in res.hd.items()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def occupancy_table(res: SpatialResult) -> pd.DataFrame:
    xc, yc = (res.x_edges[:-1] + res.x_edges[1:]) / 2, (res.y_edges[:-1] + res.y_edges[1:]) / 2
    X, Y = np.meshgrid(xc, yc)
    return pd.concat([pd.DataFrame({"label": lab, "x_cm": X.ravel(), "y_cm": Y.ravel(), "occupancy_s": o.ravel()})
                      for lab, o in res.occ.items()], ignore_index=True)


def _empty(fig, text):
    fig.clear()
    ax = fig.add_subplot(1, 1, 1)
    ax.text(0.5, 0.5, text, ha="center", va="center", color="0.5")
    ax.axis("off")


def _cmap(name="viridis"):
    c = matplotlib.colormaps[name].copy()
    c.set_bad(c(0.0))
    return c


def _arena_axes(ax, tr: Tracking | None = None, x_edges=None, y_edges=None):
    if x_edges is not None:
        w, h = x_edges[-1], y_edges[-1]
    else:
        w, h = tr.arena["width_cm"], tr.arena["height_cm"]
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


def plot_trajectory(fig, tr: Tracking):
    fig.clear()
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.38, wspace=0.28)
    a1 = fig.add_subplot(gs[:, 0])
    ok = np.isfinite(tr.x_cm)
    sc = a1.scatter(tr.x_cm[ok], tr.y_cm[ok], c=np.minimum(tr.speed_cm_s[ok], np.nanpercentile(tr.speed_cm_s[ok], 99) if ok.any() else 1),
                    s=1.2, cmap="viridis", lw=0, rasterized=True)
    _arena_axes(a1, tr)
    a1.set_title(f"Trajectory of '{tr.params['position_part']}' ({100 * ok.mean():.0f}% of the frames valid)", fontsize=9)
    a1.set_xlabel("x (cm)", fontsize=8)
    a1.set_ylabel("y (cm)", fontsize=8)
    fig.colorbar(sc, ax=a1, shrink=0.7, label="speed (cm/s)", pad=0.02)
    a2 = fig.add_subplot(gs[0, 1])
    sp = tr.speed_cm_s[np.isfinite(tr.speed_cm_s)]
    if len(sp):
        a2.hist(sp, bins=np.linspace(0, max(np.percentile(sp, 99.5), 1), 60), color="0.4")
    a2.set_xlabel("speed (cm/s)", fontsize=8)
    a2.set_ylabel("frames", fontsize=8)
    a2.tick_params(labelsize=7)
    a3 = fig.add_subplot(gs[1, 1])
    q = tr.qc
    yy = np.arange(len(q))
    a3.barh(yy - 0.18, q["pct_likelihood_ok"], height=0.34, color="C1", label=f"likelihood ≥ {tr.params['likelihood_threshold']:g}")
    a3.barh(yy + 0.18, q["pct_valid_after_interp"], height=0.34, color="C0", label="valid after cleaning")
    a3.set_yticks(yy)
    a3.set_yticklabels(q["body_part"], fontsize=7)
    a3.invert_yaxis()
    a3.set_xlim(0, 100)
    a3.set_xlabel("% of frames", fontsize=8)
    a3.legend(fontsize=6, frameon=False, loc="lower right")
    a3.tick_params(labelsize=7)


def plot_kinematics(fig, tr: Tracking, t0: float | None = None, dur_s: float = 120.0):
    t0 = (tr.t_range[0] or 0.0) if t0 is None else t0
    m = (tr.t_s >= t0) & (tr.t_s < t0 + dur_s)
    if not m.any():
        return _empty(fig, "no tracking in this time range")
    fig.clear()
    ax = fig.subplots(3, 1, sharex=True)
    t = tr.t_s[m]
    ax[0].plot(t, tr.speed_cm_s[m], color="0.3", lw=0.7)
    ax[0].set_ylabel("speed (cm/s)", fontsize=8)
    ax[1].scatter(t, tr.hd_deg[m], s=2, c=tr.hd_deg[m], cmap="hsv", vmin=0, vmax=360, lw=0)
    ax[1].set_ylim(0, 360)
    ax[1].set_yticks([0, 90, 180, 270, 360])
    ax[1].set_ylabel("head direction (deg)\n0 = right, 90 = up", fontsize=8)
    ax[2].plot(t, tr.head_len_cm[m], color="C2", lw=0.7)
    ax[2].axhline(tr.params["min_head_cm"], color="r", ls="--", lw=0.8)
    ax[2].set_ylabel("head vector (cm)", fontsize=8)
    ax[2].set_xlabel("time since LED (s)", fontsize=8)
    for a in ax:
        a.tick_params(labelsize=7)
    ax[0].set_title(f"{tr.params['head_from']} → {tr.params['head_to']}   ({t0:.0f}-{t0 + dur_s:.0f} s)", fontsize=9)


def plot_head_direction(fig, tr: Tracking):
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.25)
    a = fig.add_subplot(gs[0, 0], projection="polar")
    h = tr.hd_deg[np.isfinite(tr.hd_deg)]
    if len(h):
        c, e = np.histogram(h, bins=60, range=(0, 360))
        a.bar(np.radians((e[:-1] + e[1:]) / 2), c / c.sum(), width=np.radians(6), color="0.45")
    a.set_title("time spent facing each direction", fontsize=9, pad=12)
    a.tick_params(labelsize=7)
    b = fig.add_subplot(gs[0, 1])
    ok = np.isfinite(tr.hd_deg) & np.isfinite(tr.x_cm)
    sc = b.scatter(tr.x_cm[ok], tr.y_cm[ok], c=tr.hd_deg[ok], cmap="hsv", vmin=0, vmax=360, s=1.2, lw=0, rasterized=True)
    _arena_axes(b, tr)
    b.set_title("path coloured by head direction", fontsize=9)
    fig.colorbar(sc, ax=b, shrink=0.7, label="head direction (deg)", pad=0.02)


def _stat(res, g, lab):
    r = res.stats[(res.stats["group"] == g) & (res.stats["label"] == lab)]
    return r.iloc[0] if len(r) else None


def _fmt_p(p):
    return "" if p is None or not np.isfinite(p) else f"  p={p:.3g}"


RATE_SCALES = {"Normalised: 0 to 1 of each unit's peak": "norm",
               "Raw rate (Hz), own scale 0 to peak": "raw",
               "Raw rate (Hz), same scale for all units": "common"}


def _norm_map(m):
    m = np.asarray(m, float)
    pk = np.nanmax(m) if np.isfinite(m).any() else np.nan
    return m / pk if np.isfinite(pk) and pk > 0 else m


def plot_rate_maps(fig, res: SpatialResult, label, groups=None, max_groups=48, scale="raw"):
    scale = RATE_SCALES.get(scale, scale)
    names = [g for g in (groups or res.groups) if (label, g) in res.maps][:max_groups]
    if not names:
        return _empty(fig, "no map to show (too few spikes, or place analysis not run)")
    n = len(names)
    nc = min(n, 6)
    nr = int(np.ceil(n / nc))
    fig.clear()
    fig.set_size_inches(2.0 * nc + 0.9, 2.25 * nr + 0.4)
    axs = np.atleast_1d(fig.subplots(nr, nc, squeeze=False)).ravel()
    cm = _cmap("viridis")
    peaks = [np.nanmax(res.maps[(label, g)]["rate"]) if np.isfinite(res.maps[(label, g)]["rate"]).any() else 0.0 for g in names]
    gmax = max(max(peaks), 1e-9)
    im = None
    for ax, g in zip(axs, names):
        m = res.maps[(label, g)]["rate"]
        if scale == "norm":
            arr, vmax = _norm_map(m), 1.0
        elif scale == "common":
            arr, vmax = m, gmax
        else:
            arr, vmax = m, (np.nanmax(m) if np.isfinite(m).any() else 1)
        im = ax.imshow(arr, cmap=cm, vmin=0, vmax=vmax, extent=(0, res.x_edges[-1], res.y_edges[-1], 0), interpolation="nearest")
        r = _stat(res, g, label)
        ax.set_title(f"{g}\n{r['peak_rate_hz']:.1f} Hz · {r['info_bits_spike']:.2f} b/sp{_fmt_p(r['info_p_surr'])}", fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axs[n:]:
        ax.axis("off")
    what = {"norm": "normalised to each unit's peak", "raw": "raw rate, own scale", "common": "raw rate, same scale"}[scale]
    fig.suptitle(f"Place maps · {label} · {what}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.93 if scale != "raw" else 1, 0.97))
    if scale != "raw" and im is not None:
        cax = fig.add_axes([0.94, 0.3, 0.015, 0.4])
        fig.colorbar(im, cax=cax).set_label("fraction of peak" if scale == "norm" else "Hz", fontsize=7)
        cax.tick_params(labelsize=6)


def _field_contour(ax, R, res, frac=0.2):
    if not np.isfinite(R).any() or np.nanmax(R) <= 0:
        return
    xc, yc = (res.x_edges[:-1] + res.x_edges[1:]) / 2, (res.y_edges[:-1] + res.y_edges[1:]) / 2
    ax.contour(xc, yc, np.nan_to_num(R), levels=[frac * np.nanmax(R)], colors="w", linewidths=0.8)


def plot_place_unit(fig, res: SpatialResult, group, label, scale="raw"):
    scale = RATE_SCALES.get(scale, scale)
    nrm = scale == "norm"
    if (label, group) not in res.maps:
        return _empty(fig, "no place map for this group / label")
    m, tr, r = res.maps[(label, group)], res.track, _stat(res, group, label)
    fig.clear()
    fig.set_size_inches(12.5, 6.4)
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.42)
    ext = (0, res.x_edges[-1], res.y_edges[-1], 0)
    vmax = 1.0 if nrm else np.nanmax(m["rate"])
    unit_lab = "fraction of peak" if nrm else "Hz"
    prep = _norm_map if nrm else (lambda z: z)
    a = fig.add_subplot(gs[0, 0])
    inc_t = np.zeros(tr.n, bool)
    w = res.windows[(res.windows["status"] == "ok") & (res.windows["label"] == label)]
    for s0, s1 in zip(w["sample_start"], w["sample_end"]):
        inc_t[max(int(np.ceil(s0 / res.fs_spike * res.fps)), 0):min(int(np.ceil(s1 / res.fs_spike * res.fps)), tr.n)] = True
    ok = inc_t & np.isfinite(tr.x_cm)
    a.plot(tr.x_cm[ok], tr.y_cm[ok], color="0.75", lw=0.4)
    s = res.spikes[(label, group)]
    a.scatter(s["x_cm"], s["y_cm"], s=4, color="r", lw=0, alpha=0.6)
    _arena_axes(a, x_edges=res.x_edges, y_edges=res.y_edges)
    a.set_title(f"path + {len(s['x_cm']):,} spikes", fontsize=8)
    b = fig.add_subplot(gs[0, 1])
    im = b.imshow(prep(m["rate"]), cmap=_cmap(), vmin=0, vmax=(1.0 if nrm else None), extent=ext, interpolation="nearest")
    _field_contour(b, m["rate"], res, res.params.get("field_fraction", 0.2))
    fig.colorbar(im, ax=b, shrink=0.75, label=unit_lab)
    b.set_title("rate map", fontsize=8)
    b.tick_params(labelsize=6)
    c = fig.add_subplot(gs[0, 2])
    imo = c.imshow(np.where(res.occ[label] > 0, res.occ[label], np.nan), cmap=_cmap("magma"), extent=ext, interpolation="nearest")
    fig.colorbar(imo, ax=c, shrink=0.75, label="s")
    c.set_title("time spent in each bin", fontsize=8)
    c.tick_params(labelsize=6)
    e0 = fig.add_subplot(gs[0, 3])
    ex_ = res.expected.get((label, group), {}).get("place_from_hd")
    if ex_ is not None:
        e0.imshow(prep(ex_), cmap=_cmap(), vmin=0, vmax=vmax, extent=ext, interpolation="nearest")
        rr = r.get("place_explained_by_hd_r", np.nan)
        e0.set_title("expected from head direction" + (f"\nr with the real map = {rr:.2f}" if np.isfinite(rr) else ""), fontsize=8)
    else:
        e0.axis("off")
        e0.text(0.5, 0.5, "head direction curve\nnot available", ha="center", va="center", color="0.5", fontsize=8)
    e0.tick_params(labelsize=6)
    for k, (key, ttl) in enumerate((("half1", "first half"), ("half2", "second half"))):
        d = fig.add_subplot(gs[1, k])
        d.imshow(prep(m[key]), cmap=_cmap(), vmin=0, vmax=vmax, extent=ext, interpolation="nearest")
        d.set_title(f"{ttl}" + (f"  (r = {r['stability']:.2f}, p{_fmt_p(r['stab_p_surr']).replace('  p=', '=')})" if k == 1 and np.isfinite(r["stability"]) else ""), fontsize=8)
        d.tick_params(labelsize=6)
    e = fig.add_subplot(gs[1, 2])
    nv = res.nulls.get((label, group), {}).get("info", np.array([]))
    if len(nv):
        e.hist(nv, bins=25, color="0.6")
    e.axvline(r["info_bits_spike"], color="r", lw=1.5)
    e.set_xlabel("spatial information (bits/spike)", fontsize=8)
    e.set_title(f"vs {len(nv)} shuffles{_fmt_p(r['info_p_surr'])}  q={r['info_q']:.3g}", fontsize=8)
    e.tick_params(labelsize=7)
    f_ = fig.add_subplot(gs[1, 3])
    sc = res.speed_curves.get((label, group))
    if sc is not None:
        f_.plot(sc[0], sc[1], "o-", color="C2", ms=3)
        f_.set_xlabel("speed (cm/s)", fontsize=8)
        f_.set_ylabel("rate (Hz)", fontsize=8)
        f_.set_title(f"speed tuning (score r = {r['speed_score']:.2f})", fontsize=8)
        f_.set_ylim(bottom=0)
    f_.tick_params(labelsize=7)
    kind = r.get("cell_type", "")
    fig.suptitle(f"{group} · {label}   peak {r['peak_rate_hz']:.1f} Hz · sparsity {r['sparsity']:.2f} · fields {int(r['n_fields'])}"
                 + (f"   → {kind} cell" if kind else "") + ("   · maps normalised to their own peak" if nrm else ""), fontsize=9)


def _polar_curve(ax, res, label, group, fill=True):
    h = res.hd[(label, group)]
    th = np.radians((res.hd_edges[:-1] + res.hd_edges[1:]) / 2)
    R = np.nan_to_num(h["rate"], nan=0.0)
    th2, R2 = np.append(th, th[0]), np.append(R, R[0])
    ax.plot(th2, R2, color="C3", lw=1.4)
    if fill:
        ax.fill(th2, R2, color="C3", alpha=0.25)
    ax.tick_params(labelsize=6)
    ax.set_yticklabels([])


def plot_hd_tuning(fig, res: SpatialResult, label, groups=None, max_groups=48):
    names = [g for g in (groups or res.groups) if (label, g) in res.hd][:max_groups]
    if not names:
        return _empty(fig, "no tuning curve to show (too few spikes, or head direction analysis not run)")
    n = len(names)
    nc = min(n, 6)
    nr = int(np.ceil(n / nc))
    fig.clear()
    fig.set_size_inches(2.0 * nc + 0.5, 2.35 * nr + 0.4)
    for i, g in enumerate(names):
        ax = fig.add_subplot(nr, nc, i + 1, projection="polar")
        _polar_curve(ax, res, label, g)
        r = _stat(res, g, label)
        ax.set_title(f"{g}{'  ✓' if r.get('hd_cell') else ''}\nMVL {r['mvl']:.2f} · {r['pref_dir_deg']:.0f}° · {r['hd_peak_rate_hz']:.1f} Hz{_fmt_p(r['mvl_p_surr'])}",
                     fontsize=6.5, pad=9)
    fig.suptitle(f"Head direction tuning · {label}   (✓ = head direction cell by the criteria in the settings)", fontsize=9)
    fig.tight_layout()


def plot_hd_unit(fig, res: SpatialResult, group, label):
    if (label, group) not in res.hd:
        return _empty(fig, "no head-direction curve for this group / label")
    h, r = res.hd[(label, group)], _stat(res, group, label)
    fig.clear()
    fig.set_size_inches(11, 6.4)
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.38)
    a = fig.add_subplot(gs[0, 0], projection="polar")
    _polar_curve(a, res, label, group)
    a.set_title(f"tuning: {r['pref_dir_deg']:.0f}° · MVL {r['mvl']:.2f} · width {r['hd_width_deg']:.0f}°", fontsize=8, pad=10)
    b = fig.add_subplot(gs[0, 1], projection="polar")
    th = np.radians((res.hd_edges[:-1] + res.hd_edges[1:]) / 2)
    b.bar(th, res.hd_occ[label], width=np.radians(res.hd_edges[1] - res.hd_edges[0]), color="0.5")
    b.set_title("time spent facing each direction (s)", fontsize=8, pad=10)
    b.tick_params(labelsize=6)
    c = fig.add_subplot(gs[0, 2])
    deg = (res.hd_edges[:-1] + res.hd_edges[1:]) / 2
    c.plot(deg, h["rate"], color="C3", lw=1.6, label="all")
    c.plot(deg, h["half1"], color="0.6", lw=0.9, label="first half")
    c.plot(deg, h["half2"], color="0.3", lw=0.9, ls="--", label="second half")
    ex_ = res.expected.get((label, group), {}).get("hd_from_place")
    if ex_ is not None:
        c.plot(deg, ex_, color="C0", lw=1.2, ls=":", label=f"expected from position (r={r['hd_explained_by_place_r']:.2f})")
    c.set_xlim(0, 360)
    c.set_xticks([0, 90, 180, 270, 360])
    c.set_xlabel("head direction (deg)", fontsize=8)
    c.set_ylabel("rate (Hz)", fontsize=8)
    c.legend(fontsize=6, frameon=False)
    c.tick_params(labelsize=7)
    d = fig.add_subplot(gs[1, 0])
    nv = res.nulls.get((label, group), {}).get("mvl", np.array([]))
    if len(nv):
        d.hist(nv, bins=25, color="0.6")
        d.axvline(r["mvl_null_99"], color="k", ls="--", lw=0.9, label="99th percentile")
    d.axvline(r["mvl"], color="r", lw=1.5, label="observed")
    d.set_xlabel("MVL of the tuning curve", fontsize=8)
    d.set_title(f"vs {len(nv)} shuffles{_fmt_p(r['mvl_p_surr'])}  q={r['mvl_q']:.3g}", fontsize=8)
    d.legend(fontsize=6, frameon=False)
    d.tick_params(labelsize=7)
    e = fig.add_subplot(gs[1, 1])
    ns = res.nulls.get((label, group), {}).get("hd_stab", np.array([]))
    if len(ns):
        e.hist(ns, bins=25, color="0.6")
    e.axvline(r["hd_stability"], color="r", lw=1.5)
    e.set_xlabel("split-half correlation of the tuning curve", fontsize=8)
    e.set_title(f"stability vs shuffles{_fmt_p(r['hd_stab_p_surr'])}", fontsize=8)
    e.tick_params(labelsize=7)
    f_ = fig.add_subplot(gs[1, 2])
    sc = res.speed_curves.get((label, group))
    if sc is not None:
        f_.plot(sc[0], sc[1], "o-", color="C2", ms=3)
        f_.set_xlabel("speed (cm/s)", fontsize=8)
        f_.set_ylabel("rate (Hz)", fontsize=8)
        f_.set_title(f"speed tuning (score r = {r['speed_score']:.2f})", fontsize=8)
        f_.set_ylim(bottom=0)
    f_.tick_params(labelsize=7)
    fig.suptitle(f"{group} · {label}" + (f"   → {r['cell_type']} cell" if r.get("cell_type") else ""), fontsize=9)


PLACE_METRICS = {"info_bits_spike": ("Spatial information (bits/spike)", "info_q"), "peak_rate_hz": ("Peak rate (Hz)", None),
                 "sparsity": ("Sparsity", None), "stability": ("Split-half stability (r)", "stab_p_surr"),
                 "speed_score": ("Speed score (r)", None)}
HD_METRICS = {"mvl": ("MVL of the tuning curve", "mvl_q"), "hd_info_bits_spike": ("Directional information (bits/spike)", "hd_info_p_surr"),
              "hd_peak_rate_hz": ("Peak rate (Hz)", None), "hd_stability": ("Split-half stability (r)", "hd_stab_p_surr"),
              "speed_score": ("Speed score (r)", None)}


def plot_spatial_metrics(fig, res: SpatialResult, kind="place", kinds=None, by="group"):
    metrics = PLACE_METRICS if kind == "place" else HD_METRICS
    d = res.stats
    if kinds:
        d = d[d["kind"].isin(kinds)]
    d = d[~d["low_n_place" if kind == "place" else "low_n_hd"].astype(bool)] if len(d) else d
    if d.empty:
        return _empty(fig, "no group has enough spikes")
    if by == "region":
        d = d[d["kind"] == "unit"] if (d["kind"] == "unit").any() else d
        groups = sorted(d["region"].replace("", "?").unique())
    else:
        groups = [g for g in res.groups if g in set(d["group"])]
    labels = sorted(d["label"].unique())
    cmap = dict(zip(labels, [matplotlib.colormaps["tab10"].colors[i % 10] for i in range(len(labels))]))
    fig.clear()
    many = len(groups) > 6
    fig.set_size_inches(narrow_width(len(groups), len(labels)), 1.8 * len(metrics) + (2.0 if many else 1.4))
    axes = np.atleast_1d(fig.subplots(len(metrics), 1, sharex=True))
    for ax, (col, (name, pcol)) in zip(axes, metrics.items()):
        mean, sig, err, pts = {}, {}, {}, {}
        for lab in labels:
            for g in groups:
                if by == "region":
                    v = d[(d["label"] == lab) & (d["region"].replace("", "?") == g)][col].dropna().to_numpy(float)
                    if len(v):
                        mean[(g, lab)], pts[(g, lab)] = float(v.mean()), v
                        err[(g, lab)] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
                else:
                    r = d[(d["group"] == g) & (d["label"] == lab)]
                    if len(r) and np.isfinite(r[col].iloc[0]):
                        mean[(g, lab)] = float(r[col].iloc[0])
                        sig[(g, lab)] = bool(pcol and np.isfinite(r[pcol].iloc[0]) and r[pcol].iloc[0] < 0.05)
        dot_panel(ax, groups, labels, cmap, mean, err, pts, sig=sig, size=6)
        ax.set_ylabel(name, fontsize=7)
    axes[-1].set_xticklabels(groups, rotation=60 if many else 0, ha="right" if many else "center", fontsize=8)
    axes[-1].legend(ncol=min(len(labels), 4), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.45 if many else -0.3), frameon=False)
    axes[0].set_title(("Place" if kind == "place" else "Head direction") + " metrics   "
                      + ("(small dots = units, big dot = mean ± SEM)" if by == "region" else "(* FDR q < 0.05)"), fontsize=9)
    fig.tight_layout()


def plot_remapping(fig, res: SpatialResult):
    rm = res.remap
    if rm is None or rm.empty:
        return _empty(fig, "needs at least two labels (behaviour epochs) and units with place maps in both")
    pairs = sorted(set(zip(rm["label_a"], rm["label_b"])))
    fig.clear()
    fig.set_size_inches(11, 7)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    rm = rm.assign(region=rm["region"].replace("", "?"))
    cols = [("spatial_corr", "map correlation between labels"), ("peak_shift_cm", "shift of the peak (cm)"), ("mean_rate_index", "rate index (b-a)/(a+b)")]
    cmap = {f"{a} vs {b}": matplotlib.colormaps["tab10"].colors[i % 10] for i, (a, b) in enumerate(pairs)}
    regions = sorted(rm["region"].unique())
    for j, (col, ttl) in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        mean, err, pts = {}, {}, {}
        for (a, b) in pairs:
            for reg in regions:
                v = rm[(rm["label_a"] == a) & (rm["label_b"] == b) & (rm["region"] == reg)][col].dropna().to_numpy(float)
                if len(v):
                    k = f"{a} vs {b}"
                    mean[(reg, k)], pts[(reg, k)] = float(v.mean()), v
                    err[(reg, k)] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        dot_panel(ax, regions, list(cmap), cmap, mean, err, pts, size=6)
        ax.set_xticklabels(regions, fontsize=8)
        ax.set_title(ttl, fontsize=8)
        if col in ("mean_rate_index", "spatial_corr"):
            ax.axhline(0, color="0.5", lw=0.8)
        if j == 0:
            ax.legend(fontsize=6, frameon=False, loc="lower left")
    for i, (pr, pv) in enumerate(list(res.pv_remap.items())[:3]):
        ax = fig.add_subplot(gs[1, i])
        im = ax.imshow(pv, cmap="RdBu_r", vmin=-1, vmax=1, extent=(0, res.x_edges[-1], res.y_edges[-1], 0), interpolation="nearest")
        ax.set_title(f"PV correlation {pr[0]} vs {pr[1]}\nmean {np.nanmean(pv):.2f}", fontsize=8)
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle("Remapping between labels", fontsize=9)


def plot_decoding(fig, res: SpatialResult, label=None):
    if not res.decode:
        return _empty(fig, "decoding needs >= 5 units with a place map (single units) and the place analysis")
    label = label if label in res.decode else sorted(res.decode)[0]
    D = res.decode[label]
    fig.clear()
    fig.set_size_inches(13, 6.6)
    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.45)
    for j, (k, nm) in enumerate(((0, "x"), (1, "y"))):
        ax = fig.add_subplot(gs[0, j])
        ax.scatter(D["true_xy"][:, k], D["est_xy"][:, k], s=2, alpha=0.3, color="0.3", lw=0)
        lim = [0, res.x_edges[-1] if k == 0 else res.y_edges[-1]]
        ax.plot(lim, lim, "r-", lw=0.8)
        ax.set_xlabel(f"real {nm} (cm)", fontsize=8)
        ax.set_ylabel(f"decoded {nm} (cm)", fontsize=8)
        ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[0, 2])
    ax.hist(D["err_cm"], bins=40, color="0.5")
    ax.axvline(D["median_err_cm"], color="r", lw=1.5, label=f"median {D['median_err_cm']:.1f} cm")
    ax.axvline(D["null_median_cm"], color="k", ls="--", lw=1, label=f"shuffled {D['null_median_cm']:.1f} cm")
    ax.set_xlabel("position error (cm)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    ax.set_title(f"p = {D['p_pos']:.3g}", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[0, 3])
    ax.hist(D["null_pos"], bins=20, color="0.7")
    ax.axvline(D["median_err_cm"], color="r", lw=1.5)
    ax.set_xlabel("median error of shuffles (cm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(D["true_hd"], D["est_hd"], s=2, alpha=0.3, color="0.3", lw=0)
    ax.plot([0, 360], [0, 360], "r-", lw=0.8)
    ax.set_xlabel("real direction (deg)", fontsize=8)
    ax.set_ylabel("decoded direction (deg)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 1])
    ax.hist(D["err_hd_deg"], bins=36, range=(0, 180), color="0.5")
    ax.axvline(D["median_err_hd_deg"], color="r", lw=1.5, label=f"median {D['median_err_hd_deg']:.0f}°")
    ax.axvline(D["null_median_hd_deg"], color="k", ls="--", lw=1, label=f"shuffled {D['null_median_hd_deg']:.0f}°")
    ax.set_xlabel("direction error (deg)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    ax.set_title(f"p = {D['p_hd']:.3g}", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 2])
    fe = np.array(D["median_err_by_fold_cm"])
    ax.scatter(np.arange(len(fe)), fe, color="C0", s=25, zorder=3)
    ax.errorbar([len(fe) + 0.4], [fe.mean()], yerr=[fe.std(ddof=1) / np.sqrt(len(fe)) if len(fe) > 1 else 0], fmt="o", color="k", capsize=3)
    ax.axhline(D["null_median_cm"], color="k", ls="--", lw=0.8)
    ax.set_xticks(list(range(len(fe))) + [len(fe) + 0.4])
    ax.set_xticklabels([f"fold {i + 1}" for i in range(len(fe))] + ["mean ± SEM"], fontsize=7, rotation=45)
    ax.set_ylabel("median position error (cm)", fontsize=8)
    ax.set_title("per fold (dashed = shuffled)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 3])
    n = min(len(D["t_s"]), 400)
    ax.plot(D["t_s"][:n], D["true_xy"][:n, 0], color="k", lw=0.8, label="real x")
    ax.plot(D["t_s"][:n], D["est_xy"][:n, 0], color="r", lw=0.8, label="decoded x")
    ax.set_xlabel("time since LED (s)", fontsize=8)
    ax.set_ylabel("x (cm)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=7)
    fig.suptitle(f"Population decoding · {label} · {D['n_units']} units · {D['bin_s'] * 1000:.0f} ms bins · {D['n_bins']} bins", fontsize=9)

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import signal

from . import core
from .core import TimeBase, dot_panel, load_lfp_traces, region_names, resolve_mouse_dir


DEFAULT_BANDS = {
    "theta": (5.0, 10.0),
    "low_gamma": (30.0, 60.0),
    "high_gamma": (60.0, 100.0),
}
DEFAULT_TOTAL_RANGE = (1.0, 100.0)
DEFAULT_NPERSEG_S = 1.0
DEFAULT_LINE_HZ = 50.0


def welch_psd(x: np.ndarray, fs: float, nperseg_s: float = DEFAULT_NPERSEG_S,
              overlap: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(int(round(nperseg_s * fs)), x.shape[0])
    noverlap = int(nperseg * overlap)
    rows = []
    for i in range(x.shape[1]):
        f, p = signal.welch(x[:, i].astype(np.float64), fs=fs, window="hann",
                            nperseg=nperseg, noverlap=noverlap, detrend="constant")
        rows.append(p)
    return f, np.vstack(rows)


def interpolate_line_noise(freqs: np.ndarray, psd: np.ndarray, line_hz: float | None = DEFAULT_LINE_HZ,
                           half_width: float | None = None, harmonics: int = 2) -> np.ndarray:
    if not line_hz:
        return psd
    if half_width is None:
        half_width = max(1.0, 2.5 * float(freqs[1] - freqs[0]))
    psd = psd.copy()
    for k in range(1, harmonics + 1):
        c = line_hz * k
        if c >= freqs[-1]:
            break
        bad = np.abs(freqs - c) <= half_width
        if not bad.any() or bad.all():
            continue
        for i in range(psd.shape[0]):
            psd[i, bad] = np.interp(freqs[bad], freqs[~bad], psd[i, ~bad])
    return psd


def check_bands(bands: dict, fs: float, lfp_fmax: float | None = None) -> list[str]:
    warns = []
    for name, (lo, hi) in bands.items():
        if not 0 <= lo < hi:
            raise ValueError(f"Band '{name}': need 0 <= low < high (got {lo}-{hi}).")
        if hi > fs / 2:
            raise ValueError(f"Band '{name}': high edge {hi} Hz is above Nyquist ({fs / 2:.0f} Hz).")
        if lfp_fmax is not None and hi > lfp_fmax:
            warns.append(f"Band '{name}' extends to {hi:g} Hz but the LFP was low-passed at {lfp_fmax:g} Hz.")
    return warns


def band_powers(freqs: np.ndarray, psd: np.ndarray, bands: dict,
                total_range: tuple[float, float] = DEFAULT_TOTAL_RANGE) -> dict:
    df = float(freqs[1] - freqs[0])
    t_lo, t_hi = total_range
    total = psd[:, (freqs >= t_lo) & (freqs < t_hi)].sum(axis=1) * df
    out = {}
    for name, (lo, hi) in bands.items():
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            raise ValueError(f"Band '{name}' ({lo}-{hi} Hz) contains no frequency bin "
                             f"(resolution {df:.2f} Hz). Widen it or use a longer Welch window.")
        a = psd[:, m].sum(axis=1) * df
        out[name] = {"abs": a, "rel": a / total, "peak_hz": freqs[m][np.argmax(psd[:, m], axis=1)]}
    return out


def region_average(data: np.ndarray, channels: list[str], regions: dict
                   ) -> tuple[np.ndarray, list[str], dict]:
    names, cols, reg_map = [], [], {}
    for region in region_names(regions):
        idx = [i for i, c in enumerate(channels) if regions.get(c) == region]
        if idx:
            cols.append(data[:, idx].mean(axis=1, dtype=np.float64).astype(np.float32))
            names.append(f"{region}_avg")
            reg_map[f"{region}_avg"] = region
    if not names:
        raise ValueError("No channel is assigned to a region in the preprocessing metadata, "
                         "so region averages cannot be built.")
    return np.stack(cols, axis=1), names, reg_map


@dataclass
class AnalysisResult:
    recording: str
    fs: float
    channels: list
    regions: dict
    windows: pd.DataFrame
    bands: pd.DataFrame
    freqs: np.ndarray
    psd: np.ndarray
    psd_windows: pd.DataFrame
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def analyze_traces(data: np.ndarray, fs: float, channels: list[str], regions: dict,
                   windows: pd.DataFrame, bands: dict = DEFAULT_BANDS,
                   nperseg_s: float = DEFAULT_NPERSEG_S, total_range=DEFAULT_TOTAL_RANGE,
                   line_hz: float | None = DEFAULT_LINE_HZ, recording: str = "") -> AnalysisResult:
    ok = windows[windows["status"] == "ok"].reset_index(drop=True)
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))

    nperseg = int(round(nperseg_s * fs))
    rows, psd_all = [], []
    freqs = None
    for w_id, w in ok.iterrows():
        s0, s1 = int(w["sample_start"]), int(w["sample_end"])
        if s1 - s0 < nperseg:
            raise ValueError(f"Window {w_id} ({(s1 - s0) / fs:.2f} s) is shorter than the Welch "
                             f"segment ({nperseg_s} s). Lower the Welch window.")
        freqs, psd = welch_psd(data[s0:s1], fs, nperseg_s)
        psd = interpolate_line_noise(freqs, psd, line_hz)
        psd_all.append(psd)
        bp = band_powers(freqs, psd, bands, total_range)
        for band, vals in bp.items():
            for ci, ch in enumerate(channels):
                rows.append({
                    "recording": recording, "window_id": int(w["segment_index"]), "label": w["label"],
                    "channel": ch, "region": regions.get(ch, "other"), "band": band,
                    "abs_power_uV2": float(vals["abs"][ci]), "rel_power": float(vals["rel"][ci]),
                    "peak_hz": float(vals["peak_hz"][ci]),
                    "sample_start": s0, "sample_end": s1,
                })
    return AnalysisResult(
        recording=recording, fs=fs, channels=list(channels), regions=dict(regions),
        windows=windows, bands=pd.DataFrame(rows), freqs=freqs, psd=np.stack(psd_all),
        psd_windows=ok,
        params={"bands": {k: list(v) for k, v in bands.items()}, "nperseg_s": nperseg_s,
                "total_range": list(total_range), "line_noise_interpolated_hz": line_hz},
    )


def analyze_lfp_epochs(mouse_dir, *, bands: dict = DEFAULT_BANDS, nperseg_s: float = DEFAULT_NPERSEG_S,
                       total_range=DEFAULT_TOTAL_RANGE, line_hz: float | None = DEFAULT_LINE_HZ,
                       channel_mode: str = "channels", mode: str = "whole", interval=(None, None),
                       time_ref: str = "led", scorer_path=None, labels=None,
                       epoch_type: str = core.DEFAULT_EPOCH_TYPE, window_s: float = core.DEFAULT_WINDOW_S,
                       fps: float = core.DEFAULT_BEHAVIOR_FPS, led_frame: int | None = None,
                       min_window_s: float = core.DEFAULT_MIN_WINDOW_S, log=print) -> AnalysisResult:
    mouse_dir = resolve_mouse_dir(mouse_dir)
    name = mouse_dir.name
    data, fs, channels, regions, meta = load_lfp_traces(mouse_dir)
    n = data.shape[0]
    warns = check_bands(bands, fs, meta.get("lfp_processing", {}).get("fmax_hz"))
    log(f"[{name}] LFP {fs:.4f} Hz, {n / fs / 60:.2f} min, {len(channels)} channels")
    windows, led_frame, qc, w2 = core.build_windows(
        mouse_dir, TimeBase(fs, n), mode=mode, interval=interval, time_ref=time_ref, scorer_path=scorer_path,
        labels=labels, epoch_type=epoch_type, window_s=window_s, fps=fps, led_frame=led_frame,
        min_window_s=max(min_window_s, nperseg_s), block_s=max(core.DEFAULT_BLOCK_S, 4 * nperseg_s),
        log=log)
    warns += w2
    if channel_mode == "region_average":
        data, channels, regions = region_average(data, channels, regions)
    elif channel_mode != "channels":
        raise ValueError("channel_mode must be 'channels' or 'region_average'.")
    res = analyze_traces(data, fs, channels, regions, windows, bands, nperseg_s, total_range, line_hz,
                         recording=name)
    res.sync, res.warnings = qc, warns
    res.params.update({"mode": mode, "interval": list(interval), "time_ref": time_ref, "epoch_type": epoch_type,
                       "window_s": window_s, "labels": labels, "behavior_fps": fps, "led_frame": led_frame,
                       "channel_mode": channel_mode, "windows_from": "core.build_windows"})
    for w in warns:
        log("WARNING: " + w)
    return res


def summarize(results: list[AnalysisResult]) -> pd.DataFrame:
    allb = pd.concat([r.bands for r in results], ignore_index=True)
    per_window = (allb.groupby(["recording", "window_id", "label", "region", "band"], as_index=False)
                  [["abs_power_uV2", "rel_power", "peak_hz"]].mean())
    out = (per_window.groupby(["recording", "label", "region", "band"], as_index=False)
           .agg(n_windows=("window_id", "size"),
                abs_mean=("abs_power_uV2", "mean"), abs_sem=("abs_power_uV2", "sem"),
                rel_mean=("rel_power", "mean"), rel_sem=("rel_power", "sem"),
                peak_hz_mean=("peak_hz", "mean")))
    return out


def group_psd(results: list[AnalysisResult]) -> dict:
    freqs = results[0].freqs
    pooled: dict = {}
    for r in results:
        regions = sorted(set(r.regions.get(c, "other") for c in r.channels))
        for region in regions:
            idx = [i for i, c in enumerate(r.channels) if r.regions.get(c, "other") == region]
            for label in r.psd_windows["label"].unique():
                w_idx = np.flatnonzero(r.psd_windows["label"].to_numpy() == label)
                arr = r.psd[np.ix_(w_idx, idx)].mean(axis=1)
                pooled.setdefault((label, region), []).append(arr)
    out = {}
    for key, arrs in pooled.items():
        a = np.vstack(arrs)
        sem = a.std(axis=0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros(a.shape[1])
        out[key] = (freqs, a.mean(axis=0), sem, len(a))
    return out


def spectra_mean_table(results: list[AnalysisResult]) -> pd.DataFrame:
    rows = []
    for (label, region), (freqs, mean, sem, n) in group_psd(results).items():
        rows.append(pd.DataFrame({"recording": results[0].recording, "label": label, "region": region, "n_windows": n,
                                  "frequency_hz": freqs, "psd_mean_uV2_per_hz": mean, "psd_sem_uV2_per_hz": sem}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def spectra_window_table(results: list[AnalysisResult]) -> pd.DataFrame:
    parts = []
    for r in results:
        for wi, w in enumerate(r.psd_windows.itertuples()):
            for ci, ch in enumerate(r.channels):
                head = pd.DataFrame({"recording": [r.recording], "window_id": [int(w.segment_index)], "label": [w.label],
                                     "sample_start": [int(w.sample_start)], "sample_end": [int(w.sample_end)],
                                     "channel": [ch], "region": [r.regions.get(ch, "other")]})
                spec = pd.DataFrame(r.psd[wi, ci][None, :], columns=[f"f_{f:g}_hz" for f in r.freqs])
                parts.append(pd.concat([head, spec], axis=1))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def export_results(results: list[AnalysisResult], out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "bands_long.csv": pd.concat([r.bands for r in results], ignore_index=True),
        "summary.csv": summarize(results),
        "windows.csv": pd.concat([r.windows for r in results], ignore_index=True),
        "sync_qc.csv": pd.DataFrame([{"recording": r.recording, **r.sync} for r in results]),
        "spectra_mean.csv": spectra_mean_table(results),
        "spectra_per_window.csv": spectra_window_table(results),
    }
    paths = []
    for fname, df in files.items():
        p = out_dir / fname
        df.to_csv(p, index=False)
        paths.append(p)
    p = out_dir / "params.json"
    p.write_text(json.dumps({r.recording: r.params for r in results}, indent=2, default=str))
    paths.append(p)
    return paths


def plot_results(fig, results: list, use_rel: bool = True, psd_scale: str = "log") -> None:
    colors = matplotlib.colormaps["tab10"].colors
    bands = results[0].params["bands"]
    total_hi = results[0].params["total_range"][1]

    fig.clear()
    fig.set_size_inches(10.5, 4.8)
    ax_psd, ax_bar = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})

    gp = group_psd(results)
    keys = sorted(gp)
    ymin, ymax = np.inf, 0.0
    for i, key in enumerate(keys):
        f, mean, sem, n = gp[key]
        c = colors[i % 10]
        ax_psd.plot(f, mean, color=c, lw=1.2, label=f"{key[0]} · {key[1]} (n={n})")
        lo_band = np.maximum(mean - np.nan_to_num(sem), mean * 0.2)
        ax_psd.fill_between(f, lo_band, mean + np.nan_to_num(sem), color=c, alpha=0.2, lw=0)
        ok = (f > 0) & (f <= total_hi) & np.isfinite(mean) & (mean > 0)
        if ok.any():
            ymin = min(ymin, float(mean[ok].min()))
            ymax = max(ymax, float((mean + np.nan_to_num(sem))[ok].max()))
    for j, (name, (lo, hi)) in enumerate(bands.items()):
        ax_psd.axvspan(lo, hi, color="0.5", alpha=0.08 if j % 2 else 0.16, lw=0)
        ax_psd.text((lo + hi) / 2, 0.98, name, transform=ax_psd.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color="0.3")
    if psd_scale == "log":
        ax_psd.set_yscale("log")
        if np.isfinite(ymin) and ymax > 0:
            ax_psd.set_ylim(ymin * 0.6, ymax * 1.6)
    else:
        ax_psd.set_ylim(0, ymax * 1.08 if ymax > 0 else 1)
    ax_psd.set_xlim(0, total_hi)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("PSD (µV²/Hz)")
    ax_psd.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    s = summarize(results)
    s = s.groupby(["label", "region", "band"], as_index=False).mean(numeric_only=True)
    groups = sorted(set(zip(s["label"], s["region"])))
    names = list(bands)
    series = [f"{lab} · {reg}" for lab, reg in groups]
    cmap = {sr: colors[i % 10] for i, sr in enumerate(series)}
    mean, err, pts = {}, {}, {}
    allb = pd.concat([r.bands for r in results], ignore_index=True)
    per_win = (allb.groupby(["recording", "window_id", "label", "region", "band"], as_index=False)
               [["abs_power_uV2", "rel_power"]].mean())
    col = "rel_power" if use_rel else "abs_power_uV2"
    for (lab, reg), sr in zip(groups, series):
        sub = s[(s.label == lab) & (s.region == reg)].set_index("band").reindex(names)
        m = sub["rel_mean" if use_rel else "abs_mean"].to_numpy()
        e = np.nan_to_num(sub["rel_sem" if use_rel else "abs_sem"].to_numpy())
        for nm, mi, ei in zip(names, m, e):
            mean[(nm, sr)], err[(nm, sr)] = mi, ei
            v = per_win[(per_win.label == lab) & (per_win.region == reg) & (per_win.band == nm)][col].to_numpy(float)
            if len(v):
                pts[(nm, sr)] = v
    dot_panel(ax_bar, names, series, cmap, mean, err, pts, spread=0.2)
    ax_bar.set_xticklabels(names)
    ax_bar.set_ylabel("Relative power" if use_rel else "Band power (µV²)")
    ax_bar.set_ylim(bottom=0)
    nwin = per_win.groupby(["label", "region"])["window_id"].nunique()
    h, _ = ax_bar.get_legend_handles_labels()
    ax_bar.legend(h, [f"{sr}: mean ± SEM, n={int(nwin.get((lab, reg), 0))}" for (lab, reg), sr in zip(groups, series)],
                  fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    ax_bar.set_title("small dots = single epochs / blocks", fontsize=8)

    fig.tight_layout()

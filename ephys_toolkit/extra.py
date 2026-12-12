from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib
import matplotlib.colors
import matplotlib.lines
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import signal, stats

from . import core, lfp as la, phase as pl, spikes as sa
from .core import dot_panel, narrow_width

WK_KEYS = ("mode", "interval", "time_ref", "scorer_path", "labels", "epoch_type", "window_s", "fps", "led_frame",
           "min_window_s")


def _windows(mouse_dir, src, log, wk: dict):
    return core.build_windows(mouse_dir, src, log=log, **{k: wk[k] for k in WK_KEYS if k in wk})


def _ranges(lo: np.ndarray, hi: np.ndarray):
    n = np.maximum(hi - lo, 0)
    tot = int(n.sum())
    if tot == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    wid = np.repeat(np.arange(len(lo)), n)
    idx = np.arange(tot) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    return idx.astype(np.int64), wid


def _epoch_info(recording, ok: pd.DataFrame, fs: float) -> pd.DataFrame:
    rows = []
    for lab, d in ok.groupby("label", sort=True):
        rows.append(pd.DataFrame({
            "recording": recording, "label": lab, "epoch": np.arange(1, len(d) + 1),
            "segment_index": d["segment_index"].to_numpy() if "segment_index" in d else np.arange(len(d)),
            "start_s": d["sample_start"].to_numpy() / fs, "end_s": d["sample_end"].to_numpy() / fs,
            "duration_s": (d["sample_end"].to_numpy() - d["sample_start"].to_numpy()) / fs}))
    return pd.concat(rows, ignore_index=True)


def _sem(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


DEFAULT_CFC_PHASE_BANDS = {"theta": (5.0, 10.0)}
DEFAULT_CFC_AMP_BANDS = {"low_gamma": (30.0, 60.0), "high_gamma": (60.0, 100.0)}
DEFAULT_CFC_BINS = 18
DEFAULT_COMO_PHASE = (3.0, 15.0, 1.0, 2.0)
DEFAULT_COMO_AMP = (30.0, 110.0, 10.0, 20.0)


def _mi(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, float)
    nb = P.shape[-1]
    s = P.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = P / s
        h = -np.where(Q > 0, Q * np.log(Q), 0.0).sum(axis=-1)
    return (np.log(nb) - h) / np.log(nb)


def _pbin(u: np.ndarray, nb: int) -> np.ndarray:
    ph = np.angle(u)
    return np.clip(((ph + np.pi) / (2 * np.pi) * nb).astype(np.int16), 0, nb - 1).astype(np.int8)


@dataclass
class CFCResult:
    recording: str
    fs: float
    windows: pd.DataFrame
    stats: pd.DataFrame
    epoch_stats: pd.DataFrame
    epoch_info: pd.DataFrame
    profile: dict
    como: dict
    bin_centers_deg: np.ndarray
    sources: dict
    phase_bands: dict
    amp_bands: dict
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    phasefreq: dict = field(default_factory=dict)
    trig: dict = field(default_factory=dict)
    trig_stats: pd.DataFrame = None
    trig_epoch: pd.DataFrame = None


def run_cfc(mouse_dir, *, lfp_sources=None, phase_bands=None, amp_bands=None, filter_order: int = 4,
            notch_hz: float | None = 50.0, n_bins: int = DEFAULT_CFC_BINS, n_surrogates: int = 100,
            min_shift_s: float = 10.0, min_epoch_s: float = 2.0, comodulogram: bool = True,
            como_phase=DEFAULT_COMO_PHASE, como_amp=DEFAULT_COMO_AMP, seed: int = 0, log=print, alternatives: bool = True,
            **wk) -> CFCResult:
    phase_bands = dict(phase_bands or DEFAULT_CFC_PHASE_BANDS)
    amp_bands = dict(amp_bands or DEFAULT_CFC_AMP_BANDS)
    if isinstance(lfp_sources, str):
        lfp_sources = core.parse_tokens(lfp_sources)
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    data, fs, channels, regions, meta = core.load_lfp_traces(mouse_dir)
    n = data.shape[0]
    warns = la.check_bands({**phase_bands, **amp_bands}, fs, meta.get("lfp_processing", {}).get("fmax_hz"))
    for pn, (plo, phi) in phase_bands.items():
        for an, (alo, ahi) in amp_bands.items():
            if alo < 2 * phi:
                warns.append(f"Amplitude band {an} starts at {alo:g} Hz, less than 2 x the top of phase band {pn} "
                             f"({phi:g} Hz): the amplitude band may contain the sidebands of the slow oscillation.")
    windows, led_frame, qc, w2 = _windows(mouse_dir, core.TimeBase(fs, n), log, wk)
    warns += w2
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    sources = core.build_lfp_sources(data, channels, regions, lfp_sources)
    del data
    einfo = _epoch_info(mouse_dir.name, ok, fs)
    win = {}
    for lab, d in ok.groupby("label", sort=True):
        lo, hi = d["sample_start"].to_numpy(np.int64), d["sample_end"].to_numpy(np.int64)
        idx, wid = _ranges(lo, hi)
        win[lab] = dict(lo=lo, hi=hi, idx=idx, wid=wid, nwin=len(lo), dur=(hi - lo) / fs)
    rng = np.random.default_rng(seed)
    min_shift = int(min_shift_s * fs)
    if n < 4 * min_shift:
        min_shift = n // 4
        warns.append(f"Recording is short: surrogate shifts are limited to >= {min_shift / fs:.1f} s.")
    shifts = rng.integers(min_shift, n - min_shift, n_surrogates) if n_surrogates > 0 else np.array([], int)
    centers = ((np.arange(n_bins) + 0.5) / n_bins * 360.0 - 180.0) % 360.0
    order = np.argsort(centers)
    rows, ep_rows, profile, como = [], [], {}, {}
    pf_all, trig_all, tstat_rows, tep_rows = {}, {}, [], []
    for sname, (tr, sreg) in sources.items():
        log(f"[{sname}] filtering amplitude bands: " + ", ".join(amp_bands))
        x = pl.notch_filter(tr, fs, notch_hz)
        env = {an: pl.bandpass_phase(x, fs, lo, hi, filter_order)[1] for an, (lo, hi) in amp_bands.items()}
        env_grid, ac_grid = {}, np.arange(como_amp[0], como_amp[1] + 1e-9, como_amp[2])
        if alternatives:
            for fa in ac_grid:
                lo_, hi_ = fa - como_amp[3] / 2, fa + como_amp[3] / 2
                if lo_ > 0 and hi_ < 0.95 * fs / 2:
                    env_grid[float(fa)] = pl.bandpass_phase(x, fs, lo_, hi_, filter_order)[1]
        for pn, (plo, phi) in phase_bands.items():
            log(f"[{sname}] phase band {pn} ({plo:g}-{phi:g} Hz)")
            u, _ = pl.bandpass_phase(x, fs, plo, phi, filter_order)
            pb = _pbin(u, n_bins)
            if alternatives:
                pf, tg, ts, te = _cfc_alternatives(u, pb, env, env_grid, fs, win, n_bins, order, einfo, mouse_dir.name, sname, pn, 0.5 * (plo + phi))
                pf_all.update(pf)
                trig_all.update(tg)
                tstat_rows += ts
                tep_rows += te
            for lab, w in win.items():
                idx, wid, nwin = w["idx"], w["wid"], w["nwin"]
                if len(idx) == 0:
                    continue
                b, uu = pb[idx].astype(np.int64), u[idx].astype(np.complex128)
                cnt_all = np.bincount(b, minlength=n_bins).astype(float)
                cnt_w = np.bincount(wid * n_bins + b, minlength=nwin * n_bins).reshape(nwin, n_bins).astype(float)
                for an, (alo, ahi) in amp_bands.items():
                    a = env[an][idx].astype(np.float64)
                    sums = np.bincount(b, weights=a, minlength=n_bins)
                    prof = np.where(cnt_all > 0, sums / np.where(cnt_all > 0, cnt_all, 1), np.nan)
                    enough = np.all(cnt_all > 0)
                    mi = float(_mi(prof)) if enough else np.nan
                    z = complex((a * uu).sum())
                    mvl = abs(z) / (np.sqrt(len(a)) * np.sqrt((a ** 2).sum())) if len(a) else np.nan
                    null = np.full(len(shifts), np.nan)
                    if enough:
                        for k, d in enumerate(shifts):
                            a_s = env[an][(idx + int(d)) % n]
                            s_k = np.bincount(b, weights=a_s, minlength=n_bins)
                            null[k] = float(_mi(s_k / np.where(cnt_all > 0, cnt_all, 1)))
                    nm, nsd = (float(np.nanmean(null)), float(np.nanstd(null, ddof=1))) if len(shifts) > 1 else (np.nan, np.nan)

                    sw = np.bincount(wid * n_bins + b, weights=a, minlength=nwin * n_bins).reshape(nwin, n_bins)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pw = sw / cnt_w
                    valid = np.all(cnt_w > 0, axis=1) & (w["dur"] >= min_epoch_s)
                    mi_w = np.where(valid, _mi(np.where(valid[:, None], pw, 1.0)), np.nan)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pw_n = np.where(valid[:, None], pw / pw.sum(axis=1, keepdims=True), np.nan)
                    profile[(lab, sname, pn, an)] = {
                        "pooled": (prof / np.nansum(prof))[order] if enough else np.full(n_bins, np.nan),
                        "per_epoch": pw_n[:, order], "mean_amp_uV": prof[order]}
                    ei = einfo[einfo["label"] == lab]
                    ep_rows.append(pd.DataFrame({
                        "recording": mouse_dir.name, "label": lab, "epoch": ei["epoch"].to_numpy(),
                        "start_s": ei["start_s"].to_numpy(), "end_s": ei["end_s"].to_numpy(),
                        "duration_s": ei["duration_s"].to_numpy(), "lfp_source": sname, "lfp_region": sreg,
                        "phase_band": pn, "amp_band": an, "mi": mi_w}))
                    rows.append({
                        "recording": mouse_dir.name, "label": lab, "lfp_source": sname, "lfp_region": sreg,
                        "phase_band": pn, "phase_lo": plo, "phase_hi": phi, "amp_band": an, "amp_lo": alo, "amp_hi": ahi,
                        "n_windows": nwin, "window_time_s": float(w["dur"].sum()), "n_samples": len(a), "mi": mi,
                        "mvl_norm": mvl, "pref_phase_deg": float(np.degrees(np.angle(z)) % 360),
                        "mi_null_mean": nm, "mi_null_sd": nsd,
                        "mi_z": (mi - nm) / nsd if enough and nsd and np.isfinite(nsd) and nsd > 0 else np.nan,
                        "mi_p_surr": (1 + float((null[np.isfinite(null)] >= mi).sum())) / (1 + int(np.isfinite(null).sum()))
                        if enough and len(shifts) > 1 else np.nan,
                        "n_epochs_valid": int(valid.sum()), "mi_epoch_mean": float(np.nanmean(mi_w)) if valid.any() else np.nan,
                        "mi_epoch_sem": _sem(mi_w)})
            del u, pb
        if comodulogram:
            como.update(_comodulogram(x, fs, sname, win, n_bins, filter_order, como_phase, como_amp, log))
        del env, env_grid, x
    stats_df = pd.DataFrame(rows)
    for w_ in warns:
        log("WARNING: " + w_)
    params = {"lfp_sources": {k: v[1] for k, v in sources.items()}, "phase_bands": {k: list(v) for k, v in phase_bands.items()},
              "amp_bands": {k: list(v) for k, v in amp_bands.items()}, "filter_order": filter_order, "notch_hz": notch_hz,
              "n_bins": n_bins, "n_surrogates": n_surrogates, "min_shift_s": min_shift_s, "min_epoch_s": min_epoch_s,
              "comodulogram": comodulogram, "comodulogram_phase_centres_from_to_step_width": list(como_phase),
              "comodulogram_amp_centres_from_to_step_width": list(como_amp), "seed": seed,
              **{k: wk.get(k) for k in WK_KEYS if k in wk}}
    return CFCResult(recording=mouse_dir.name, fs=fs, windows=windows, stats=stats_df,
                     epoch_stats=pd.concat(ep_rows, ignore_index=True) if ep_rows else pd.DataFrame(), epoch_info=einfo,
                     profile=profile, como=como, bin_centers_deg=centers[order], sources={k: v[1] for k, v in sources.items()},
                     phase_bands=phase_bands, amp_bands=amp_bands, params=params, sync=qc, warnings=warns,
                     phasefreq=pf_all, trig=trig_all, trig_stats=pd.DataFrame(tstat_rows), trig_epoch=pd.DataFrame(tep_rows))


TRIG_HALF_S = 0.25
TRIG_MIN_EVENTS = 5


def _cfc_alternatives(u, pb, env, env_grid, fs, win, n_bins, order, einfo, rec, sname, pn, centre_hz=7.5):
    n = len(u)
    ang = np.angle(u)
    peaks = np.where((ang[:-1] < 0) & (ang[1:] >= 0) & ((ang[1:] - ang[:-1]) < np.pi))[0] + 1
    L = int(round(TRIG_HALF_S * fs))
    step = max(1, int(round(fs / 400.0)))
    offs = np.arange(-L, L + 1, step)
    lags = offs / fs
    series = {**{("band", an): e for an, e in env.items()}, **{("grid", fa): e for fa, e in env_grid.items()}}
    cos_u = u.real
    pf, tg, stat_rows, ep_rows = {}, {}, [], []
    centers_sorted = (((np.arange(n_bins) + 0.5) / n_bins * 360.0 - 180.0) % 360.0)[order]
    for lab, w in win.items():
        if len(w["idx"]) == 0:
            continue
        idx = w["idx"]
        b = pb[idx].astype(np.int64)
        cnt = np.bincount(b, minlength=n_bins).astype(float)
        grid_fa = sorted(fa for k, fa in series if k == "grid")
        if np.all(cnt > 0) and grid_fa:
            mp = np.full((len(grid_fa), n_bins), np.nan)
            for j, fa in enumerate(grid_fa):
                a = env_grid[fa][idx].astype(np.float64)
                mp[j] = 100 * (np.bincount(b, weights=a, minlength=n_bins) / cnt / a.mean() - 1)
            pf[(lab, sname, pn)] = {"amp_hz": np.array(grid_fa), "phase_deg": centers_sorted, "map": mp[:, order]}
        lo, hi = np.asarray(w["lo"]), np.asarray(w["hi"])
        o = np.argsort(lo)
        k = np.searchsorted(lo[o], peaks, side="right") - 1
        okk = (k >= 0)
        okk[okk] = peaks[okk] < hi[o][k[okk]]
        ev, ew = peaks[okk], o[k[okk]]
        nw = w["nwin"]
        cur = {"lags_s": lags, "named": {}, "grid_hz": np.array(grid_fa), "grid": np.full((nw, len(grid_fa), len(lags)), np.nan),
               "theta": np.full((nw, len(lags)), np.nan), "n_events": np.zeros(nw, int)}
        for key in series:
            cur["named"][key[1]] = np.full((nw, len(lags)), np.nan) if key[0] == "band" else None
        for wi in range(nw):
            e = ev[ew == wi]
            cur["n_events"][wi] = len(e)
            if len(e) < TRIG_MIN_EVENTS:
                continue
            ix = np.clip(e[:, None] + offs[None, :], 0, n - 1)
            cur["theta"][wi] = cos_u[ix].mean(axis=0)
            for key, arr in series.items():
                m_all = float(arr[idx].mean())
                if m_all <= 0:
                    continue
                v = 100 * (arr[ix].mean(axis=0) / m_all - 1)
                if key[0] == "band":
                    cur["named"][key[1]][wi] = v
                else:
                    cur["grid"][wi, grid_fa.index(key[1])] = v
        tg[(lab, sname, pn)] = cur
        for an, M in cur["named"].items():
            if M is None:
                continue
            good = np.isfinite(M).all(axis=1)
            if good.sum() < 1:
                continue
            pooled = np.convolve(M[good].mean(axis=0), np.ones(5) / 5, mode="same")
            half = np.where(np.abs(lags) <= 0.5 / centre_hz)[0]
            i_max, i_min = int(half[np.argmax(pooled[half])]), int(half[np.argmin(pooled[half])])
            win_ = max(1, int(round(0.010 * fs / step)))
            val = lambda i: M[:, max(i - win_, 0):i + win_ + 1].mean(axis=1)
            depth = val(i_max) - val(i_min)
            for wi in range(nw):
                ei = einfo[einfo["label"] == lab]
                ep_rows.append({"recording": rec, "label": lab, "epoch": int(ei["epoch"].iloc[wi]) if wi < len(ei) else wi + 1,
                                "lfp_source": sname, "phase_band": pn, "amp_band": an, "n_theta_cycles": int(cur["n_events"][wi]),
                                "trig_depth_pct": float(depth[wi]) if good[wi] else np.nan})
            stat_rows.append({"recording": rec, "label": lab, "lfp_source": sname, "phase_band": pn, "amp_band": an,
                              "n_epochs_valid": int(good.sum()), "n_theta_cycles": int(cur["n_events"].sum()),
                              "trig_peak_lag_ms": float(lags[i_max] * 1000), "trig_trough_lag_ms": float(lags[i_min] * 1000),
                              "trig_peak_pct": float(pooled[i_max]), "trig_trough_pct": float(pooled[i_min]),
                              "trig_depth_pct": float(np.nanmean(depth[good])), "trig_depth_sem": _sem(depth[good])})
    return pf, tg, stat_rows, ep_rows


def _comodulogram(x, fs, sname, win, n_bins, order, como_phase, como_amp, log):
    p0, p1, pstep, pbw = como_phase
    a0, a1, astep, abw = como_amp
    pc = np.arange(p0, p1 + 1e-9, pstep)
    ac = np.arange(a0, a1 + 1e-9, astep)
    log(f"[{sname}] comodulogram: {len(pc)} phase bands x {len(ac)} amplitude bands")
    pbs = {}
    for fp in pc:
        u, _ = pl.bandpass_phase(x, fs, max(fp - pbw / 2, 0.5), fp + pbw / 2, order)
        pbs[fp] = _pbin(u, n_bins)
    out = {lab: np.full((len(pc), len(ac)), np.nan) for lab in win}
    pb_idx = {lab: {fp: pbs[fp][w["idx"]].astype(np.int64) for fp in pc} for lab, w in win.items()}
    for j, fa in enumerate(ac):
        lo, hi = fa - abw / 2, fa + abw / 2
        if hi >= 0.95 * fs / 2 or lo <= 0:
            continue
        env = pl.bandpass_phase(x, fs, lo, hi, order)[1]
        for lab, w in win.items():
            if len(w["idx"]) == 0:
                continue
            a = env[w["idx"]].astype(np.float64)
            for i, fp in enumerate(pc):
                b = pb_idx[lab][fp]
                cnt = np.bincount(b, minlength=n_bins).astype(float)
                if np.all(cnt > 0):
                    out[lab][i, j] = float(_mi(np.bincount(b, weights=a, minlength=n_bins) / cnt))
    return {(lab, sname): {"phase_hz": pc, "amp_hz": ac, "mi": m} for lab, m in out.items()}


@dataclass
class SpectroResult:
    recording: str
    fs: float
    freqs: np.ndarray
    t: np.ndarray
    spec: dict
    epochs: pd.DataFrame
    bands: dict
    sources: dict
    baseline: tuple
    response: tuple
    summary: pd.DataFrame
    windows: pd.DataFrame
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def normalize_spec(S: np.ndarray, t: np.ndarray, baseline, mode: str = "db") -> np.ndarray:
    if mode == "abs":
        return S
    b = (t >= baseline[0]) & (t < baseline[1])
    if not b.any():
        raise ValueError("The baseline contains no time point.")
    base = S[..., b].mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = S / base
    return 10 * np.log10(r) if mode == "db" else 100 * (r - 1)


def band_traces(res: SpectroResult, label: str, source: str, band: str) -> np.ndarray:
    lo, hi = res.bands[band]
    f = (res.freqs >= lo) & (res.freqs < hi)
    return res.spec[(label, source)][:, f, :].mean(axis=1)


def run_spectrogram(mouse_dir, *, lfp_sources=None, align: str = "start", pre_s: float = 5.0, post_s: float = 10.0,
                    win_s: float = 1.0, step_s: float = 0.1, fmin: float = 1.0, fmax: float = 100.0,
                    notch_hz: float | None = 50.0, bands=None, baseline=None, response=None, log=print, **wk) -> SpectroResult:
    if align not in ("start", "end", "center"):
        raise ValueError("align must be 'start', 'end' or 'center'.")
    if wk.get("mode") != "epochs":
        raise ValueError("The spectrogram is aligned to behaviour segments: choose 'epochs' on page 3.")
    bands = dict(bands or la.DEFAULT_BANDS)
    baseline = tuple(baseline) if baseline and None not in baseline else (-pre_s, 0.0)
    response = tuple(response) if response and None not in response else (0.0, post_s)
    if isinstance(lfp_sources, str):
        lfp_sources = core.parse_tokens(lfp_sources)
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    data, fs, channels, regions, meta = core.load_lfp_traces(mouse_dir)
    n = data.shape[0]
    warns = la.check_bands(bands, fs, meta.get("lfp_processing", {}).get("fmax_hz"))
    windows, led_frame, qc, w2 = _windows(mouse_dir, core.TimeBase(fs, n), log, wk)
    warns += w2
    seg = sa.segments_for_plot(windows)
    if seg.empty:
        raise ValueError("No behaviour segment to align to.")
    seg = seg.sort_values(["label", "start_s"]).reset_index(drop=True)
    anchor = {"start": seg["start_s"], "end": seg["end_s"], "center": (seg["start_s"] + seg["end_s"]) / 2}[align].to_numpy()
    nper, nstep = int(round(win_s * fs)), max(1, int(round(step_s * fs)))
    L = int(round((pre_s + post_s) * fs)) + nper
    starts = np.round((anchor - pre_s) * fs).astype(np.int64) - nper // 2
    inside = (starts >= 0) & (starts + L <= n)
    if (~inside).any():
        warns.append(f"{int((~inside).sum())} of {len(seg)} segments skipped: not {pre_s:g} s before / {post_s:g} s after "
                     "the alignment point inside the recording.")
    seg, starts, anchor = seg[inside].reset_index(drop=True), starts[inside], anchor[inside]
    if seg.empty:
        raise ValueError("No segment has enough recording around it: reduce 'before' / 'after'.")
    sources = core.build_lfp_sources(data, channels, regions, lfp_sources)
    del data
    spec, freqs, t_rel = {}, None, None
    for sname, (tr, _) in sources.items():
        x = pl.notch_filter(tr, fs, notch_hz)
        log(f"[{sname}] spectrograms of {len(seg)} segments")
        per_label = {lab: [] for lab in sorted(seg["label"].unique())}
        for i, s0 in enumerate(starts):
            f, t, S = signal.spectrogram(x[s0:s0 + L], fs, window="hann", nperseg=nper, noverlap=nper - nstep,
                                         detrend="constant", scaling="density", mode="psd")
            keep = (f >= fmin) & (f <= fmax)
            per_label[seg["label"].iloc[i]].append(S[keep].astype(np.float32))
            freqs = f[keep]
            t_rel = -pre_s + np.arange(S.shape[1]) * step_s
        for lab, lst in per_label.items():
            spec[(lab, sname)] = np.stack(lst)
    seg["epoch"] = seg.groupby("label").cumcount() + 1
    seg["align_s"] = anchor
    epochs = seg[["label", "epoch", "segment_index", "start_s", "end_s", "align_s"]].copy()

    res = SpectroResult(recording=mouse_dir.name, fs=fs, freqs=freqs, t=t_rel, spec=spec, epochs=epochs, bands=bands,
                        sources={k: v[1] for k, v in sources.items()}, baseline=baseline, response=response,
                        summary=pd.DataFrame(), windows=windows,
                        params={"align": align, "pre_s": pre_s, "post_s": post_s, "win_s": win_s, "step_s": step_s,
                                "fmin": fmin, "fmax": fmax, "notch_hz": notch_hz, "baseline_s": list(baseline),
                                "response_s": list(response), "bands": {k: list(v) for k, v in bands.items()},
                                "lfp_sources": {k: v[1] for k, v in sources.items()},
                                **{k: wk.get(k) for k in WK_KEYS if k in wk}}, sync=qc, warnings=warns)
    res.summary = _spectro_summary(res)
    for w_ in warns:
        log("WARNING: " + w_)
    return res


def _spectro_summary(res: SpectroResult) -> pd.DataFrame:
    rows = []
    tb = (res.t >= res.baseline[0]) & (res.t < res.baseline[1])
    tr_ = (res.t >= res.response[0]) & (res.t < res.response[1])
    for (lab, s) in res.spec:
        for band in res.bands:
            x = band_traces(res, lab, s, band)
            base, resp = x[:, tb].mean(axis=1), x[:, tr_].mean(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                db = 10 * np.log10(resp / base)
            ok = np.isfinite(db)
            d = db[ok]
            p_t = float(stats.ttest_1samp(d, 0.0).pvalue) if len(d) > 2 else np.nan
            try:
                p_w = float(stats.wilcoxon(d).pvalue) if len(d) > 5 else np.nan
            except ValueError:
                p_w = np.nan
            rows.append({"recording": res.recording, "label": lab, "lfp_source": s, "lfp_region": res.sources[s], "band": band,
                         "band_lo": res.bands[band][0], "band_hi": res.bands[band][1], "n_epochs": int(ok.sum()),
                         "baseline_power": float(np.nanmean(base)), "response_power": float(np.nanmean(resp)),
                         "change_db_mean": float(d.mean()) if len(d) else np.nan, "change_db_sem": _sem(d),
                         "change_pct_mean": float(np.nanmean(100 * (resp / base - 1))) if ok.any() else np.nan,
                         "p_ttest": p_t, "p_wilcoxon": p_w})
    return pd.DataFrame(rows)


def spectro_epoch_table(res: SpectroResult, mode: str = "db") -> pd.DataFrame:
    frames = []
    for (lab, s) in res.spec:
        ep = res.epochs[res.epochs["label"] == lab]
        for band in res.bands:
            x = band_traces(res, lab, s, band)
            db = normalize_spec(x[:, None, :], res.t, res.baseline, "db")[:, 0, :]
            pct = normalize_spec(x[:, None, :], res.t, res.baseline, "pct")[:, 0, :]
            ne, nt = x.shape
            frames.append(pd.DataFrame({
                "recording": res.recording, "label": lab, "lfp_source": s, "band": band,
                "epoch": np.repeat(ep["epoch"].to_numpy(), nt), "time_s": np.tile(res.t, ne), "power": x.ravel(),
                "power_db_vs_baseline": db.ravel(), "power_pct_vs_baseline": pct.ravel()}))
    return pd.concat(frames, ignore_index=True)


@dataclass
class ACGResult:
    recording: str
    fs: float
    stats: pd.DataFrame
    epoch_stats: pd.DataFrame
    acg: dict
    groups: dict
    windows: pd.DataFrame
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _pair_hist(t: np.ndarray, wid: np.ndarray, max_samp: int, bin_samp: int, nb: int) -> np.ndarray:
    cnt = np.zeros(nb, np.int64)
    k = 1
    while k < len(t):
        dt = t[k:] - t[:-k]
        ok = (wid[k:] == wid[:-k]) & (dt < max_samp)
        if not ok.any():
            break
        cnt += np.bincount((dt[ok] // bin_samp).astype(np.int64), minlength=nb)[:nb]
        k += 1
    return cnt


def _acg_rate(t, wid, fs, max_ms, bin_ms):
    nb = int(round(max_ms / bin_ms))
    bin_samp = max(1, int(round(bin_ms * 1e-3 * fs)))
    cnt = _pair_hist(t, wid, int(round(max_ms * 1e-3 * fs)), bin_samp, nb)
    r = cnt / (max(len(t), 1) * bin_ms * 1e-3)
    pos = (np.arange(nb) + 0.5) * bin_ms
    return np.concatenate([-pos[::-1], pos]), np.concatenate([r[::-1], r])


def run_acg(mouse_dir, src, groups: dict, *, merge_ms: float = sa.DEFAULT_MERGE_MS, fine_max_ms: float = 50.0,
            fine_bin_ms: float = 1.0, wide_max_ms: float = 500.0, wide_bin_ms: float = 5.0, burst_isi_ms: float = 6.0,
            refractory_ms: float = 2.0, min_spikes: int = 100, min_spikes_epoch: int = 20, theta_band=(5.0, 10.0),
            log=print, **wk) -> ACGResult:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    windows, led_frame, qc, warns = _windows(mouse_dir, src, log, wk)
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    fs = float(src.fs)
    times = sa.group_event_times(src, groups, merge_ms)
    einfo = _epoch_info(src.mouse, ok, fs)
    thr, ref = burst_isi_ms * 1e-3, refractory_ms * 1e-3
    fc = 0.5 * (theta_band[0] + theta_band[1])
    T = 1.0 / fc
    rows, ep_rows, acg = [], [], {}
    for lab, d in ok.groupby("label", sort=True):
        wlo, whi = d["sample_start"].to_numpy(np.int64), d["sample_end"].to_numpy(np.int64)
        nwin, dur_w = len(wlo), (whi - wlo) / fs
        ei = einfo[einfo["label"] == lab]
        for g, spec in groups.items():
            t, wid = pl._gather(times[g], wlo, whi, with_ids=True)
            n_sp = len(t)
            row = {"recording": src.mouse, "label": lab, "group": g, "kind": spec["kind"], "region": spec.get("region", ""),
                   "n_windows": nwin, "window_time_s": float(dur_w.sum()), "n_spikes": n_sp,
                   "rate_hz": n_sp / dur_w.sum() if dur_w.sum() > 0 else np.nan, "low_n": n_sp < min_spikes}
            nanrow = {k: np.nan for k in ("burst_frac", "burst_rate_hz", "spikes_per_burst", "royer_bi", "refr_viol", "isi_cv",
                                          "isi_cv2", "isi_median_ms", "theta_index", "theta_psd_ratio", "theta_peak_hz")}
            if n_sp < min_spikes:
                rows.append({**row, **nanrow})
                continue
            fine = _acg_rate(t, wid, fs, fine_max_ms, fine_bin_ms)
            wide = _acg_rate(t, wid, fs, wide_max_ms, wide_bin_ms)
            acg[(lab, g)] = {"fine": fine, "wide": wide}
            isi = np.diff(t) / fs
            same = wid[1:] == wid[:-1]
            isi_v = isi[same]
            short = same & (isi < thr)
            inb = np.zeros(n_sp, bool)
            inb[:-1] |= short
            inb[1:] |= short
            starts_b = short & ~np.concatenate([[False], short[:-1]])
            n_b = int(starts_b.sum())
            a, b = isi[:-1], isi[1:]
            pair_ok = same[:-1] & same[1:] & ((a + b) > 0)
            cv2 = float(np.mean(2 * np.abs(b[pair_ok] - a[pair_ok]) / (a[pair_ok] + b[pair_ok]))) if pair_ok.any() else np.nan
            fl, fr = fine
            wl, wr = wide
            m1 = (fl >= 3) & (fl < 5)
            m2 = (wl >= 200) & (wl < 300)
            royer = float(fr[m1].mean() / wr[m2].mean()) if wr[m2].mean() > 0 else np.nan
            pos = wl > 0
            r = wr[pos]
            lag = wl[pos] * 1e-3
            P = r[(lag >= 0.85 * T) & (lag <= 1.15 * T)].mean() if ((lag >= 0.85 * T) & (lag <= 1.15 * T)).any() else np.nan
            Tr = r[(lag >= 0.4 * T) & (lag <= 0.6 * T)].mean() if ((lag >= 0.4 * T) & (lag <= 0.6 * T)).any() else np.nan
            th_idx = float((P - Tr) / (P + Tr)) if np.isfinite(P) and np.isfinite(Tr) and (P + Tr) > 0 else np.nan
            y = (r - r.mean()) * np.hanning(len(r))
            nfft = 2048
            fr_ = np.fft.rfftfreq(nfft, d=wide_bin_ms * 1e-3)
            pw = np.abs(np.fft.rfft(y, nfft)) ** 2
            inb_t = (fr_ >= theta_band[0]) & (fr_ <= theta_band[1])
            base = (fr_ >= 1) & (fr_ <= 40)
            ratio = float(pw[inb_t].max() / pw[base].mean()) if pw[base].mean() > 0 else np.nan
            peak_hz = float(fr_[inb_t][np.argmax(pw[inb_t])]) if inb_t.any() else np.nan
            rows.append({**row, "burst_frac": float(inb.mean()), "burst_rate_hz": n_b / dur_w.sum(),
                         "spikes_per_burst": (short.sum() + n_b) / n_b if n_b else np.nan, "royer_bi": royer,
                         "refr_viol": float((isi_v < ref).mean()) if len(isi_v) else np.nan,
                         "isi_cv": float(isi_v.std() / isi_v.mean()) if len(isi_v) > 1 and isi_v.mean() > 0 else np.nan,
                         "isi_cv2": cv2, "isi_median_ms": float(np.median(isi_v) * 1e3) if len(isi_v) else np.nan,
                         "theta_index": th_idx, "theta_psd_ratio": ratio, "theta_peak_hz": peak_hz})

            n_w = np.bincount(wid, minlength=nwin).astype(float)
            inb_w = np.bincount(wid[inb], minlength=nwin).astype(float)
            cv2_w = np.full(nwin, np.nan)
            if pair_ok.any():
                wp = wid[1:-1][pair_ok]
                v = 2 * np.abs(b[pair_ok] - a[pair_ok]) / (a[pair_ok] + b[pair_ok])
                cnt_p = np.bincount(wp, minlength=nwin)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cv2_w = np.where(cnt_p > 0, np.bincount(wp, weights=v, minlength=nwin) / cnt_p, np.nan)
            good = n_w >= max(min_spikes_epoch, 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                ep_rows.append(pd.DataFrame({
                    "recording": src.mouse, "label": lab, "epoch": ei["epoch"].to_numpy(), "start_s": ei["start_s"].to_numpy(),
                    "duration_s": dur_w, "group": g, "kind": spec["kind"], "region": spec.get("region", ""),
                    "n_spikes": n_w.astype(int), "rate_hz": n_w / dur_w,
                    "burst_frac": np.where(good, inb_w / n_w, np.nan), "isi_cv2": np.where(good, cv2_w, np.nan)})[good])
    for w_ in warns:
        log("WARNING: " + w_)
    params = {"merge_ms": merge_ms, "fine_max_ms": fine_max_ms, "fine_bin_ms": fine_bin_ms, "wide_max_ms": wide_max_ms,
              "wide_bin_ms": wide_bin_ms, "burst_isi_ms": burst_isi_ms, "refractory_ms": refractory_ms,
              "min_spikes": min_spikes, "min_spikes_epoch": min_spikes_epoch, "theta_band": list(theta_band),
              "groups": list(groups), "spike_source": "single units" if hasattr(src, "unit_channels") else "multiunit",
              **{k: wk.get(k) for k in WK_KEYS if k in wk}}
    return ACGResult(recording=src.mouse, fs=fs, stats=pd.DataFrame(rows),
                     epoch_stats=pd.concat(ep_rows, ignore_index=True) if ep_rows else pd.DataFrame(), acg=acg,
                     groups=groups, windows=windows, params=params, sync=qc, warnings=warns)


def acg_table(res: ACGResult) -> pd.DataFrame:
    fr = []
    for (lab, g), d in res.acg.items():
        for kind, (lags, r) in d.items():
            fr.append(pd.DataFrame({"label": lab, "group": g, "range": kind, "lag_ms": lags, "rate_hz": r}))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


MODELS = {"Logistic regression": "logistic", "Linear SVM": "svm", "PCA + logistic regression": "pca_logistic"}
PCA_VAR = 0.80


def _make_model(name: str):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    if name == "pca_logistic":

        return make_pipeline(StandardScaler(), PCA(n_components=PCA_VAR, svd_solver="full"),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf = {"logistic": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
           "svm": lambda: LinearSVC(class_weight="balanced", dual="auto", max_iter=5000)}[name]()
    return make_pipeline(StandardScaler(), clf)


def _cv_predict(X, y, groups, model: str, k: int, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold
    pred = np.empty(len(y), dtype=object)
    score = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    classes = np.unique(y)
    for tr, te in cv.split(X, y, groups):
        m = _make_model(model).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        if len(classes) == 2:
            score[te] = m.decision_function(X[te])
    return pred, score


def _balanced_acc(y, pred):
    cl = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in cl]))


@dataclass
class PopulationResult:
    recording: str
    units: list
    regions: dict
    samples: pd.DataFrame
    epochs: pd.DataFrame
    epoch_rates: pd.DataFrame
    pv_epoch_corr: np.ndarray
    pv_label: pd.DataFrame
    pv_stats: dict
    decoder: dict
    time_decoding: pd.DataFrame
    weights: pd.DataFrame
    params: dict = field(default_factory=dict)
    pca: dict = field(default_factory=dict)
    windows: pd.DataFrame = field(default_factory=pd.DataFrame)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _pca_summary(Z: np.ndarray, labels_e: np.ndarray, units: list, ep: pd.DataFrame, rng, n_perm: int, var_keep: float = PCA_VAR) -> dict:
    from scipy import stats as sst
    Zc = Z - Z.mean(axis=0)
    U, sv, Vt = np.linalg.svd(Zc, full_matrices=False)
    ev = sv ** 2
    expl = ev / ev.sum() if ev.sum() > 0 else np.zeros_like(ev)
    nk = int(min(np.searchsorted(np.cumsum(expl), var_keep) + 1, len(expl)))
    scores = U * sv
    names = [f"PC{i + 1}" for i in range(len(sv))]
    labs = sorted(set(labels_e))

    def cdist(lab):
        cents = np.stack([scores[lab == l, :nk].mean(axis=0) for l in labs])
        return float(np.mean([np.linalg.norm(cents[i] - cents[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]))
    obs = cdist(labels_e)
    null = np.array([cdist(rng.permutation(labels_e)) for _ in range(n_perm)]) if n_perm else np.array([])
    rows = []
    for i in range(min(nk, len(sv), 10)):
        groups_ = [scores[labels_e == l, i] for l in labs]
        try:
            p = float(sst.mannwhitneyu(*groups_).pvalue) if len(labs) == 2 else float(sst.kruskal(*groups_).pvalue)
        except ValueError:
            p = np.nan
        rows.append({"component": names[i], "explained_variance": float(expl[i]), "p_labels_differ": p})
    return {"explained": expl, "n_keep": nk, "scores": pd.DataFrame(scores[:, :min(len(sv), 10)], columns=names[:min(len(sv), 10)])
            .assign(epoch_uid=ep["epoch_uid"].to_numpy(), label=labels_e, epoch=ep["epoch"].to_numpy()),
            "loadings": pd.DataFrame(Vt[:min(len(sv), 10)].T, index=units, columns=names[:min(len(sv), 10)]),
            "per_pc": pd.DataFrame(rows), "centroid_dist": obs, "null_mean": float(null.mean()) if len(null) else np.nan,
            "null_95": float(np.percentile(null, 95)) if len(null) else np.nan, "null": null,
            "p_perm": (1 + float((null >= obs).sum())) / (1 + len(null)) if len(null) else np.nan, "var_keep": var_keep}


def _population_samples(times, units, ok, fs, bin_s):
    lo_all, hi_all, uid, lab, ep_no, start = [], [], [], [], [], []
    k = 0
    for lb, d in ok.groupby("label", sort=True):
        for j, (s0, s1) in enumerate(zip(d["sample_start"], d["sample_end"]), 1):
            if bin_s:
                nbins = max(int((s1 - s0) / fs // bin_s), 1)
                edges = s0 + np.round(np.arange(nbins + 1) * bin_s * fs).astype(np.int64)
                edges[-1] = min(edges[-1], s1)
            else:
                edges = np.array([s0, s1], np.int64)
            lo_all += list(edges[:-1])
            hi_all += list(edges[1:])
            uid += [k] * (len(edges) - 1)
            lab += [lb] * (len(edges) - 1)
            ep_no += [j] * (len(edges) - 1)
            start += list(edges[:-1] / fs)
            k += 1
    lo, hi = np.array(lo_all, np.int64), np.array(hi_all, np.int64)
    dur = (hi - lo) / fs
    rates = np.stack([(np.searchsorted(times[u], hi) - np.searchsorted(times[u], lo)) / dur for u in units], axis=1)
    return pd.DataFrame({"epoch_uid": uid, "label": lab, "epoch": ep_no, "start_s": start, "duration_s": dur,
                         **{u: rates[:, i] for i, u in enumerate(units)}})


def run_population(mouse_dir, src, groups: dict, *, merge_ms: float = sa.DEFAULT_MERGE_MS, bin_s: float | None = None,
                   min_rate_hz: float = 0.05, model: str = "logistic", n_folds: int = 5, n_perm: int = 200,
                   time_resolved: bool = True, align: str = "start", pre_s: float = 5.0, post_s: float = 10.0,
                   tbin_s: float = 0.5, tsmooth_bins: int = 1, n_perm_time: int = 50, seed: int = 0, log=print,
                   **wk) -> PopulationResult:
    if wk.get("mode") != "epochs":
        raise ValueError("Population vectors / decoding compare behaviour labels: choose 'epochs' on page 3.")
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    windows, led_frame, qc, warns = _windows(mouse_dir, src, log, wk)
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    if ok["label"].nunique() < 2:
        raise ValueError("Select at least two labels (page 3) to compare / decode.")
    fs = float(src.fs)
    times = sa.group_event_times(src, groups, merge_ms)
    units = [g for g in groups if len(times[g]) / (src.n_samples / fs) >= min_rate_hz]
    dropped = [g for g in groups if g not in units]
    if dropped:
        warns.append(f"{len(dropped)} units / groups dropped (whole-recording rate < {min_rate_hz} Hz): {', '.join(dropped)}")
    if len(units) < 2:
        raise ValueError("At least 2 units / groups are needed.")
    S = _population_samples(times, units, ok, fs, bin_s)
    X = S[units].to_numpy(float)
    y = S["label"].to_numpy()
    uid = S["epoch_uid"].to_numpy()
    ep = S.groupby("epoch_uid").agg(label=("label", "first"), epoch=("epoch", "first"), start_s=("start_s", "min"),
                                    duration_s=("duration_s", "sum"), n_samples=("label", "size")).reset_index()
    E = np.stack([np.average(X[uid == u], axis=0, weights=S["duration_s"][uid == u]) for u in ep["epoch_uid"]])
    sd = X.std(axis=0)
    mu = X.mean(axis=0)
    Z_e = (E - mu) / np.where(sd > 0, sd, 1)

    C = np.corrcoef(Z_e)
    lab_e = ep["label"].to_numpy()
    labels = sorted(set(lab_e))
    iu = np.triu_indices(len(ep), 1)
    same_l = (lab_e[:, None] == lab_e[None, :])[iu]
    cvals = C[iu]
    stat = float(np.nanmean(cvals[same_l]) - np.nanmean(cvals[~same_l])) if same_l.any() and (~same_l).any() else np.nan
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        pl_ = rng.permutation(lab_e)
        sm = (pl_[:, None] == pl_[None, :])[iu]
        null[i] = np.nanmean(cvals[sm]) - np.nanmean(cvals[~sm]) if sm.any() and (~sm).any() else np.nan
    pv_stats = {"within_label_corr": float(np.nanmean(cvals[same_l])), "between_label_corr": float(np.nanmean(cvals[~same_l])),
                "within_minus_between": stat, "null_mean": float(np.nanmean(null)), "null_sd": float(np.nanstd(null, ddof=1)),
                "p_perm": (1 + float((null >= stat).sum())) / (1 + n_perm), "n_perm": n_perm}
    tm = np.stack([Z_e[lab_e == l].mean(axis=0) for l in labels])
    L = np.corrcoef(tm)
    for i, l in enumerate(labels):
        idx = np.flatnonzero(lab_e == l)
        r = []
        for _ in range(100):
            if len(idx) < 4:
                break
            p = rng.permutation(idx)
            h = len(p) // 2
            r.append(np.corrcoef(Z_e[p[:h]].mean(0), Z_e[p[h:2 * h]].mean(0))[0, 1])
        L[i, i] = float(np.mean(r)) if r else np.nan
    pv_label = pd.DataFrame(L, index=labels, columns=labels)
    pca = _pca_summary(Z_e, lab_e, units, ep, rng, n_perm)

    n_ep_class = {l: int((lab_e == l).sum()) for l in labels}
    k = min(n_folds, min(n_ep_class.values()))
    if k < 2:
        raise ValueError(f"Decoding needs at least 2 epochs per label (epochs: {n_ep_class}).")
    log(f"Decoder: {len(units)} units, {len(X)} samples, {len(ep)} epochs {n_ep_class}, {k}-fold, {model}")
    pred, score = _cv_predict(X, y, uid, model, k, seed)
    acc = float((pred == y).mean())
    bacc = _balanced_acc(y, pred)
    auc = np.nan
    if len(labels) == 2:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y == labels[1], score))
    conf = pd.DataFrame([[float((pred[y == a] == b).mean()) for b in labels] for a in labels], index=labels, columns=labels)
    nulls = np.empty(n_perm)
    for i in range(n_perm):
        shuf = dict(zip(ep["epoch_uid"], rng.permutation(lab_e)))
        yp = np.array([shuf[u] for u in uid])
        pr, _ = _cv_predict(X, yp, uid, model, k, seed + 1 + i)
        nulls[i] = _balanced_acc(yp, pr)
    decoder = {"model": model, "n_folds": k, "n_samples": len(X), "n_epochs": len(ep), "n_units": len(units),
               "accuracy": acc, "balanced_accuracy": bacc, "auc": auc, "chance_balanced": 1.0 / len(labels),
               "null_balanced_mean": float(nulls.mean()), "null_balanced_sd": float(nulls.std(ddof=1)) if n_perm > 1 else np.nan,
               "null_balanced_95": float(np.percentile(nulls, 95)),
               "p_perm": (1 + float((nulls >= bacc).sum())) / (1 + n_perm), "n_perm": n_perm, "null": nulls,
               "confusion": conf, "labels": labels,
               "predictions": pd.DataFrame({"epoch_uid": uid, "label": y, "predicted": pred, "score": score,
                                            "start_s": S["start_s"].to_numpy()})}
    m = _make_model(model).fit(X, y)
    coef = m[-1].coef_
    if model == "pca_logistic":
        coef = coef @ m[1].components_
    w = coef[0] if coef.shape[0] == 1 else np.abs(coef).mean(axis=0)
    weights = pd.DataFrame({"unit": units, "region": [groups[u].get("region", "") for u in units], "weight": w,
                            "abs_weight": np.abs(w), "mean_rate_hz": X.mean(axis=0)})
    for l in labels:
        weights[f"mean_rate_{l}_hz"] = [X[y == l, i].mean() for i in range(len(units))]
    weights.attrs["positive_means"] = labels[1] if len(labels) == 2 else "mean |weight| over classes"

    tdec = pd.DataFrame()
    if time_resolved:
        try:
            pe = sa.compute_peth(src, {u: groups[u] for u in units}, windows, align=align, pre_s=pre_s, post_s=post_s,
                                 bin_s=tbin_s, merge_ms=merge_ms, labels=labels)
            Xt = np.stack([pe.rates[u] for u in units], axis=2)
            if tsmooth_bins > 1:
                kern = np.ones(tsmooth_bins) / tsmooth_bins
                Xt = np.apply_along_axis(lambda v: np.convolve(v, kern, "same"), 1, Xt)
            good = np.isfinite(Xt).all(axis=(1, 2))
            yt = pe.epochs["label"].to_numpy()[good]
            Xt = Xt[good]
            kt = min(n_folds, *(int((yt == l).sum()) for l in labels))
            if kt < 2:
                raise ValueError("fewer than 2 complete epochs per label")
            g_t = np.arange(len(yt))
            nt = Xt.shape[1]
            accs = np.empty(nt)
            for j in range(nt):
                pr, _ = _cv_predict(Xt[:, j, :], yt, g_t, model, kt, seed)
                accs[j] = _balanced_acc(yt, pr)
            nl = np.empty((n_perm_time, nt))
            for i in range(n_perm_time):
                yp = rng.permutation(yt)
                for j in range(nt):
                    pr, _ = _cv_predict(Xt[:, j, :], yp, g_t, model, kt, seed + i)
                    nl[i, j] = _balanced_acc(yp, pr)
            tdec = pd.DataFrame({"time_s": pe.t, "balanced_accuracy": accs, "null_mean": nl.mean(0),
                                 "null_95": np.percentile(nl, 95, axis=0),
                                 "p_perm": (1 + (nl >= accs[None, :]).sum(axis=0)) / (1 + n_perm_time),
                                 "n_epochs": len(yt)})
            if (~good).any():
                warns.append(f"Decoding over time: {int((~good).sum())} epochs skipped (not fully inside the recording).")
        except Exception as e:
            warns.append(f"Decoding over time not done: {e}")
    for w_ in warns:
        log("WARNING: " + w_)
    params = {"merge_ms": merge_ms, "bin_s": bin_s, "min_rate_hz": min_rate_hz, "model": model, "n_folds": k, "n_perm": n_perm,
              "time_resolved": time_resolved, "align": align, "pre_s": pre_s, "post_s": post_s, "tbin_s": tbin_s,
              "tsmooth_bins": tsmooth_bins, "n_perm_time": n_perm_time, "seed": seed, "units": units, "dropped_units": dropped,
              "spike_source": "single units" if hasattr(src, "unit_channels") else "multiunit",
              **{k_: wk.get(k_) for k_ in WK_KEYS if k_ in wk}}
    return PopulationResult(
        recording=src.mouse, units=units, regions={u: groups[u].get("region", "") for u in units}, samples=S, epochs=ep,
        epoch_rates=pd.DataFrame(E, columns=units).assign(epoch_uid=ep["epoch_uid"].to_numpy(), label=lab_e,
                                                           epoch=ep["epoch"].to_numpy()),
        pv_epoch_corr=C, pv_label=pv_label, pv_stats=pv_stats, decoder=decoder, time_decoding=tdec, weights=weights, pca=pca,
        params=params, windows=windows, sync=qc, warnings=warns)


def _lab_colors(labels):
    labels = sorted(set(labels))
    return {l: matplotlib.colormaps["tab10"].colors[i % 10] for i, l in enumerate(labels)}


def _empty(fig, text):
    fig.clear()
    ax = fig.add_subplot(1, 1, 1)
    ax.text(0.5, 0.5, text, ha="center", va="center", color="0.5")
    ax.axis("off")


def _two(fig, nrows, ncols, w, h):
    fig.clear()
    fig.set_size_inches(w, h)
    return np.atleast_2d(fig.subplots(nrows, ncols, squeeze=False))


def _line_band(ax, x, M, color, label, pts_alpha=0.12, show_epochs=True):
    if show_epochs:
        for r in M:
            ax.plot(x, r, color=color, alpha=pts_alpha, lw=0.6)
    m = np.nanmean(M, axis=0)
    s = np.nanstd(M, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), axis=0)) if len(M) > 1 else np.zeros_like(m)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.3, lw=0)
    ax.plot(x, m, color=color, lw=1.8, label=label)


def plot_cfc_mi(fig, res, source):
    d = res.stats[res.stats["lfp_source"] == source]
    if d.empty:
        return _empty(fig, "no coupling to show")
    labels, pbs, abs_ = sorted(d["label"].unique()), list(res.phase_bands), list(res.amp_bands)
    cm = _lab_colors(labels)
    axes = _two(fig, len(pbs), 1, narrow_width(len(abs_), len(labels), lo=4.5), 2.6 * len(pbs) + 1.0)[:, 0]
    for ax, pb in zip(axes, pbs):
        mean, err, pts, sig = {}, {}, {}, {}
        for lab in labels:
            for an in abs_:
                r = d[(d["label"] == lab) & (d["phase_band"] == pb) & (d["amp_band"] == an)]
                if r.empty:
                    continue
                e = res.epoch_stats
                v = e[(e["label"] == lab) & (e["lfp_source"] == source) & (e["phase_band"] == pb) & (e["amp_band"] == an)]["mi"]
                v = v.to_numpy(float)
                v = v[np.isfinite(v)]
                sig[(an, lab)] = bool(r["mi_p_surr"].iloc[0] < 0.05)
                if len(v) >= 2:
                    mean[(an, lab)], err[(an, lab)], pts[(an, lab)] = v.mean(), _sem(v), v
                else:
                    mean[(an, lab)] = float(r["mi"].iloc[0])
        dot_panel(ax, abs_, labels, cm, mean, err, pts, sig=sig, size=6)
        ax.set_xticklabels([f"{a}\n{res.amp_bands[a][0]:g}-{res.amp_bands[a][1]:g} Hz" for a in abs_], fontsize=8)
        ax.set_ylabel(f"MI, phase of {pb}\n({res.phase_bands[pb][0]:g}-{res.phase_bands[pb][1]:g} Hz)", fontsize=8)
        ax.set_ylim(bottom=0)
    axes[0].set_title(f"Phase-amplitude coupling in {source}  (* p < 0.05 vs shifted amplitude)", fontsize=9)
    axes[-1].legend(ncol=min(len(labels), 4), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.38), frameon=False)
    fig.tight_layout()


def plot_cfc_profile(fig, res, source, phase_band, amp_band):
    labels = sorted({k[0] for k in res.profile if k[1:] == (source, phase_band, amp_band)})
    if not labels:
        return _empty(fig, "no profile")
    cm = _lab_colors(labels)
    ax = _two(fig, 1, 1, 6.2, 4.2)[0, 0]
    x = np.concatenate([res.bin_centers_deg, res.bin_centers_deg + 360])
    x = x - 180 + 180
    for lab in labels:
        p = res.profile[(lab, source, phase_band, amp_band)]
        pe = p["per_epoch"]
        for r in pe:
            if np.isfinite(r).all():
                ax.plot(x, np.tile(r, 2), color=cm[lab], alpha=0.12, lw=0.6)
        ax.plot(x, np.tile(p["pooled"], 2), color=cm[lab], lw=2.2, label=lab)
    ax.axhline(1 / len(res.bin_centers_deg), color="0.5", ls="--", lw=0.8)
    ax.set_xlim(0, 720)
    ax.set_xticks(range(0, 721, 180))
    ax.set_xlabel(f"phase of {phase_band} (deg, 0 = peak)", fontsize=9)
    ax.set_ylabel(f"{amp_band} amplitude\n(share of the sum over bins)", fontsize=9)
    ax.set_title(f"{source}: {amp_band} amplitude along the {phase_band} cycle", fontsize=9)
    ax.legend(fontsize=8, frameon=False, ncol=min(len(labels), 4), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout()


def plot_comodulogram(fig, res, source):
    labs = sorted(k[0] for k in res.como if k[1] == source)
    if not labs:
        return _empty(fig, "comodulogram not computed (tick it before running)")
    vmax = max(np.nanmax(res.como[(l, source)]["mi"]) for l in labs if np.isfinite(res.como[(l, source)]["mi"]).any())
    axes = _two(fig, 1, len(labs), 3.6 * len(labs) + 1.2, 3.8)[0]
    for ax, lab in zip(axes, labs):
        c = res.como[(lab, source)]
        pc, ac = c["phase_hz"], c["amp_hz"]
        im = ax.imshow(c["mi"].T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                       extent=[pc[0] - (pc[1] - pc[0]) / 2 if len(pc) > 1 else pc[0] - .5, pc[-1] + (pc[1] - pc[0]) / 2 if len(pc) > 1 else pc[0] + .5,
                               ac[0] - (ac[1] - ac[0]) / 2 if len(ac) > 1 else ac[0] - .5, ac[-1] + (ac[1] - ac[0]) / 2 if len(ac) > 1 else ac[0] + .5])
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("phase frequency (Hz)", fontsize=8)
    axes[0].set_ylabel("amplitude frequency (Hz)", fontsize=8)
    fig.colorbar(im, ax=list(axes), label=f"MI (0 to {vmax:.3g})", shrink=0.9, pad=0.03)
    fig.suptitle(f"Comodulogram, {source}", fontsize=9)


def plot_cfc_phasefreq(fig, res, source):
    keys = [k for k in res.phasefreq if k[1] == source]
    if not keys:
        return _empty(fig, "phase-frequency map not computed")
    pbs = [p for p in res.phase_bands if any(k[2] == p for k in keys)]
    labs = sorted({k[0] for k in keys})
    lim = max(float(np.nanpercentile(np.abs(res.phasefreq[k]["map"]), 99)) for k in keys) or 1.0
    axes = _two(fig, len(pbs), len(labs), 3.6 * len(labs) + 1.4, 3.3 * len(pbs) + 0.8)
    im = None
    for i, pb in enumerate(pbs):
        for j, lab in enumerate(labs):
            ax = axes[i][j]
            d = res.phasefreq.get((lab, source, pb))
            if d is None:
                ax.axis("off")
                continue
            ph = np.r_[d["phase_deg"], d["phase_deg"] + 360]
            M = np.hstack([d["map"], d["map"]])
            im = ax.pcolormesh(ph, d["amp_hz"], M, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
            ax.set_xticks([0, 180, 360, 540, 720])
            ax.set_xticklabels(["0", "180", "360", "540", "720"], fontsize=7)
            ax.set_title(f"{lab} · {pb}", fontsize=8)
            if i == len(pbs) - 1:
                ax.set_xlabel(f"{pb} phase (deg, 0 = peak)", fontsize=8)
            if j == 0:
                ax.set_ylabel("fast frequency (Hz)", fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=np.array(axes).ravel().tolist(), label="amplitude vs mean of that frequency (%)", shrink=0.85, pad=0.03)
    fig.suptitle(f"Amplitude by slow phase and fast frequency, {source}", fontsize=9)


def plot_cfc_triggered(fig, res, source, phase_band=None):
    pb = phase_band or next(iter(res.phase_bands))
    keys = [k for k in res.trig if k[1] == source and k[2] == pb]
    if not keys:
        return _empty(fig, "theta-triggered averages not computed")
    labs = sorted(k[0] for k in keys)
    named = [a for a in res.amp_bands]
    colors = matplotlib.colormaps["tab10"].colors
    fig.clear()
    ncol = max(1 + len(named), len(labs))
    fig.set_size_inches(3.2 * ncol + 0.8, 7.2)
    gs = fig.add_gridspec(2, ncol, hspace=0.45, wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0])
    for i, lab in enumerate(labs):
        d = res.trig[(lab, source, pb)]
        ok = np.isfinite(d["theta"]).all(axis=1)
        if ok.any():
            ax0.plot(d["lags_s"] * 1000, d["theta"][ok].mean(axis=0), color=colors[i % 10], label=lab)
    ax0.set_title(f"{pb} wave (cos of phase)", fontsize=8)
    ax0.set_xlabel("time from slow peak (ms)", fontsize=7)
    ax0.legend(fontsize=6, frameon=False)
    for j, an in enumerate(named):
        ax = fig.add_subplot(gs[0, 1 + j])
        for i, lab in enumerate(labs):
            d = res.trig[(lab, source, pb)]
            M = d["named"].get(an)
            if M is None:
                continue
            ok = np.isfinite(M).all(axis=1)
            if not ok.any():
                continue
            m = M[ok].mean(axis=0)
            se = M[ok].std(axis=0, ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.zeros_like(m)
            ax.plot(d["lags_s"] * 1000, m, color=colors[i % 10], label=f"{lab} (n={ok.sum()})")
            ax.fill_between(d["lags_s"] * 1000, m - se, m + se, color=colors[i % 10], alpha=0.25, lw=0)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_title(f"{an} amplitude", fontsize=8)
        ax.set_xlabel("time from slow peak (ms)", fontsize=7)
        if j == 0:
            ax.set_ylabel("% vs mean amplitude", fontsize=7)
        ax.legend(fontsize=6, frameon=False)
    lim = 1.0
    mats = {}
    for lab in labs:
        d = res.trig[(lab, source, pb)]
        ok = np.isfinite(d["grid"]).all(axis=(1, 2)) if d["grid"].size else np.zeros(0, bool)
        if ok.any():
            mats[lab] = np.nanmean(d["grid"][ok], axis=0)
    if mats:
        lim = max(float(np.nanpercentile(np.abs(m), 99)) for m in mats.values()) or 1.0
    im = None
    for i, lab in enumerate(labs):
        ax = fig.add_subplot(gs[1, i])
        d = res.trig[(lab, source, pb)]
        if lab in mats:
            im = ax.pcolormesh(d["lags_s"] * 1000, d["grid_hz"], mats[lab], cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("time from slow peak (ms)", fontsize=7)
        if i == 0:
            ax.set_ylabel("fast frequency (Hz)", fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=fig.axes[-len(labs):], label="% vs mean amplitude", shrink=0.8, pad=0.02)
    fig.suptitle(f"Amplitude around the peaks of the {pb} wave, {source}", fontsize=9)


def _spec_stack(res, lab, source, mode):
    S = res.spec[(lab, source)]
    return normalize_spec(S, res.t, res.baseline, mode)


def plot_spectrogram(fig, res, source, mode="db", labels=None, log_power=False):
    labs = [l for l in sorted({k[0] for k in res.spec if k[1] == source}) if labels is None or l in labels]
    if not labs:
        return _empty(fig, "no spectrogram")
    mean = {l: _spec_stack(res, l, source, mode).mean(axis=0) for l in labs}
    allv = np.concatenate([m.ravel() for m in mean.values()])
    allv = allv[np.isfinite(allv)]
    if mode == "abs":
        norm = matplotlib.colors.LogNorm(vmin=np.percentile(allv[allv > 0], 1), vmax=allv.max())
        cmap, clab = "viridis", "power (uV^2/Hz, log scale)"
    else:
        v = float(np.percentile(np.abs(allv), 99))
        norm = matplotlib.colors.Normalize(-v, v)
        cmap = "RdBu_r"
        clab = ("dB vs baseline" if mode == "db" else "% change vs baseline") + f"  (scale +/-{v:.2g}, 99th percentile)"
    axes = _two(fig, 1, len(labs), 3.8 * len(labs) + 1.3, 3.6)[0]
    f, t = res.freqs, res.t
    for ax, lab in zip(axes, labs):
        im = ax.pcolormesh(t, f, mean[lab], cmap=cmap, norm=norm, shading="auto")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.axvspan(*res.baseline, color="0.5", alpha=0.08, lw=0)
        n = res.spec[(lab, source)].shape[0]
        ax.set_title(f"{lab} (n = {n} epochs)", fontsize=9)
        ax.set_xlabel(f"time from {res.params['align']} (s)", fontsize=8)
        if log_power and f[0] > 0 and f[-1] / f[0] > 20:
            ax.set_yscale("log")
            ax.set_yticks([t_ for t_ in (1, 2, 5, 10, 20, 50, 100) if f[0] <= t_ <= f[-1]])
            ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_ylabel("frequency (Hz)", fontsize=8)
    fig.colorbar(im, ax=list(axes), label=clab, shrink=0.9, pad=0.03)
    fig.suptitle(f"Spectrogram of {source}", fontsize=9)


def plot_band_timecourse(fig, res, source, bands=None, mode="db"):
    bands = bands or list(res.bands)
    labs = sorted({k[0] for k in res.spec if k[1] == source})
    cm = _lab_colors(labs)
    axes = _two(fig, len(bands), 1, 6.4, 2.2 * len(bands) + 1.0)[:, 0]
    for ax, b in zip(axes, bands):
        for lab in labs:
            M = band_traces(res, lab, source, b)
            M = normalize_spec(M[:, None, :], res.t, res.baseline, mode)[:, 0, :]
            _line_band(ax, res.t, M, cm[lab], lab)
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.axvspan(*res.baseline, color="0.5", alpha=0.08, lw=0)
        if mode != "abs":
            ax.axhline(0 if mode in ("db", "pct") else 1, color="0.5", lw=0.6)
        ax.set_ylabel(f"{b}\n{ {'db': 'dB', 'pct': '%', 'abs': 'uV^2/Hz'}[mode] }", fontsize=8)
        if mode == "abs":
            ax.set_ylim(bottom=0)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[-1].set_xlabel(f"time from {res.params['align']} (s)", fontsize=9)
    axes[0].set_title(f"Band power over time, {source}", fontsize=9)
    axes[-1].legend(fontsize=8, frameon=False, ncol=min(len(labs), 4), loc="upper center", bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()


def plot_band_change(fig, res, source):
    d = res.summary[res.summary["lfp_source"] == source]
    if d.empty:
        return _empty(fig, "no summary")
    bands, labs = list(res.bands), sorted(d["label"].unique())
    cm = _lab_colors(labs)
    tb = (res.t >= res.baseline[0]) & (res.t < res.baseline[1])
    tr = (res.t >= res.response[0]) & (res.t < res.response[1])
    mean, err, pts, sig = {}, {}, {}, {}
    for lab in labs:
        for b in bands:
            x = band_traces(res, lab, source, b)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = 10 * np.log10(x[:, tr].mean(1) / x[:, tb].mean(1))
            v = v[np.isfinite(v)]
            if len(v):
                mean[(b, lab)], err[(b, lab)], pts[(b, lab)] = v.mean(), _sem(v), v
                sig[(b, lab)] = bool(d[(d["label"] == lab) & (d["band"] == b)]["p_ttest"].iloc[0] < 0.05)
    ax = _two(fig, 1, 1, narrow_width(len(bands), len(labs), lo=4.8), 4.2)[0, 0]
    dot_panel(ax, bands, labs, cm, mean, err, pts, sig=sig, size=6)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticklabels(bands, fontsize=8)
    ax.set_ylabel(f"power change, response {res.response[0]:g}..{res.response[1]:g} s\nvs baseline {res.baseline[0]:g}..{res.baseline[1]:g} s (dB)", fontsize=8)
    ax.set_title(f"{source}  (* paired t-test p < 0.05)", fontsize=9)
    ax.legend(ncol=min(len(labs), 4), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    fig.tight_layout()


def plot_acg(fig, res, groups=None, rng="fine", labels=None, max_groups=12):
    keys = [k for k in res.acg if (groups is None or k[1] in groups) and (labels is None or k[0] in labels)]
    gs = [g for g in (groups or res.groups) if any(k[1] == g for k in keys)][:max_groups]
    labs = sorted({k[0] for k in keys})
    if not gs:
        return _empty(fig, "no autocorrelogram (too few spikes)")
    cm = _lab_colors(labs)
    ncol = 2 if len(gs) > 3 else 1
    nrow = int(np.ceil(len(gs) / ncol))
    axes = _two(fig, nrow, ncol, 4.2 * ncol + 0.6, 2.0 * nrow + 1.1)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, g in zip(axes.ravel(), gs):
        ax.axis("on")
        for lab in labs:
            if (lab, g) in res.acg:
                lag, r = res.acg[(lab, g)][rng]
                ax.bar(lag, r, width=np.diff(lag).min(), color=cm[lab], alpha=0.55 if len(labs) > 1 else 0.9, lw=0, label=lab) \
                    if len(labs) == 1 else ax.step(lag, r, where="mid", color=cm[lab], lw=1.3, label=lab)
        ax.axvline(0, color="0.6", lw=0.6)
        ax.set_ylim(bottom=0)
        ax.set_title(g, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("lag (ms)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("rate (Hz)", fontsize=8)
    h = [matplotlib.lines.Line2D([], [], color=cm[l], lw=2) for l in labs]
    fig.legend(h, labs, ncol=min(len(labs), 5), fontsize=8, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))


BURST_METRICS = {"burst_frac": "share of spikes in bursts (ISI < limit)", "royer_bi": "burst index of Royer (ACG 3-5 ms / 200-300 ms)",
                 "isi_cv2": "CV2 of ISIs (1 = Poisson-like, < 1 regular)", "theta_index": "theta index of the ACG",
                 "theta_psd_ratio": "ACG theta peak / mean power", "refr_viol": "share of ISIs below refractory limit",
                 "rate_hz": "firing rate (Hz)", "burst_rate_hz": "bursts per second"}


def plot_burst_metrics(fig, res, metrics=("burst_frac", "royer_bi", "isi_cv2", "theta_index"), kinds=None):
    s = res.stats if not kinds else res.stats[res.stats["kind"].isin(kinds)]
    if s.empty:
        return _empty(fig, "no data")
    gs = [g for g in res.groups if g in set(s["group"])]
    labs = sorted(s["label"].unique())
    cm = _lab_colors(labs)
    axes = _two(fig, len(metrics), 1, narrow_width(len(gs), len(labs)), 1.9 * len(metrics) + 1.3)[:, 0]
    e = res.epoch_stats
    for ax, m in zip(axes, metrics):
        mean, err, pts = {}, {}, {}
        for lab in labs:
            for g in gs:
                r = s[(s["label"] == lab) & (s["group"] == g)]
                if r.empty or not np.isfinite(r[m].iloc[0]):
                    continue
                v = np.array([])
                if len(e) and m in e:
                    v = e[(e["label"] == lab) & (e["group"] == g)][m].to_numpy(float)
                    v = v[np.isfinite(v)]
                if len(v) >= 2:
                    mean[(g, lab)], err[(g, lab)], pts[(g, lab)] = v.mean(), _sem(v), v
                else:
                    mean[(g, lab)] = float(r[m].iloc[0])
        dot_panel(ax, gs, labs, cm, mean, err, pts, size=6)
        ax.set_ylim(bottom=0 if m != "theta_index" else None)
        if m == "isi_cv2":
            ax.axhline(1, color="0.5", ls="--", lw=0.8)
        if m == "theta_index":
            ax.axhline(0, color="0.5", lw=0.8)
        ax.set_ylabel(BURST_METRICS.get(m, m).replace(" (", "\n("), fontsize=7)
    many = len(gs) > 6
    for ax in axes:
        ax.set_xticklabels(gs, rotation=60 if many else 0, ha="right" if many else "center", fontsize=7)
    axes[-1].legend(ncol=min(len(labs), 4), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.45 if many else -0.3), frameon=False)
    fig.tight_layout()


def plot_pv_matrix(fig, res):
    ep = res.epochs
    order = np.argsort(ep["label"].to_numpy(), kind="stable")
    C = res.pv_epoch_corr[np.ix_(order, order)]
    labs = ep["label"].to_numpy()[order]
    axes = _two(fig, 1, 2, 9.0, 4.2)[0]
    im = axes[0].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    cuts = np.flatnonzero(labs[1:] != labs[:-1]) + 0.5
    for c in cuts:
        axes[0].axhline(c, color="w", lw=1.5)
        axes[0].axvline(c, color="w", lw=1.5)
    mids = [(a + b) / 2 for a, b in zip(np.r_[-0.5, cuts], np.r_[cuts, len(labs) - 0.5])]
    names = [labs[int(round(m))] for m in mids]
    axes[0].set_xticks(mids), axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_yticks(mids), axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_title("epoch x epoch population-vector correlation", fontsize=8)
    labs_u = sorted(set(ep["label"]))
    lab_e = ep["label"].to_numpy()
    iu = np.triu_indices(len(ep), 1)
    cv = res.pv_epoch_corr[iu]
    cats, pts, mean, err = [], {}, {}, {}
    for i, a_ in enumerate(labs_u):
        for b_ in labs_u[i:]:
            m = ((lab_e[iu[0]] == a_) & (lab_e[iu[1]] == b_)) | ((lab_e[iu[0]] == b_) & (lab_e[iu[1]] == a_))
            v = cv[m]
            if len(v):
                k = f"{a_}-{b_}"
                cats.append(k)
                pts[(k, "pairs")], mean[(k, "pairs")], err[(k, "pairs")] = v, v.mean(), _sem(v)
    dot_panel(axes[1], cats, ["pairs"], {"pairs": "C0"}, mean, err, pts, size=6, legend_label=False)
    axes[1].set_xticklabels(cats, fontsize=8)
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set_ylabel("correlation of two epochs", fontsize=8)
    axes[1].set_title("pairs of epochs: same label vs different labels\n(pairs are not independent: use the permutation p)", fontsize=8)
    fig.colorbar(im, ax=axes[0], label="correlation", shrink=0.85, location="left", pad=0.18)
    p = res.pv_stats
    fig.suptitle(f"Population vectors: within - between = {p['within_minus_between']:.2f}, permutation p = {p['p_perm']:.3f}", fontsize=9)


def plot_decoder(fig, res):
    d = res.decoder
    labs = d["labels"]
    axes = _two(fig, 1, 3, 12.0, 3.9)[0]
    conf = d["confusion"]
    axes[0].imshow(conf.to_numpy(float), vmin=0, vmax=1, cmap="Blues")
    for i in range(len(labs)):
        for j in range(len(labs)):
            axes[0].text(j, i, f"{conf.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                         color="w" if conf.iloc[i, j] > 0.6 else "k")
    axes[0].set_xticks(range(len(labs))), axes[0].set_xticklabels(labs, fontsize=8)
    axes[0].set_yticks(range(len(labs))), axes[0].set_yticklabels(labs, fontsize=8)
    axes[0].set_xlabel("predicted", fontsize=8), axes[0].set_ylabel("true", fontsize=8)
    axes[0].set_title("confusion matrix", fontsize=9)
    axes[1].hist(d["null"], bins=20, color="0.7")
    axes[1].axvline(d["balanced_accuracy"], color="r", lw=2, label=f"observed {d['balanced_accuracy']:.2f}")
    axes[1].axvline(d["chance_balanced"], color="k", ls="--", lw=0.8, label="chance")
    axes[1].set_xlabel("balanced accuracy", fontsize=8), axes[1].set_ylabel("shuffles", fontsize=8)
    axes[1].set_title(f"vs shuffled labels, p = {d['p_perm']:.3f}", fontsize=9)
    axes[1].legend(fontsize=8, frameon=False)
    w = res.weights.sort_values("weight")
    y = np.arange(len(w))
    axes[2].scatter(w["weight"], y, s=22, color="C0", zorder=3)
    axes[2].hlines(y, 0, w["weight"], color="0.8", lw=1)
    axes[2].axvline(0, color="0.4", lw=0.8)
    axes[2].set_yticks(y), axes[2].set_yticklabels(w["unit"], fontsize=7)
    axes[2].set_xlabel("weight (standardised rates)", fontsize=8)
    axes[2].set_title("unit weights" + (f" (+ = {res.weights.attrs.get('positive_means')})" if len(labs) == 2 else " (mean |w|)"), fontsize=9)
    for a in axes[1:]:
        for sp_ in ("top", "right"):
            a.spines[sp_].set_visible(False)
    auc = f", AUC {d['auc']:.2f}" if np.isfinite(d["auc"]) else ""
    fig.suptitle(f"Decoder {d['model']}: {d['n_units']} units, {d['n_epochs']} epochs, {d['n_folds']}-fold{auc}", fontsize=9)
    fig.tight_layout()


def plot_pca(fig, res):
    P = getattr(res, "pca", None) or {}
    if not P or P["scores"].shape[1] < 4:
        return _empty(fig, "PCA needs at least 2 units and 2 epochs")
    sc, labs = P["scores"], sorted(set(P["scores"]["label"]))
    cm = _lab_colors(labs)
    fig.clear()
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.3)
    nPC = sum(c.startswith("PC") for c in sc.columns)
    a = fig.add_subplot(gs[0, 0])
    for l in labs:
        d = sc[sc["label"] == l]
        a.scatter(d["PC1"], d["PC2"] if nPC > 1 else 0 * d["PC1"], s=22, color=cm[l], alpha=0.65, lw=0, label=f"{l} (n={len(d)})")
        if len(d) > 1 and nPC > 1:
            a.errorbar(d["PC1"].mean(), d["PC2"].mean(), xerr=_sem(d["PC1"]), yerr=_sem(d["PC2"]), fmt="o", color=cm[l], mec="k", ms=9, capsize=3, zorder=4)
    ev = P["explained"]
    a.set_xlabel(f"PC1 ({100 * ev[0]:.0f}%)", fontsize=8)
    a.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)" if nPC > 1 else "", fontsize=8)
    a.legend(fontsize=7, frameon=False)
    a.set_title("epochs in PC space", fontsize=9)
    b = fig.add_subplot(gs[0, 1])
    m = min(len(ev), 10)
    b.bar(np.arange(1, m + 1), 100 * ev[:m], color="0.6")
    b.plot(np.arange(1, m + 1), 100 * np.cumsum(ev)[:m], "k.-", lw=0.8)
    b.axhline(100 * P["var_keep"], color="r", ls="--", lw=0.8)
    b.set_xlabel("component", fontsize=8), b.set_ylabel("variance explained (%)", fontsize=8)
    b.set_title(f"{P['n_keep']} components for {100 * P['var_keep']:.0f}% (red)", fontsize=9)
    c = fig.add_subplot(gs[1, 0])
    k = min(nPC, 3)
    cats = [f"PC{i + 1}" for i in range(k)]
    mean, err, pts = {}, {}, {}
    for l in labs:
        for cat in cats:
            v = sc[sc["label"] == l][cat].to_numpy(float)
            mean[(cat, l)], err[(cat, l)], pts[(cat, l)] = v.mean(), _sem(v), v
    dot_panel(c, cats, labs, cm, mean, err, pts, size=6)
    c.set_xticklabels(cats, fontsize=8)
    c.axhline(0, color="0.5", lw=0.8)
    c.set_ylabel("score", fontsize=8)
    pp = P["per_pc"]
    c.set_title("scores per label (dots = epochs)\n" + ", ".join(f"{r.component} p={r.p_labels_differ:.2g}" for r in pp.head(3).itertuples()), fontsize=8)
    d_ = fig.add_subplot(gs[1, 1])
    L = P["loadings"]
    top = L[["PC1"] + (["PC2"] if nPC > 1 else [])].abs().max(axis=1).sort_values(ascending=False).head(12).index
    yy = np.arange(len(top))
    d_.barh(yy - 0.2, L.loc[top, "PC1"], height=0.38, color="C0", label="PC1")
    if nPC > 1:
        d_.barh(yy + 0.2, L.loc[top, "PC2"], height=0.38, color="C1", label="PC2")
    d_.set_yticks(yy), d_.set_yticklabels(top, fontsize=7)
    d_.invert_yaxis()
    d_.axvline(0, color="0.4", lw=0.8)
    d_.set_title("units with the largest loadings", fontsize=9)
    d_.legend(fontsize=7, frameon=False)
    for ax_ in (a, b, c, d_):
        for sp_ in ("top", "right"):
            ax_.spines[sp_].set_visible(False)
    fig.suptitle(f"PCA of population vectors: label centroid distance {P['centroid_dist']:.2f} (shuffled 95th pct {P['null_95']:.2f}), "
                 f"permutation p = {P['p_perm']:.3f}", fontsize=9)


def plot_time_decoding(fig, res):
    t = res.time_decoding
    if t.empty:
        return _empty(fig, "decoding over time was not run (or failed: see the log)")
    ax = _two(fig, 1, 1, 6.6, 3.8)[0, 0]
    ax.plot(t["time_s"], t["balanced_accuracy"], color="C3", lw=1.8, label="decoder")
    ax.fill_between(t["time_s"], 0, t["null_95"], color="0.85", label="shuffled (95th percentile)")
    ax.plot(t["time_s"], t["null_mean"], color="0.5", lw=0.8)
    sig = t["p_perm"] < 0.05
    ax.scatter(t["time_s"][sig], np.full(sig.sum(), 1.02), marker="|", color="C3", s=40, label="p < 0.05 (uncorrected)")
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel(f"time from {res.params['align']} (s)", fontsize=9)
    ax.set_ylabel("balanced accuracy", fontsize=9)
    ax.set_title(f"Decoding the label over time ({int(t['n_epochs'].iloc[0])} epochs)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout()

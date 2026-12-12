from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import signal
from scipy import integrate
from scipy.stats import norm

from . import core, spikes as sa
from .core import build_lfp_sources, dot_panel, load_lfp_traces, narrow_width, parse_tokens
from .lfp import check_bands


DEFAULT_PL_BANDS = {
    "theta": (5.0, 10.0),
    "low_gamma": (30.0, 60.0),
    "high_gamma": (60.0, 100.0),
    "gamma": (30.0, 100.0),
}
DEFAULT_FILTER_ORDER = 4
DEFAULT_NOTCH_HZ = 50.0
DEFAULT_MIN_SPIKES = 50
DEFAULT_N_SURR = 100
DEFAULT_MIN_SHIFT_S = 10.0
DEFAULT_N_BINS = 36
DEFAULT_MIN_PPC = 0.005
DEFAULT_MIN_SPIKES_EPOCH = 10
DEFAULT_AMP_PERCENTILE = 0.0
DEFAULT_REP_BLOCK_S = 30.0
DEFAULT_MIN_REPLICATES = 8
DEFAULT_N_BOOT = 1000
TAIL_MODELS = ("gaussian_sum", "normal_ppc")


def notch_filter(x: np.ndarray, fs: float, hz: float | None, q: float = 30.0) -> np.ndarray:
    if not hz or hz >= 0.95 * fs / 2:
        return x
    b, a = signal.iirnotch(hz, q, fs)
    return signal.sosfiltfilt(signal.tf2sos(b, a), x)


def bandpass_phase(x: np.ndarray, fs: float, lo: float, hi: float, order: int = DEFAULT_FILTER_ORDER):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    n = len(y)
    z = signal.hilbert(y, N=sfft.next_fast_len(n))[:n]
    amp = np.abs(z)
    u = z / np.maximum(amp, 1e-30)
    return u.astype(np.complex64), amp.astype(np.float32)


def _gather(times: np.ndarray, lo: np.ndarray, hi: np.ndarray, with_ids: bool = False):
    i0 = np.searchsorted(times, lo, side="left")
    i1 = np.searchsorted(times, hi, side="left")
    n = np.maximum(i1 - i0, 0)
    total = int(n.sum())
    if total == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.int64)) if with_ids else np.zeros(0, np.int64)
    offs = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    t = times[np.repeat(i0, n) + offs]
    return (t, np.repeat(np.arange(len(lo)), n)) if with_ids else t


def _shifted_windows(lo: np.ndarray, hi: np.ndarray, shift: int, T: int):
    length = hi - lo
    a = (lo - shift) % T
    b = a + length
    wrap = b > T
    los = np.concatenate([a, np.zeros(int(wrap.sum()), np.int64)])
    his = np.concatenate([np.minimum(b, T), b[wrap] - T])
    return los, his


def spike_phasors_ex(u: np.ndarray, amp: np.ndarray, t_samples: np.ndarray, ratio: float, amp_thr: float = 0.0):
    if len(t_samples) == 0:
        return np.zeros(0, np.complex64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    pos = t_samples * ratio
    i0 = np.floor(pos).astype(np.int64)
    ok = (i0 >= 0) & (i0 < len(u) - 1)
    idx = np.flatnonzero(ok)
    i0, f = i0[ok], (pos[ok] - i0[ok]).astype(np.float32)
    if amp_thr > 0:
        keep = amp[i0] >= amp_thr
        idx, i0, f = idx[keep], i0[keep], f[keep]
    w = u[i0] * (1 - f) + u[i0 + 1] * f
    m = np.abs(w)
    good = m > 1e-6
    return w[good] / m[good], idx[good], amp[i0[good]]


def spike_phasors(u, amp, t_samples, ratio, amp_thr: float = 0.0):
    return spike_phasors_ex(u, amp, t_samples, ratio, amp_thr)[0]


def circ_stats(w: np.ndarray) -> dict:
    n = len(w)
    nan = dict(n=n, mvl=np.nan, ppc=np.nan, mean_phase_deg=np.nan, rayleigh_z=np.nan, rayleigh_p=np.nan)
    if n < 2:
        return nan
    S = complex(w.sum(dtype=np.complex128))
    R = abs(S) / n
    Rn = n * R
    p = float(np.exp(np.sqrt(max(1 + 4 * n + 4 * (n * n - Rn * Rn), 0.0)) - (1 + 2 * n)))
    return dict(n=n, mvl=R, ppc=(abs(S) ** 2 - n) / (n * (n - 1)),
                mean_phase_deg=float(np.degrees(np.angle(S))), rayleigh_z=n * R * R, rayleigh_p=min(p, 1.0))


def _ppc(w: np.ndarray) -> float:
    n = len(w)
    if n < 2:
        return np.nan
    return (abs(complex(w.sum(dtype=np.complex128))) ** 2 - n) / (n * (n - 1))


def _harm2(w: np.ndarray) -> np.ndarray:
    return w * w


def _phase_peaks(w: np.ndarray, n_bins: int = 72, sigma_bins: float = 3.0):
    if len(w) < 2:
        return np.nan, np.nan
    h, edges = np.histogram(np.angle(w), bins=n_bins, range=(-np.pi, np.pi))
    k = np.arange(-int(4 * sigma_bins), int(4 * sigma_bins) + 1)
    ker = np.exp(-0.5 * (k / sigma_bins) ** 2)
    ker /= ker.sum()
    pad = len(k) // 2
    sm = np.convolve(np.concatenate([h[-pad:], h, h[:pad]]).astype(float), ker, mode="valid")
    centers = np.degrees((edges[:-1] + edges[1:]) / 2)
    i0 = int(np.argmax(sm))
    cand = [i for i in range(n_bins) if sm[i] > sm[i - 1] and sm[i] >= sm[(i + 1) % n_bins] and i != i0]
    best = np.nan
    for i in sorted(cand, key=lambda j: -sm[j]):
        d = abs((centers[i] - centers[i0] + 180) % 360 - 180)
        if d >= 60 and sm[i] >= 0.6 * sm[i0]:
            best = float(centers[i])
            break
    return float(centers[i0]), best


def _frac_near(w: np.ndarray, center_deg: float, half_width_deg: float = 45.0) -> float:
    if len(w) == 0 or not np.isfinite(center_deg):
        return np.nan
    d = np.abs((np.degrees(np.angle(w)) - center_deg + 180) % 360 - 180)
    return float((d <= half_width_deg).mean())


def _replicate_sums(w: np.ndarray, rid: np.ndarray, n_rep: int):
    n = np.bincount(rid, minlength=n_rep).astype(float)
    w2 = _harm2(w)
    S = np.bincount(rid, weights=w.real, minlength=n_rep) + 1j * np.bincount(rid, weights=w.imag, minlength=n_rep)
    S2 = np.bincount(rid, weights=w2.real, minlength=n_rep) + 1j * np.bincount(rid, weights=w2.imag, minlength=n_rep)
    return n, S, S2


def _replicate_tests(n_r, S_r, S2_r, min_n: int, min_rep: int, n_boot: int, rng) -> dict:
    out = dict(n_rep=0, ppc_rep_mean=np.nan, ppc_rep_sem=np.nan, p_rep=np.nan, p_rep2=np.nan, ppc_ci_lo=np.nan,
               ppc_ci_hi=np.nan, ppc2_ci_lo=np.nan, ppc2_ci_hi=np.nan, p_phase_rep=np.nan)
    valid = n_r >= max(min_n, 2)
    k = int(valid.sum())
    out["n_rep"] = k
    if k < 2:
        return out
    n, S, S2 = n_r[valid], S_r[valid], S2_r[valid]
    ppc_r = (np.abs(S) ** 2 - n) / (n * (n - 1))
    out["ppc_rep_mean"], out["ppc_rep_sem"] = float(ppc_r.mean()), float(ppc_r.std(ddof=1) / np.sqrt(k))
    if k < min_rep:
        return out
    pick = rng.integers(0, k, (n_boot, k))
    nb = n[pick].sum(axis=1)

    def boot(Sx):
        return (np.abs(Sx[pick].sum(axis=1)) ** 2 - nb) / (nb * (nb - 1))

    b1, b2 = boot(S), boot(S2)
    out["ppc_ci_lo"], out["ppc_ci_hi"] = (float(v) for v in np.nanpercentile(b1, [2.5, 97.5]))
    out["ppc2_ci_lo"], out["ppc2_ci_hi"] = (float(v) for v in np.nanpercentile(b2, [2.5, 97.5]))
    out["p_rep"] = (1 + float((b1 <= 0).sum())) / (1 + n_boot)
    out["p_rep2"] = (1 + float((b2 <= 0).sum())) / (1 + n_boot)
    ok = np.abs(S) > 0
    out["p_phase_rep"] = circ_stats(S[ok] / np.abs(S[ok]))["rayleigh_p"] if ok.sum() >= 3 else np.nan
    return out


def gaussian_sum_tail(z_null: np.ndarray, z_obs: complex) -> float:
    """P(|Z|^2 >= |z_obs|^2) for Z bivariate normal, fitted to the surrogate phasor sums (each divided by sqrt(n))."""
    v = np.c_[z_null.real, z_null.imag]
    lam, U = np.linalg.eigh(np.cov(v.T))
    lam = np.maximum(lam, 1e-12 * max(lam.max(), 1e-300))
    lam2, lam1 = lam
    d2, d1 = (U.T @ v.mean(axis=0)) / np.sqrt(lam)
    a = abs(z_obs) ** 2
    r1 = np.sqrt(a / lam1)
    outer = norm.sf(r1 - d1) + norm.sf(r1 + d1)

    def inner(x1):
        r2 = np.sqrt(max(a - lam1 * x1 * x1, 0.0) / lam2)
        return norm.pdf(x1 - d1) * (norm.sf(r2 - d2) + norm.sf(r2 + d2))

    mid, _ = integrate.quad(inner, -r1, r1, points=[d1] if -r1 < d1 < r1 else None, epsabs=0.0, epsrel=1e-6, limit=200)
    return float(min(1.0, outer + mid))


def _surr_p(null: np.ndarray, obs: float, z_null=None, z_obs=None, tail: str = "gaussian_sum"):
    if len(null) < 2 or not np.isfinite(obs):
        return np.nan, False
    k = int((null >= obs).sum())
    emp = (1 + k) / (1 + len(null))
    if k > 0:
        return emp, False
    if tail == "gaussian_sum" and z_null is not None and len(z_null) >= 20:
        return max(min(emp, gaussian_sum_tail(z_null, z_obs)), 1e-300), True
    sd = float(null.std(ddof=1))
    if tail == "normal_ppc" and sd > 0:
        return max(float(norm.sf((obs - null.mean()) / sd)), 1e-300), True
    return emp, False


def _finalize_significance(stats: pd.DataFrame, alpha: float = 0.05, min_ppc: float = DEFAULT_MIN_PPC) -> pd.DataFrame:
    if stats.empty:
        return stats
    st = stats.copy()
    st["n_tests"] = int(np.isfinite(st["p_used"]).sum())
    st["q_fdr"] = core.benjamini_hochberg(st["p_used"].to_numpy(float))
    st["p_bonf"] = np.minimum(1.0, st["p_used"] * st["n_tests"])
    sig = st["q_fdr"].to_numpy(float) < alpha
    bim = st["_bimodal"].to_numpy(bool)
    use2 = sig & bim
    ci1, ci2 = np.array(st["_ci1"].tolist(), float).reshape(-1, 2), np.array(st["_ci2"].tolist(), float).reshape(-1, 2)
    ci = np.where(use2[:, None], ci2, ci1)
    st["ppc_ci_lo"], st["ppc_ci_hi"] = ci[:, 0], ci[:, 1]
    st["ppc_best"] = np.where(use2, st["ppc2"], st["ppc"])
    weak = sig & (st["ppc_best"].to_numpy(float) < min_ppc)
    st["min_ppc"] = min_ppc
    st["significant"] = sig
    st["locked"] = sig & ~weak
    st["shape"] = np.where(st["low_n"].astype(bool), "low_n", np.where(~sig, "none", np.where(weak, "weak", np.where(bim, "bimodal", "unimodal"))))
    st["lock_phase_deg"] = np.where(st["shape"] == "unimodal", st["_mean_phase"], np.where(st["shape"] == "bimodal", st["mode_phase_deg"], np.nan))
    return st.drop(columns=["_ci1", "_ci2", "_bimodal", "_mean_phase"])


@dataclass
class PhaseLockResult:
    recording: str
    fs_spike: float
    fs_lfp: float
    windows: pd.DataFrame
    stats: pd.DataFrame
    hist: dict
    hist_edges: np.ndarray
    groups: dict
    lfp_sources: dict
    bands: dict
    params: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    epoch_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    epoch_info: pd.DataFrame = field(default_factory=pd.DataFrame)
    epoch_hist: dict = field(default_factory=dict)
    spike_data: dict = field(default_factory=dict)
    ctx: dict = field(default_factory=dict, repr=False)


def run_phase_locking(mouse_dir, src, groups: dict, *, mode: str = "whole", interval=(None, None),
                      time_ref: str = "led", scorer_path=None, labels=None,
                      epoch_type: str = core.DEFAULT_EPOCH_TYPE, window_s: float = core.DEFAULT_WINDOW_S,
                      fps: float = core.DEFAULT_BEHAVIOR_FPS, led_frame: int | None = None,
                      min_window_s: float = core.DEFAULT_MIN_WINDOW_S, merge_ms: float = sa.DEFAULT_MERGE_MS,
                      lfp_sources=None, bands: dict | None = None,
                      filter_order: int = DEFAULT_FILTER_ORDER, notch_hz: float | None = DEFAULT_NOTCH_HZ,
                      amp_percentile: float = DEFAULT_AMP_PERCENTILE, min_spikes: int = DEFAULT_MIN_SPIKES,
                      n_surrogates: int = DEFAULT_N_SURR, min_shift_s: float = DEFAULT_MIN_SHIFT_S,
                      n_bins: int = DEFAULT_N_BINS, seed: int = 0, min_spikes_epoch: int = DEFAULT_MIN_SPIKES_EPOCH,
                      alpha: float = 0.05, min_ppc: float = DEFAULT_MIN_PPC,
                      rep_block_s: float = DEFAULT_REP_BLOCK_S, store_spikes: bool = True,
                      surrogate_tail: str = "gaussian_sum", log=print) -> PhaseLockResult:
    if surrogate_tail not in TAIL_MODELS:
        raise ValueError(f"surrogate_tail must be one of {TAIL_MODELS}.")
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    bands = dict(bands or DEFAULT_PL_BANDS)
    if isinstance(lfp_sources, str):
        lfp_sources = parse_tokens(lfp_sources)

    windows, led_frame, qc, warns = core.build_windows(
        mouse_dir, src, mode=mode, interval=interval, time_ref=time_ref, scorer_path=scorer_path, labels=labels,
        epoch_type=epoch_type, window_s=window_s, fps=fps, led_frame=led_frame, min_window_s=min_window_s, log=log)
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))

    data, fs_l, channels, regions, meta = load_lfp_traces(mouse_dir)
    fs_s, T = float(src.fs), int(src.n_samples)
    n_l = data.shape[0]
    warns += check_bands(bands, fs_l, meta.get("lfp_processing", {}).get("fmax_hz"))
    if abs(n_l / fs_l - T / fs_s) > 1.0:
        warns.append(f"LFP ({n_l / fs_l:.1f} s) and spike band ({T / fs_s:.1f} s) differ in length by more than 1 s: "
                     "check that both were cut at the same LED onset.")
    sources = build_lfp_sources(data, channels, regions, lfp_sources)
    del data
    log(f"[{src.mouse}] LFP {fs_l:.1f} Hz | sources: {', '.join(f'{k} ({v[1]})' for k, v in sources.items())} | "
        f"{len(groups)} spike groups | bands: " + ", ".join(f"{b} {lo:g}-{hi:g}" for b, (lo, hi) in bands.items()))
    notched = {k: notch_filter(tr, fs_l, notch_hz) for k, (tr, _) in sources.items()}
    src_region = {k: v[1] for k, v in sources.items()}

    times = sa.group_event_times(src, groups, merge_ms)
    ratio = fs_l / fs_s
    win_by_label, info_rows = {}, []
    for lab, d in ok.groupby("label", sort=True):
        win_by_label[lab] = (d["sample_start"].to_numpy(np.int64), d["sample_end"].to_numpy(np.int64))
        info_rows.append(pd.DataFrame({
            "recording": src.mouse, "label": lab, "epoch": np.arange(1, len(d) + 1),
            "segment_index": d["segment_index"].to_numpy() if "segment_index" in d else np.arange(len(d)),
            "start_s": d["sample_start"].to_numpy() / fs_s, "end_s": d["sample_end"].to_numpy() / fs_s,
            "duration_s": (d["sample_end"].to_numpy() - d["sample_start"].to_numpy()) / fs_s}))
    epoch_info = pd.concat(info_rows, ignore_index=True)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    min_shift = int(min_shift_s * fs_s)
    if T < 4 * min_shift:
        min_shift = T // 4
        warns.append(f"Recording is short: surrogate shifts are limited to >= {min_shift / fs_s:.1f} s.")

    rows, hist, ep_rows, ep_hist, spike_data = [], {}, [], {}, {}
    for band, (lo, hi) in bands.items():
        log(f"Band {band} ({lo:g}-{hi:g} Hz): filtering LFP and computing phases ...")
        arr = {}
        for s, tr in notched.items():
            u, amp = bandpass_phase(tr, fs_l, lo, hi, filter_order)
            arr[s] = (u, amp, float(np.percentile(amp, amp_percentile)) if amp_percentile > 0 else 0.0)
        rng = np.random.default_rng(seed)
        shifts = rng.integers(min_shift, T - min_shift, n_surrogates) if n_surrogates > 0 else []
        for lab, (wlo, whi) in win_by_label.items():
            nwin = len(wlo)
            dur_s = float((whi - wlo).sum()) / fs_s
            ew = epoch_info[epoch_info["label"] == lab]

            blk = int(rep_block_s * fs_s) if rep_block_s and rep_block_s > 0 else int(2 * T)
            n_blk = np.maximum(np.ceil((whi - wlo) / blk).astype(np.int64), 1)
            blk_off = np.cumsum(n_blk) - n_blk
            n_rep_tot = int(n_blk.sum())
            rng_b = np.random.default_rng(seed + 1)
            obs, need = {}, {g: [] for g in groups}
            for g in groups:
                t, wid = _gather(times[g], wlo, whi, with_ids=True)
                if store_spikes and band == next(iter(bands)):
                    spike_data[(lab, g)] = {"t_s": t / fs_s, "epoch": (wid + 1).astype(np.int32), "phase": {}, "amp": {}}
                for sname, (u, amp, thr) in arr.items():
                    w, idx, a_sp = spike_phasors_ex(u, amp, t, ratio, thr)
                    n_sp = len(w)
                    wk0 = wid[idx]
                    rid = blk_off[wk0] + np.minimum((t[idx] - wlo[wk0]) // blk, n_blk[wk0] - 1) if n_sp else np.zeros(0, np.int64)
                    n_r, S_r, S2_r = _replicate_sums(w, rid, n_rep_tot)
                    rep_res = _replicate_tests(n_r, S_r, S2_r, min_spikes_epoch, DEFAULT_MIN_REPLICATES, DEFAULT_N_BOOT, rng_b)
                    obs[(g, sname)] = (w, circ_stats(w), circ_stats(_harm2(w)), rep_res)
                    ph = np.angle(w)
                    bi = np.clip(np.searchsorted(edges, ph, side="right") - 1, 0, n_bins - 1)
                    wk = wid[idx]
                    eh = np.bincount(wk * n_bins + bi, minlength=nwin * n_bins).reshape(nwin, n_bins).astype(np.int32) \
                        if n_sp else np.zeros((nwin, n_bins), np.int32)
                    ep_hist[(lab, g, sname, band)] = eh
                    hist[(lab, g, sname, band)] = eh.sum(axis=0)

                    n_w = np.bincount(wk, minlength=nwin).astype(float) if n_sp else np.zeros(nwin)
                    Sw = (np.bincount(wk, weights=w.real, minlength=nwin) + 1j * np.bincount(wk, weights=w.imag, minlength=nwin)
                          if n_sp else np.zeros(nwin, complex))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        okw = n_w >= max(min_spikes_epoch, 2)
                        mvl_w = np.where(okw, np.abs(Sw) / n_w, np.nan)
                        ppc_w = np.where(okw, (np.abs(Sw) ** 2 - n_w) / (n_w * (n_w - 1)), np.nan)
                        ang_w = np.where(okw, np.degrees(np.angle(Sw)), np.nan)
                    spec = groups[g]
                    sreg, lreg = spec.get("region", ""), src_region[sname]
                    rel = ("same" if sreg == lreg else "cross") if sreg not in ("", "other") and lreg not in ("", "other") else "n/a"
                    ep_rows.append(pd.DataFrame({
                        "recording": src.mouse, "label": lab, "epoch": ew["epoch"].to_numpy(),
                        "segment_index": ew["segment_index"].to_numpy(), "start_s": ew["start_s"].to_numpy(),
                        "end_s": ew["end_s"].to_numpy(), "duration_s": ew["duration_s"].to_numpy(),
                        "group": g, "kind": spec["kind"], "spike_region": sreg, "lfp_source": sname, "lfp_region": lreg,
                        "relation": rel, "band": band, "n_spikes": n_w.astype(int),
                        "rate_hz": n_w / ew["duration_s"].to_numpy(), "mvl": mvl_w, "ppc": ppc_w, "mean_phase_deg": ang_w}))
                    if store_spikes:
                        sd = spike_data[(lab, g)]
                        pfull = np.full(len(t), np.nan, np.float32)
                        afull = np.full(len(t), np.nan, np.float32)
                        pfull[idx], afull[idx] = np.degrees(ph), a_sp
                        sd["phase"][(sname, band)], sd["amp"][(sname, band)] = pfull, afull
                    if n_sp >= min_spikes:
                        need[g].append(sname)
            null = {(g, sname): np.full(len(shifts), np.nan) for g in groups for sname in need[g]}
            null2 = {(g, sname): np.full(len(shifts), np.nan) for g in groups for sname in need[g]}
            zn1 = {(g, sname): np.full(len(shifts), np.nan, complex) for g in groups for sname in need[g]}
            zn2 = {(g, sname): np.full(len(shifts), np.nan, complex) for g in groups for sname in need[g]}
            for k, d in enumerate(shifts):
                los, his = _shifted_windows(wlo, whi, int(d), T)
                for g in groups:
                    if not need[g]:
                        continue
                    t = (_gather(times[g], los, his) + int(d)) % T
                    for sname in need[g]:
                        u, amp, thr = arr[sname]
                        w_s = spike_phasors(u, amp, t, ratio, thr)
                        null[(g, sname)][k], null2[(g, sname)][k] = _ppc(w_s), _ppc(_harm2(w_s))
                        if len(w_s) > 1:
                            zn1[(g, sname)][k] = complex(w_s.sum(dtype=np.complex128)) / np.sqrt(len(w_s))
                            zn2[(g, sname)][k] = complex(_harm2(w_s).sum(dtype=np.complex128)) / np.sqrt(len(w_s))
            for g, spec in groups.items():
                for sname, (u, amp, thr) in arr.items():
                    w, st, st2, rr = obs[(g, sname)]
                    enough = st["n"] >= min_spikes
                    nan = np.nan

                    def _null(d):
                        v = d.get((g, sname))
                        v = v[np.isfinite(v)] if v is not None else np.array([])
                        return v, (float(v.mean()) if len(v) > 1 else nan), (float(v.std(ddof=1)) if len(v) > 1 else nan)

                    nv, nm, nsd = _null(null)
                    nv2, nm2, nsd2 = _null(null2)
                    ppc2 = _ppc(_harm2(w)) if enough else nan
                    if enough:
                        sq = np.sqrt(len(w))
                        z1n, z2n = zn1.get((g, sname)), zn2.get((g, sname))
                        z1n = z1n[np.isfinite(z1n)] if z1n is not None else None
                        z2n = z2n[np.isfinite(z2n)] if z2n is not None else None
                        p_s1, z1 = _surr_p(nv, st["ppc"], z1n, complex(w.sum(dtype=np.complex128)) / sq, surrogate_tail)
                        p_s2, z2 = _surr_p(nv2, ppc2, z2n, complex(_harm2(w).sum(dtype=np.complex128)) / sq, surrogate_tail)
                    else:
                        p_s1, z1, p_s2, z2 = nan, False, nan, False

                    def _pick(p_rep, p_surr, zflag, p_ray):
                        zs = "_tail" if zflag else ""
                        if np.isfinite(p_rep) and np.isfinite(p_surr):
                            return max(p_rep, p_surr), "epochs+shuffle" + zs
                        if np.isfinite(p_surr):
                            return p_surr, "shuffle" + zs
                        if np.isfinite(p_rep):
                            return p_rep, "epochs"
                        return p_ray, "rayleigh"

                    if enough:
                        (p1, src1), (p2, src2) = (_pick(rr["p_rep"], p_s1, z1, st["rayleigh_p"]),
                                                  _pick(rr["p_rep2"], p_s2, z2, st2["rayleigh_p"]))

                        p_used, p_src = (min(1.0, 2 * p1), src1) if p1 <= p2 else (min(1.0, 2 * p2), src2)
                        mode, second = _phase_peaks(w)
                        bimodal = bool(p2 < p1 and ppc2 > st["ppc"])
                    else:
                        p_used, p_src, mode, second, bimodal = nan, "", nan, nan, False
                    sreg, lreg = spec.get("region", ""), src_region[sname]
                    rel = ("same" if sreg == lreg else "cross") if sreg not in ("", "other") and lreg not in ("", "other") else "n/a"
                    rows.append({
                        "recording": src.mouse, "label": lab, "group": g, "kind": spec["kind"], "spike_region": sreg,
                        "lfp_source": sname, "lfp_region": lreg, "relation": rel, "band": band, "band_lo": lo, "band_hi": hi,
                        "n_windows": nwin, "window_time_s": dur_s, "n_spikes": st["n"],
                        "rate_hz": st["n"] / dur_s if dur_s > 0 else nan,
                        "mvl": st["mvl"] if enough else nan, "ppc": st["ppc"] if enough else nan,
                        "mean_phase_deg": st["mean_phase_deg"] if enough else nan,
                        "rayleigh_z": st["rayleigh_z"] if enough else nan,
                        "rayleigh_p": st["rayleigh_p"] if enough else nan,
                        "ppc_null_mean": nm, "ppc_null_sd": nsd,
                        "ppc_z": (st["ppc"] - nm) / nsd if enough and nsd and np.isfinite(nsd) and nsd > 0 else nan,
                        "ppc_p_surr": p_s1,

                        "n_replicates": rr["n_rep"], "ppc_rep_mean": rr["ppc_rep_mean"], "ppc_rep_sem": rr["ppc_rep_sem"],
                        "_ci1": (rr["ppc_ci_lo"], rr["ppc_ci_hi"]), "_ci2": (rr["ppc2_ci_lo"], rr["ppc2_ci_hi"]), "_bimodal": bimodal,
                        "p_rep": rr["p_rep"], "p_phase_rep": rr["p_phase_rep"],
                        "mvl2": st2["mvl"] if enough else nan, "ppc2": ppc2,
                        "ppc2_z": (ppc2 - nm2) / nsd2 if enough and nsd2 and np.isfinite(nsd2) and nsd2 > 0 else nan,
                        "ppc2_p_surr": p_s2, "p_rep2": rr["p_rep2"],
                        "p_used": p_used, "p_source": p_src,
                        "mode_phase_deg": mode, "second_peak_deg": second, "_mean_phase": st["mean_phase_deg"] if enough else nan,
                        "frac_near_mode": _frac_near(w, mode) if enough else nan,
                        "low_n": not enough})
            log(f"  {band} · {lab}: done ({nwin} windows, {dur_s:.0f} s)")
        del arr

    stats = pd.DataFrame(rows)
    stats = _finalize_significance(stats, alpha, min_ppc)
    n_low = int(stats.drop_duplicates(["label", "group", "lfp_source"])["low_n"].sum()) if len(stats) else 0
    if n_low:
        warns.append(f"{n_low} label x group x LFP combinations have fewer than {min_spikes} spikes: statistics left empty.")
    for w in warns:
        log("WARNING: " + w)
    params = {"mode": mode, "interval": list(interval), "time_ref": time_ref, "epoch_type": epoch_type,
              "window_s": window_s, "labels": labels, "behavior_fps": fps, "led_frame": led_frame,
              "merge_ms": merge_ms, "scorer_file": str(scorer_path) if mode == "epochs" else None,
              "lfp_sources": {k: v[1] for k, v in sources.items()}, "bands": {k: list(v) for k, v in bands.items()},
              "filter_order": filter_order, "notch_hz": notch_hz, "amp_percentile": amp_percentile,
              "min_spikes": min_spikes, "alpha_fdr": alpha, "min_ppc": min_ppc, "n_surrogates": n_surrogates,
              "surrogate_tail": surrogate_tail, "min_shift_s": min_shift_s, "rep_block_s": rep_block_s,
              "n_bins": n_bins, "seed": seed, "min_spikes_epoch": min_spikes_epoch, "groups": list(groups),
              "spike_source": "single units" if hasattr(src, "unit_channels") else "multiunit",
              "spike_params": getattr(src, "params", {})}
    return PhaseLockResult(recording=src.mouse, fs_spike=fs_s, fs_lfp=fs_l, windows=windows, stats=stats,
                           hist=hist, hist_edges=edges, groups=groups, lfp_sources=src_region, bands=bands,
                           params=params, sync=qc, warnings=warns,
                           epoch_stats=pd.concat(ep_rows, ignore_index=True) if ep_rows else pd.DataFrame(),
                           epoch_info=epoch_info, epoch_hist=ep_hist, spike_data=spike_data,
                           ctx={"mouse_dir": mouse_dir, "times": times, "ratio": ratio, "fs_spike": fs_s, "fs_lfp": fs_l,
                                "notch_hz": notch_hz, "filter_order": filter_order, "src_tokens": list(lfp_sources or []),
                                "min_spikes_epoch": min_spikes_epoch, "traces": {}})


def wave_distribution(result: PhaseLockResult, group: str, source: str, band: str, label: str,
                      min_spikes_epoch: int | None = None) -> dict | None:
    eh = result.epoch_hist.get((label, group, source, band))
    if eh is None:
        return None
    mn = result.params.get("min_spikes_epoch", DEFAULT_MIN_SPIKES_EPOCH) if min_spikes_epoch is None else min_spikes_epoch
    centers = np.degrees((result.hist_edges[:-1] + result.hist_edges[1:]) / 2) % 360
    order = np.argsort(centers)
    eh = eh[:, order].astype(float)
    n = eh.sum(axis=1)
    valid = n >= max(mn, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(valid[:, None], eh / np.where(n > 0, n, 1)[:, None], np.nan)
    tot = eh.sum()
    pooled = eh.sum(axis=0) / tot if tot > 0 else np.full(eh.shape[1], np.nan)
    nv = int(valid.sum())
    mean = np.nanmean(per, axis=0) if nv >= 1 else np.full(eh.shape[1], np.nan)
    sem = np.nanstd(per, axis=0, ddof=1) / np.sqrt(nv) if nv >= 3 else np.full(eh.shape[1], np.nan)
    return {"centers_deg": centers[order], "pooled": pooled, "mean": mean, "sem": sem, "per_epoch": per,
            "counts": eh.astype(int), "n_spikes": int(tot), "n_epochs": len(n), "n_epochs_valid": nv,
            "uniform": 1.0 / eh.shape[1]}


def example_segment(result: PhaseLockResult, group: str, source: str, band: str, label: str, epoch: int,
                    start_offset_s: float = 0.0, dur_s: float | None = None, pad_s: float = 2.0) -> dict:
    ctx = result.ctx
    ei = result.epoch_info
    row = ei[(ei["label"] == label) & (ei["epoch"] == int(epoch))]
    if row.empty:
        raise ValueError(f"Epoch {epoch} of '{label}' does not exist (1 to {int((ei['label'] == label).sum())}).")
    lo, hi = result.bands[band]
    if dur_s is None:
        dur_s = float(np.clip(8.0 / (0.5 * (lo + hi)), 0.3, 3.0))
    e0, e1 = float(row["start_s"].iloc[0]), float(row["end_s"].iloc[0])
    t0 = e0 + max(start_offset_s, 0.0)
    t1 = min(t0 + dur_s, e1)
    if t1 <= t0:
        raise ValueError("The chosen start is after the end of the epoch.")
    fs = result.fs_lfp
    lfp_dir = core.find_processed_lfp(ctx["mouse_dir"])
    rec = core.load_recording(lfp_dir)
    channels = [str(c) for c in rec.channel_ids]
    ids = dict(zip(channels, rec.channel_ids))
    meta, _ = core.load_metadata(lfp_dir)
    regions = core.channel_regions(channels, meta)
    n = rec.get_num_frames(segment_index=core.SEGMENT)
    a, b = max(int((t0 - pad_s) * fs), 0), min(int((t1 + pad_s) * fs), n)
    if source.endswith("_avg") and source[:-4] in set(regions.values()):
        use = [c for c in channels if regions.get(c) == source[:-4]]
    else:
        use = [source]
    x = rec.get_traces(start_frame=a, end_frame=b, channel_ids=[ids[c] for c in use],
                       segment_index=core.SEGMENT).astype(np.float64).mean(axis=1)
    x = notch_filter(x, fs, ctx.get("notch_hz"))
    u, amp = bandpass_phase(x, fs, lo, hi, ctx.get("filter_order", DEFAULT_FILTER_ORDER))
    filt = np.real(u.astype(np.complex128)) * amp
    t = (np.arange(a, b) / fs)
    sel = (t >= t0) & (t <= t1)
    sd = result.spike_data.get((label, group))
    if sd is None:
        raise ValueError("Spike times were not stored in this result (store_spikes=False).")
    ph = sd["phase"].get((source, band))
    m = (sd["epoch"] == int(epoch)) & (sd["t_s"] >= t0) & (sd["t_s"] <= t1)
    return {"t": t[sel], "raw": (x - x[sel].mean())[sel], "filt": filt[sel], "env": amp[sel],
            "spike_t": sd["t_s"][m], "spike_phase_deg": ph[m] if ph is not None else np.full(int(m.sum()), np.nan),
            "t0": t0, "t1": t1, "epoch_start": e0, "epoch_end": e1, "dur_s": t1 - t0}


def export_results(result: PhaseLockResult, out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    centers = np.degrees((result.hist_edges[:-1] + result.hist_edges[1:]) / 2)
    hrows = [pd.DataFrame({"label": k[0], "group": k[1], "lfp_source": k[2], "band": k[3],
                           "phase_bin_deg": centers, "count": v}) for k, v in result.hist.items()]
    files = {"stats.csv": result.stats, "windows.csv": result.windows,
             "sync_qc.csv": pd.DataFrame([{"recording": result.recording, **result.sync}]),
             "phase_hist.csv": pd.concat(hrows, ignore_index=True) if hrows else pd.DataFrame()}
    paths = []
    for fname, df in files.items():
        p = out_dir / fname
        df.to_csv(p, index=False)
        paths.append(p)
    p = out_dir / "params.json"
    p.write_text(json.dumps({result.recording: result.params}, indent=2, default=str))
    paths.append(p)
    return paths


METRICS = {"ppc_best": "PPC (2nd harmonic if two-peaked)", "ppc": "PPC (pairwise phase consistency)",
           "ppc2": "PPC of the 2nd harmonic (two preferred phases)", "mvl": "Mean vector length",
           "ppc_z": "PPC z-score vs surrogates"}
METRIC_SHORT = {"ppc_best": "PPC", "ppc": "PPC (1 peak)", "ppc2": "PPC (2 peaks)", "mvl": "MVL", "ppc_z": "PPC z"}


def _colors(n):
    return [matplotlib.colormaps["tab10"].colors[i % 10] for i in range(n)]


def _label_colors(labels):
    labels = sorted(set(labels))
    return dict(zip(labels, _colors(len(labels))))


def _pval(df):
    p = df["ppc_p_surr"].to_numpy(float)
    old = np.where(np.isfinite(p), p, df["rayleigh_p"].to_numpy(float))
    for c in ("q_fdr", "p_used"):
        if c in df:
            pu = df[c].to_numpy(float)
            return np.where(np.isfinite(pu), pu, old)
    return old


def _sig(df):
    if "locked" in df:
        return df["locked"].to_numpy(bool)
    return _pval(df) < 0.05


def _pref(df):
    return df["lock_phase_deg"] if "lock_phase_deg" in df else df["mean_phase_deg"]


def _empty(fig, text):
    fig.clear()
    ax = fig.add_subplot(1, 1, 1)
    ax.text(0.5, 0.5, text, ha="center", va="center", color="0.5")
    ax.axis("off")


def _subset(result, source=None, kinds=None, label=None):
    d = result.stats
    if source is not None:
        d = d[d["lfp_source"] == source]
    if kinds:
        d = d[d["kind"].isin(kinds)]
    if label not in (None, "all"):
        d = d[d["label"] == label]
    return d


def plot_coupling_bars(fig, result, source, metric="ppc_best", kinds=None):
    d = _subset(result, source, kinds)
    d = d[np.isfinite(d[metric])] if len(d) else d
    if d.empty:
        return _empty(fig, "no coupling to show (too few spikes, or surrogates not run for ppc_z)")
    bands = [b for b in result.bands if b in set(d["band"])]
    groups = [g for g in result.groups if g in set(d["group"])]
    labels = sorted(d["label"].unique())
    cmap = _label_colors(labels)
    fig.clear()
    many = len(groups) > 6
    fig.set_size_inches(narrow_width(len(groups), len(labels)), 1.9 * len(bands) + (2.0 if many else 1.4))
    axes = np.atleast_1d(fig.subplots(len(bands), 1, sharex=True))
    for ax, band in zip(axes, bands):
        sub = d[d["band"] == band]
        mean, sig, err, pts = {}, {}, {}, {}
        es = result.epoch_stats
        ecol = {"ppc_best": "ppc", "ppc": "ppc", "mvl": "mvl"}.get(metric)
        for lab in labels:
            for g in groups:
                r = sub[(sub["group"] == g) & (sub["label"] == lab)]
                if len(r):
                    mean[(g, lab)] = float(r[metric].iloc[0])
                    sig[(g, lab)] = bool(_sig(r)[0])
                    if ecol and len(es) and (metric != "ppc_best" or r["shape"].iloc[0] != "bimodal"):
                        v = es[(es["group"] == g) & (es["label"] == lab) & (es["lfp_source"] == source) & (es["band"] == band)][ecol]
                        v = v.dropna().to_numpy(float)
                        if len(v) >= 2:
                            pts[(g, lab)] = v
                            err[(g, lab)] = float(v.std(ddof=1) / np.sqrt(len(v)))
        dot_panel(ax, groups, labels, cmap, mean, err, pts, sig=sig, size=6)
        ax.axhline(0, color="0.5", lw=0.8, ls="--" if metric == "ppc_z" else "-")
        ax.set_ylabel(f"{band}\n{METRIC_SHORT.get(metric, metric)}", fontsize=8)
    axes[-1].set_xticklabels(groups, rotation=60 if many else 0, ha="right" if many else "center", fontsize=8)
    axes[0].set_title(f"Spike-LFP coupling to {source}   (* p < 0.05)", fontsize=9)
    axes[-1].legend(ncol=min(len(labels), 4), fontsize=8, loc="upper center",
                    bbox_to_anchor=(0.5, -0.45 if many else -0.3), frameon=False)
    fig.tight_layout()


def plot_phase_histograms(fig, result, group, source, bands=None, labels=None):
    bands = list(bands or result.bands)
    d = _subset(result, source)
    d = d[d["group"] == group]
    labs = list(labels or sorted(d["label"].unique()))
    if not labs or not bands:
        return _empty(fig, "no data")
    edges = result.hist_edges
    centers, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    cmap = _label_colors(labs)
    fig.clear()
    k = 0
    for band in bands:
        for lab in labs:
            k += 1
            ax = fig.add_subplot(len(bands), len(labs), k, projection="polar")
            counts = result.hist.get((lab, group, source, band))
            r = d[(d["band"] == band) & (d["label"] == lab)]
            if counts is None or counts.sum() == 0:
                ax.set_title(f"{band} · {lab}: no spikes", fontsize=7)
                continue
            frac = counts / counts.sum()
            ax.bar(centers, frac, width=width, color=cmap[lab], alpha=0.75, edgecolor="none")
            if len(r) and np.isfinite(r["mvl"].iloc[0]):
                p = _pval(r)[0]
                shape = r["shape"].iloc[0] if "shape" in r else "unimodal"
                best = r["ppc_best"].iloc[0] if "ppc_best" in r else r["ppc"].iloc[0]
                if shape == "unimodal":
                    ax.plot([0, np.radians(r["mean_phase_deg"].iloc[0])], [0, r["mvl"].iloc[0] * frac.max() * 3],
                            color="k", lw=1.6)
                    note = "one preferred phase"
                elif shape == "bimodal":
                    m1 = r["mode_phase_deg"].iloc[0]
                    m2 = r["second_peak_deg"].iloc[0]
                    m2 = m2 if np.isfinite(m2) else m1 + 180.0
                    for m in (m1, m2):
                        ax.plot([np.radians(m)] * 2, [0, frac.max() * 1.1], color="k", lw=1.4, ls="--")
                    note = "TWO preferred phases"
                elif shape == "weak":
                    note = f"significant but very weak (PPC < {r['min_ppc'].iloc[0] if 'min_ppc' in r else DEFAULT_MIN_PPC:g})"
                else:
                    note = "no significant locking"
                ttl = (f"{band} · {lab}\nn={int(r['n_spikes'].iloc[0]):,}  PPC={best:.4f}  q={p:.3g}\n{note}")
            else:
                ttl = f"{band} · {lab}\nn={int(counts.sum()):,} (too few for statistics)"
            ax.set_title(ttl, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_yticklabels([])
    fig.suptitle(f"{group}  vs  {source}", fontsize=9)
    fig.tight_layout()


def plot_coupling_heatmap(fig, result, source, metric="ppc_z", kinds=None, label=None):
    d = _subset(result, source, kinds, label)
    if d.empty or not np.isfinite(d[metric]).any():
        return _empty(fig, "no coupling to show")
    labels = sorted(d["label"].unique())
    bands = [b for b in result.bands if b in set(d["band"])]
    groups = [g for g in result.groups if g in set(d["group"])]
    fig.clear()
    fig.set_size_inches(min(11.0, 2.4 + len(labels) * (0.55 * len(bands) + 0.6)), max(3.6, 0.3 * len(groups) + 2.2))
    axes = np.atleast_1d(fig.subplots(1, len(labels), sharey=True))
    vals = d[metric].to_numpy(float)
    vmax = np.nanpercentile(vals, 98)
    kw = dict(cmap="magma", vmin=0 if metric != "ppc_z" else min(0, np.nanpercentile(vals, 2)), vmax=max(vmax, 1e-9))
    im = None
    for ax, lab in zip(axes, labels):
        M = np.full((len(groups), len(bands)), np.nan)
        S = np.zeros_like(M, bool)
        for gi, g in enumerate(groups):
            for bi, b in enumerate(bands):
                r = d[(d["label"] == lab) & (d["group"] == g) & (d["band"] == b)]
                if len(r):
                    M[gi, bi] = r[metric].iloc[0]
                    S[gi, bi] = _sig(r)[0]
        im = ax.imshow(M, aspect="auto", interpolation="nearest", **kw)
        for gi, bi in zip(*np.nonzero(S)):
            ax.text(bi, gi, "*", ha="center", va="center", color="w", fontsize=10)
        ax.set_xticks(range(len(bands)))
        ax.set_xticklabels(bands, rotation=45, fontsize=7)
        ax.set_title(lab, fontsize=9)
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels(groups, fontsize=7)
    fig.colorbar(im, ax=list(axes), label=METRICS[metric], pad=0.01, fraction=0.04)


def plot_preferred_phase(fig, result, source, band, metric="ppc_best", kinds=("unit",), label=None):
    d = _subset(result, source, kinds, label)
    n_all = int((d["band"] == band).sum())
    d = d[(d["band"] == band) & np.isfinite(d[metric]) & np.isfinite(_pref(d))]
    if d.empty:
        d = _subset(result, source, None, label)
        n_all = int((d["band"] == band).sum())
        d = d[(d["band"] == band) & np.isfinite(d[metric]) & np.isfinite(_pref(d))]
    if d.empty:
        return _empty(fig, "no significantly locked unit / group to show\n(a preferred phase is only defined where there is locking)")
    groups = [g for g in result.groups if g in set(d["group"])]
    labels = sorted(d["label"].unique())
    tab = matplotlib.colormaps["tab20"].colors
    gcol = {g: tab[i % 20] for i, g in enumerate(groups)}
    marks = dict(zip(labels, ["o", "s", "^", "D", "v", "P", "X", "h"] * 4))
    fig.clear()
    n_leg_rows = int(np.ceil(len(groups) / 4))
    fig.set_size_inches(7.5, 7.0 + 0.25 * n_leg_rows)
    ax = fig.add_subplot(1, 1, 1, projection="polar")
    for _, r in d.iterrows():
        ang, rad, g, lab = np.radians(_pref(r)), r[metric], r["group"], r["label"]
        sig = bool(_sig(r.to_frame().T)[0])
        ax.scatter([ang], [rad], s=60, marker=marks[lab], edgecolor=gcol[g], lw=1.6,
                   facecolor=gcol[g] if sig else "none", zorder=3)
        if len(d) <= 40:
            ax.annotate(g, (ang, rad), xytext=(5, 4), textcoords="offset points", fontsize=7, color="0.15")
    ax.set_title(f"Preferred phase · {band} · LFP {source}   (radius = {METRIC_SHORT.get(metric, metric)}, 0° = LFP peak)\n"
                 f"only significantly locked units: {len(d)} of {n_all} (two-peaked units are placed at their highest peak)",
                 fontsize=9, pad=14)
    from matplotlib.lines import Line2D
    gh = [Line2D([], [], marker="o", ls="", color=gcol[g], label=g) for g in groups]
    leg1 = ax.legend(handles=gh, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False,
                     title="colour = spike group / unit", title_fontsize=7)
    ax.add_artist(leg1)
    if len(labels) > 1 or label not in (None, "all"):
        lh = [Line2D([], [], marker=marks[l], ls="", color="0.3", label=l) for l in labels]
        ax.legend(handles=lh, ncol=len(labels), fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.07 - 0.07 * (n_leg_rows + 1)), frameon=False, title="shape = label (filled = p < 0.05)",
                  title_fontsize=7)
    fig.tight_layout()


WAVE_X = np.arange(0, 721, 1.0)
_WAVE_Y = np.cos(np.radians(WAVE_X))


def _two_cycles(centers, y):
    return np.concatenate([centers, centers + 360.0]), np.concatenate([y, y])


def _draw_wave_background(ax):
    ax2 = ax.twinx()
    ax2.plot(WAVE_X, _WAVE_Y, color="0.78", lw=3, zorder=0)
    ax2.set_ylim(-1.15, 1.15)
    ax2.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax2.spines[s].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    return ax2


def _phase_axis(ax, label=True):
    ax.set_xlim(0, 720)
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_xticklabels(["0\npeak", "90", "180\ntrough", "270", "360\npeak", "450", "540\ntrough", "630", "720\npeak"],
                       fontsize=7)
    if label:
        ax.set_xlabel("phase of the LFP oscillation (deg) · two cycles shown", fontsize=8)


def _stat_row(result, label, group, source, band):
    d = result.stats
    r = d[(d["label"] == label) & (d["group"] == group) & (d["lfp_source"] == source) & (d["band"] == band)]
    return r.iloc[0] if len(r) else None


def plot_wave_distribution(fig, result, group, source, bands=None, labels=None):
    bands = [b for b in (bands or result.bands) if b in result.bands]
    d = result.stats[(result.stats["group"] == group) & (result.stats["lfp_source"] == source)]
    labs = list(labels or sorted(d["label"].unique()))
    if not bands or not labs:
        return _empty(fig, "no data")
    cmap = _label_colors(labs)
    fig.clear()
    axes = np.atleast_1d(fig.subplots(len(bands), 1, sharex=True))
    for ax, band in zip(axes, bands):
        _draw_wave_background(ax)
        ymax = 0.0
        for lab in labs:
            wd = wave_distribution(result, group, source, band, lab)
            if wd is None or wd["n_spikes"] == 0:
                continue
            use_epochs = wd["n_epochs_valid"] >= 3
            y = (wd["mean"] if use_epochs else wd["pooled"]) * 100
            x, yy = _two_cycles(wd["centers_deg"], y)
            if len(labs) == 1:
                ax.bar(x, yy, width=360.0 / len(wd["centers_deg"]), color=cmap[lab], alpha=0.35, lw=0)
            if use_epochs:
                _, ss = _two_cycles(wd["centers_deg"], wd["sem"] * 100)
                ax.fill_between(x, yy - ss, yy + ss, color=cmap[lab], alpha=0.25, lw=0)
            r = _stat_row(result, lab, group, source, band)
            txt = f"{lab}  n={wd['n_spikes']:,} spikes"
            if r is not None and np.isfinite(r["ppc"]):
                shape = r["shape"] if "shape" in r else "unimodal"
                best = r["ppc_best"] if "ppc_best" in r else r["ppc"]
                txt += f"  PPC={best:.3f}"
                if shape == "unimodal":
                    txt += f"  preferred phase={r['mean_phase_deg'] % 360:.0f}°"
                elif shape == "bimodal":
                    m2 = r["second_peak_deg"]
                    txt += f"  TWO peaks: {r['mode_phase_deg'] % 360:.0f}° and {(m2 if np.isfinite(m2) else r['mode_phase_deg'] + 180) % 360:.0f}°"
                else:
                    txt += "  no significant locking"
            ax.plot(x, yy, color=cmap[lab], lw=1.8, label=txt)
            ymax = max(ymax, float(np.nanmax(yy + (ss if use_epochs else 0))))
        ax.axhline(100.0 / (len(result.hist_edges) - 1), color="k", ls="--", lw=0.8)
        ax.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)
        ax.set_ylabel(f"{band}\n% of spikes per bin", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        _phase_axis(ax, label=False)
    _phase_axis(axes[-1])
    axes[0].set_title(f"{group} · LFP {source}: distribution of spikes over the oscillation cycle", fontsize=9)
    fig.tight_layout()


def plot_wave_epochs(fig, result, group, source, band, label):
    wd = wave_distribution(result, group, source, band, label)
    if wd is None or wd["n_spikes"] == 0:
        return _empty(fig, "no spikes for this combination")
    per = wd["per_epoch"] * 100
    n_ep = per.shape[0]
    fig.clear()
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 3.2], width_ratios=[40, 1], hspace=0.12, wspace=0.04)
    top, hm, cbx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0], sharex=None), fig.add_subplot(gs[1, 1])
    _draw_wave_background(top)
    use = wd["n_epochs_valid"] >= 3
    y = (wd["mean"] if use else wd["pooled"]) * 100
    x, yy = _two_cycles(wd["centers_deg"], y)
    top.plot(x, yy, color="C0", lw=1.8)
    if use:
        _, ss = _two_cycles(wd["centers_deg"], wd["sem"] * 100)
        top.fill_between(x, yy - ss, yy + ss, color="C0", alpha=0.25, lw=0)
    top.axhline(wd["uniform"] * 100, color="k", ls="--", lw=0.8)
    top.set_ylim(0, max(float(np.nanmax(yy)) * 1.2, 1e-9))
    top.set_ylabel("% spikes / bin", fontsize=8)
    _phase_axis(top, label=False)
    top.tick_params(labelbottom=False)
    top.set_title(f"{group} · LFP {source} · {band} · {label}: {n_ep} epochs, {wd['n_epochs_valid']} with enough "
                  f"spikes ({wd['n_spikes']:,} spikes)", fontsize=9)
    tiled = np.concatenate([per, per], axis=1)
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad("0.88")
    vmax = np.nanpercentile(per, 99) if np.isfinite(per).any() else 1
    im = hm.imshow(np.ma.masked_invalid(tiled), aspect="auto", interpolation="nearest", cmap=cm, vmin=0,
                   vmax=max(vmax, 1e-9), extent=(0, 720, n_ep + 0.5, 0.5))
    es = result.epoch_stats
    if len(es):
        e = es[(es["label"] == label) & (es["group"] == group) & (es["lfp_source"] == source) & (es["band"] == band)]
        e = e[np.isfinite(e["mean_phase_deg"])]
        ph = e["mean_phase_deg"].to_numpy() % 360
        ep = e["epoch"].to_numpy()
        hm.scatter(ph, ep, s=14, color="w", edgecolor="k", lw=0.4, zorder=3)
        hm.scatter(ph + 360, ep, s=14, color="w", edgecolor="k", lw=0.4, zorder=3)
    _phase_axis(hm)
    hm.set_ylabel("epoch", fontsize=8)
    if n_ep <= 40:
        hm.set_yticks(range(1, n_ep + 1))
    hm.tick_params(axis="y", labelsize=7)
    fig.colorbar(im, cax=cbx, label="% of the epoch's spikes in the bin")
    cbx.tick_params(labelsize=7)


def plot_spikes_on_wave(fig, seg, group, source, band, label, epoch):
    t0 = seg["t0"]
    t = seg["t"] - t0
    st = seg["spike_t"] - t0
    fig.clear()
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 2.4, 0.8], width_ratios=[40, 1], hspace=0.12, wspace=0.04)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[1, 0], sharex=a1)
    a3 = fig.add_subplot(gs[2, 0], sharex=a1)
    cb = fig.add_subplot(gs[1, 1])
    a1.plot(t, seg["raw"], color="0.25", lw=0.7)
    a1.set_ylabel("raw LFP (µV)", fontsize=8)
    a2.plot(t, seg["filt"], color="0.35", lw=1.2)
    a2.plot(t, seg["env"], color="0.6", lw=0.7, ls="--")
    a2.plot(t, -seg["env"], color="0.6", lw=0.7, ls="--")
    a2.axhline(0, color="0.85", lw=0.6)
    a2.set_ylabel(f"{band} band (µV)", fontsize=8)
    ph = seg["spike_phase_deg"] % 360
    if len(st):
        y = np.interp(st, t, seg["filt"])
        sc = a2.scatter(st, y, c=ph, cmap="twilight", vmin=0, vmax=360, s=34, edgecolor="k", lw=0.5, zorder=3)
        a3.vlines(st, 0, 1, color="k", lw=1)
        a1.vlines(st, a1.get_ylim()[0], a1.get_ylim()[0] + 0.12 * np.ptp(a1.get_ylim()), color="C3", lw=1)
        fig.colorbar(sc, cax=cb, label="spike phase (deg)")
        cb.tick_params(labelsize=7)
    else:
        cb.axis("off")
        a2.text(0.5, 0.92, "no spikes of this group in this stretch", transform=a2.transAxes, ha="center",
                color="0.4", fontsize=8)
    a3.set_yticks([])
    a3.set_ylabel("spikes", fontsize=8)
    a3.set_xlabel("time in the epoch (s)", fontsize=8)
    a1.tick_params(labelbottom=False)
    a2.tick_params(labelbottom=False)
    a1.set_title(f"{group} · LFP {source} · {band} · {label}, epoch {epoch} · {len(st)} spikes in "
                 f"{seg['dur_s']:.2f} s (epoch lasts {seg['epoch_end'] - seg['epoch_start']:.1f} s)", fontsize=9)

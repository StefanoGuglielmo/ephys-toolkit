from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage

from . import core, spikes as sa

DEFAULT_BIN_S = 0.1
DEFAULT_SMOOTH_S = 0.2
DEFAULT_MIN_RATE_HZ = 0.1
DEFAULT_VAR_TARGET = 0.80
DEFAULT_MIN_DIMS, DEFAULT_MAX_DIMS = 3, 10
DEFAULT_MIN_EPOCH_BINS = 20
DEFAULT_N_SHUFFLE = 200
DEFAULT_CV_BLOCK_S = 20.0
DEFAULT_CV_FOLDS = 5
DEFAULT_MAX_LAG_S = 2.0
BEHAVIOURS = ("speed", "x", "y", "hd")
WK_KEYS = ("mode", "interval", "time_ref", "scorer_path", "labels", "epoch_type", "window_s", "fps", "led_frame", "min_window_s", "block_s")


def _nan_smooth(v: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return v
    ok = np.isfinite(v)
    num = ndimage.gaussian_filter1d(np.where(ok, v, 0.0), sigma, mode="nearest")
    den = ndimage.gaussian_filter1d(ok.astype(float), sigma, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.3] = np.nan
    return out


def _bin_mean(t_s: np.ndarray, v: np.ndarray, bin_s: float, n_bins: int) -> np.ndarray:
    k = np.floor(t_s / bin_s).astype(np.int64)
    ok = np.isfinite(v) & (k >= 0) & (k < n_bins)
    s = np.bincount(k[ok], weights=v[ok], minlength=n_bins)
    c = np.bincount(k[ok], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


def _pr(ev: np.ndarray) -> float:
    ev = np.asarray(ev, float)
    ev = ev[ev > 0]
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if len(ev) else np.nan


def _circ_err(a_deg, b_deg):
    return np.abs((np.asarray(a_deg) - np.asarray(b_deg) + 180.0) % 360.0 - 180.0)


def _fold_ids(t_s: np.ndarray, block_s: float, n_folds: int) -> np.ndarray:
    return (np.floor(t_s / block_s).astype(np.int64)) % n_folds


def _ridge_cv(X, Y, fold, alpha=None, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    from sklearn.linear_model import Ridge, RidgeCV
    if alpha is None:
        m = RidgeCV(alphas=alphas).fit(X, Y)
        alpha = float(m.alpha_)
    P = np.full(Y.shape, np.nan)
    for f in np.unique(fold):
        te = fold == f
        if te.all() or not te.any():
            continue
        P[te] = np.asarray(Ridge(alpha=alpha).fit(X[~te], Y[~te]).predict(X[te])).reshape(te.sum(), -1)
    return P, alpha


def _r2(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 5:
        return np.nan
    ss = ((y[ok] - y[ok].mean()) ** 2).sum()
    return float(1 - ((y[ok] - p[ok]) ** 2).sum() / ss) if ss > 0 else np.nan


@dataclass
class TrajResult:
    recording: str
    bin_s: float
    units: list
    dropped: list
    t_s: np.ndarray
    Z: np.ndarray
    used: np.ndarray
    label: np.ndarray
    epoch: np.ndarray
    explained: np.ndarray
    loadings: pd.DataFrame
    k: int
    behaviour: dict
    epochs: pd.DataFrame
    dimensionality: pd.DataFrame
    geometry: pd.DataFrame
    separation: pd.DataFrame
    sep_null: dict
    overlap: pd.DataFrame
    aligned: dict
    pc_behaviour: pd.DataFrame
    decoding: pd.DataFrame
    decoding_null: dict
    decoding_pred: pd.DataFrame
    xcorr: pd.DataFrame
    params: dict = field(default_factory=dict)
    windows: pd.DataFrame = None
    sync: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    cycle: object = None


def run_trajectories(mouse_dir, src, groups: dict, track=None, *, merge_ms: float = sa.DEFAULT_MERGE_MS,
                     bin_s: float = DEFAULT_BIN_S, smooth_s: float = DEFAULT_SMOOTH_S, min_rate_hz: float = DEFAULT_MIN_RATE_HZ,
                     var_target: float = DEFAULT_VAR_TARGET, n_dims: int | None = None, min_epoch_bins: int = DEFAULT_MIN_EPOCH_BINS,
                     n_shuffle: int = DEFAULT_N_SHUFFLE, cv_block_s: float = DEFAULT_CV_BLOCK_S, cv_folds: int = DEFAULT_CV_FOLDS,
                     max_lag_s: float = DEFAULT_MAX_LAG_S, align: str = "start", pre_s: float = 2.0,
                     post_s: float = 8.0, seed: int = 0, log=print, cycles: bool = False, lfp_source: str = "",
                     cycle_band=(6.0, 10.0), n_stages: int = 5, n_phase: int = 24, stage_by: str = "auto", soft_norm_hz: float = 1.0,
                     min_cycles_stage: int = 30, **wk) -> TrajResult:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    windows, led_frame, qc, warns = core.build_windows(mouse_dir, src, log=log, **{k: wk[k] for k in WK_KEYS if k in wk})
    warns = list(warns)
    ok = windows[windows["status"] == "ok"]
    if ok.empty:
        raise ValueError("No usable window: " + str(windows["status"].value_counts().to_dict()))
    fs = float(src.fs)
    T = src.n_samples / fs
    n_bins = int(np.floor(T / bin_s))
    t_c = (np.arange(n_bins) + 0.5) * bin_s
    rng = np.random.default_rng(seed)

    times = sa.group_event_times(src, groups, merge_ms)
    names = list(groups)
    R = np.zeros((len(names), n_bins), np.float32)
    for i, g in enumerate(names):
        kk = np.floor(times[g] / fs / bin_s).astype(np.int64)
        kk = kk[(kk >= 0) & (kk < n_bins)]
        R[i] = np.bincount(kk, minlength=n_bins) / bin_s
    sig = smooth_s / bin_s
    Rs = np.sqrt(np.maximum(ndimage.gaussian_filter1d(R, sig, axis=1, mode="nearest") if sig > 0 else R, 0))

    label = np.full(n_bins, "", dtype=object)
    epoch = np.full(n_bins, -1, np.int64)
    ep_rows = []
    uid = 0
    for lab, d in ok.groupby("label", sort=True):
        for j, (a, b) in enumerate(zip(d["sample_start"].to_numpy(np.int64), d["sample_end"].to_numpy(np.int64)), 1):
            i0, i1 = int(np.ceil(a / fs / bin_s)), int(np.floor(b / fs / bin_s))
            i0, i1 = max(i0, 0), min(i1, n_bins)
            if i1 - i0 < 2:
                continue
            label[i0:i1] = lab
            epoch[i0:i1] = uid
            ep_rows.append({"uid": uid, "label": lab, "epoch": j, "start_s": i0 * bin_s, "end_s": i1 * bin_s, "n_bins": i1 - i0})
            uid += 1
    epochs = pd.DataFrame(ep_rows)
    used = epoch >= 0
    if used.sum() < 50:
        raise ValueError("Fewer than 50 analysed bins: use longer epochs or a larger bin.")
    mean_rate = R[:, used].mean(axis=1)
    keep = np.where(mean_rate >= min_rate_hz)[0]
    dropped = [names[i] for i in range(len(names)) if i not in set(keep)]
    if dropped:
        warns.append(f"{len(dropped)} units / groups left out (rate in the analysed bins < {min_rate_hz} Hz): {', '.join(dropped[:12])}"
                     + (" ..." if len(dropped) > 12 else ""))
    if len(keep) < 3:
        raise ValueError("At least 3 units / groups are needed for trajectories (single units recommended).")
    units = [names[i] for i in keep]
    X = Rs[keep]
    mu, sd = X[:, used].mean(axis=1, keepdims=True), X[:, used].std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    X = ((X - mu) / sd).T.astype(np.float64)

    from sklearn.decomposition import PCA
    ncomp = min(len(units), max(DEFAULT_MAX_DIMS, 10), int(used.sum()) - 1)
    pca = PCA(n_components=ncomp).fit(X[used])
    Z = pca.transform(X).astype(np.float32)
    ev = pca.explained_variance_ratio_
    k = n_dims or int(np.clip(np.searchsorted(np.cumsum(ev), var_target) + 1, DEFAULT_MIN_DIMS, DEFAULT_MAX_DIMS))
    k = int(min(k, ncomp))
    loadings = pd.DataFrame(pca.components_.T, index=units, columns=[f"PC{i + 1}" for i in range(ncomp)]).rename_axis("unit").reset_index()
    log(f"{len(units)} units, {int(used.sum())} analysed bins of {bin_s:g} s; PCA: {k} components = {100 * ev[:k].sum():.0f}% of the variance")

    beh = {}
    if track is not None:
        tt = track.t_s
        sg = smooth_s / bin_s
        beh["speed"] = _nan_smooth(_bin_mean(tt, track.speed_cm_s, bin_s, n_bins), sg)
        beh["x"] = _nan_smooth(_bin_mean(tt, track.x_cm, bin_s, n_bins), sg)
        beh["y"] = _nan_smooth(_bin_mean(tt, track.y_cm, bin_s, n_bins), sg)
        c = _nan_smooth(_bin_mean(tt, np.cos(np.radians(track.hd_deg)), bin_s, n_bins), sg)
        s_ = _nan_smooth(_bin_mean(tt, np.sin(np.radians(track.hd_deg)), bin_s, n_bins), sg)
        beh["hd"] = np.degrees(np.arctan2(s_, c)) % 360.0
        beh["hd"][~np.isfinite(c)] = np.nan
        beh["cos_hd"], beh["sin_hd"] = c, s_
        if track.t_range[0] is not None or track.t_range[1] is not None:
            warns.append("The tracking covers only the interval chosen on page 11: bins outside it have no behaviour.")

    labs = sorted(epochs["label"].unique())
    Zk = Z[:, :k].astype(np.float64)
    dt = bin_s

    dim_rows = []
    for lab in ["all"] + labs:
        m = used if lab == "all" else (label == lab)
        if m.sum() < max(3 * len(units), 30):
            dim_rows.append({"label": lab, "n_bins": int(m.sum()), "participation_ratio": np.nan, "dims_80pct": np.nan,
                             "var_pc1": np.nan, "var_first_k": np.nan})
            continue
        ev_l = np.linalg.eigvalsh(np.cov(X[m].T))[::-1]
        ev_l = np.maximum(ev_l, 0)
        ratio = ev_l / ev_l.sum()
        dim_rows.append({"label": lab, "n_bins": int(m.sum()), "participation_ratio": _pr(ev_l),
                         "dims_80pct": int(np.searchsorted(np.cumsum(ratio), var_target) + 1), "var_pc1": float(ratio[0]),
                         "var_first_k": float(ratio[:k].sum())})
    dimensionality = pd.DataFrame(dim_rows)

    geo = []
    tot_var = float(Zk[used].var(axis=0).sum())
    cent = {lab: Zk[label == lab].mean(axis=0) for lab in labs}
    for r in epochs.itertuples():
        if r.n_bins < min_epoch_bins:
            continue
        sl = slice(int(round(r.start_s / bin_s)), int(round(r.end_s / bin_s)))
        z = Zk[sl]
        dz = np.diff(z, axis=0)
        sp_ = np.linalg.norm(dz, axis=1) / dt
        zs = z[::max(1, len(z) // 400)]
        vs = np.gradient(zs, axis=0) / (dt * max(1, len(z) // 400))
        D2 = ((zs[:, None, :] - zs[None, :, :]) ** 2).sum(-1)
        V2 = ((vs[:, None, :] - vs[None, :, :]) ** 2).sum(-1)
        Q = (V2 / (D2 + 0.1 * tot_var)).max(axis=1)
        row = {"recording": src.mouse, "label": r.label, "epoch": r.epoch, "start_s": r.start_s, "end_s": r.end_s, "n_bins": r.n_bins,
               "neural_speed": float(sp_.mean()), "path_length_per_s": float(np.linalg.norm(dz, axis=1).sum() / (r.n_bins * dt)),
               "dispersion": float(np.sqrt(((z - z.mean(axis=0)) ** 2).sum(axis=1).mean())),
               "distance_to_label_centroid": float(np.linalg.norm(z.mean(axis=0) - cent[r.label])),
               "tangling": float(np.median(Q))}
        if "speed" in beh:
            row["running_speed_cm_s"] = float(np.nanmean(beh["speed"][sl])) if np.isfinite(beh["speed"][sl]).any() else np.nan
        geo.append(row)
    geometry = pd.DataFrame(geo)

    matched = used.copy()
    if "speed" in beh and len(labs) > 1:
        sp = beh["speed"]
        okb = used & np.isfinite(sp)
        qs = np.unique(np.nanquantile(sp[okb], np.linspace(0, 1, 6)))
        sbin = np.digitize(sp, qs[1:-1])
        keepm = np.zeros(n_bins, bool)
        for b in np.unique(sbin[okb]):
            cnt = {lab: int((okb & (sbin == b) & (label == lab)).sum()) for lab in labs}
            n_min = min(cnt.values())
            for lab in labs:
                ix = np.where(okb & (sbin == b) & (label == lab))[0]
                if n_min > 0 and len(ix):
                    keepm[rng.choice(ix, n_min, replace=False)] = True
        matched = keepm
    sep_rows, sep_null = [], {}

    eplab = epochs.set_index("uid")["label"]
    uids = eplab.index.to_numpy()

    def _epoch_sums(mask):
        S = np.zeros((len(uids), k))
        N = np.zeros(len(uids))
        for i, u in enumerate(uids):
            m = mask & (epoch == u)
            S[i], N[i] = Zk[m].sum(axis=0), m.sum()
        return S, N
    sums = {"raw": _epoch_sums(used), "matched": _epoch_sums(matched)}
    for i, a in enumerate(labs):
        for b in labs[i + 1:]:
            row = {"recording": src.mouse, "label_a": a, "label_b": b, "n_epochs_a": int((eplab == a).sum()), "n_epochs_b": int((eplab == b).sum())}
            nulls = {}
            for name, (S, N) in sums.items():
                ia, ib = np.where((eplab.to_numpy() == a))[0], np.where((eplab.to_numpy() == b))[0]
                if N[ia].sum() == 0 or N[ib].sum() == 0:
                    row[f"distance_{name}"], row[f"p_{name}"] = np.nan, np.nan
                    continue
                obs = float(np.linalg.norm(S[ia].sum(0) / N[ia].sum() - S[ib].sum(0) / N[ib].sum()))
                pool = np.r_[ia, ib]
                nl = np.zeros(n_shuffle)
                for s_ in range(n_shuffle):
                    perm = rng.permutation(pool)
                    pa, pb = perm[:len(ia)], perm[len(ia):]
                    if N[pa].sum() == 0 or N[pb].sum() == 0:
                        nl[s_] = np.nan
                        continue
                    nl[s_] = np.linalg.norm(S[pa].sum(0) / N[pa].sum() - S[pb].sum(0) / N[pb].sum())
                nulls[name] = nl
                row[f"distance_{name}"] = obs
                row[f"null_mean_{name}"] = float(np.nanmean(nl))
                row[f"null_95_{name}"] = float(np.nanpercentile(nl, 95))
                row[f"p_{name}"] = (1 + float((nl >= obs).sum())) / (1 + np.isfinite(nl).sum())
            row["bins_kept_speed_matched"] = int(matched.sum())
            sep_rows.append(row)
            sep_null[(a, b)] = nulls
    separation = pd.DataFrame(sep_rows)
    for r in separation.itertuples():
        na, nb = r.n_epochs_a, r.n_epochs_b
        from math import comb
        if comb(na + nb, na) < 20:
            warns.append(f"{r.label_a} vs {r.label_b}: only {na} and {nb} epochs, the epoch-label permutation cannot give p < {1 / comb(na + nb, na):.2f}.")

    ov_rows = []
    C_all = np.cov(X[used].T)
    wv, U_all = np.linalg.eigh(C_all)
    sqrtC = U_all @ np.diag(np.sqrt(np.maximum(wv, 0))) @ U_all.T
    for a in labs:
        for b in labs:
            if a == b:
                continue
            Xa, Xb = X[label == a], X[label == b]
            if len(Xa) < 3 * k or len(Xb) < 3 * k:
                continue
            Ca, Cb = np.cov(Xa.T), np.cov(Xb.T)
            Ua = np.linalg.eigh(Ca)[1][:, ::-1][:, :k]
            Ub = np.linalg.eigh(Cb)[1][:, ::-1][:, :k]
            own_b = np.trace(Ub.T @ Cb @ Ub)
            ai = float(np.trace(Ua.T @ Cb @ Ua) / own_b)
            cosang = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
            nl = np.zeros(n_shuffle)
            for s_ in range(n_shuffle):
                Q, _ = np.linalg.qr(sqrtC @ rng.standard_normal((len(units), k)))
                nl[s_] = np.trace(Q.T @ Cb @ Q) / own_b
            ov_rows.append({"recording": src.mouse, "subspace_of": a, "variance_of": b, "k": k, "alignment_index": ai,
                            "null_mean": float(nl.mean()), "null_95": float(np.percentile(nl, 95)),
                            "p_above_random": (1 + float((nl >= ai).sum())) / (1 + n_shuffle),
                            "mean_cos_principal_angles": float(cosang.mean()), "smallest_cos": float(cosang.min())})
    overlap = pd.DataFrame(ov_rows)

    aligned = {"t": None, "lab": {}, "dist": {}, "align": align}
    if wk.get("mode") == "epochs" and len(epochs):
        nb_pre, nb_post = int(round(pre_s / bin_s)), int(round(post_s / bin_s))
        tt_al = np.arange(-nb_pre, nb_post) * bin_s
        al = {}
        for lab in labs:
            rows_ = []
            for r in epochs[epochs["label"] == lab].itertuples():
                a0 = {"start": r.start_s, "end": r.end_s, "center": (r.start_s + r.end_s) / 2}[align]
                i0 = int(round(a0 / bin_s))
                idx = np.arange(i0 - nb_pre, i0 + nb_post)
                z = np.full((len(idx), k), np.nan)
                v = (idx >= 0) & (idx < n_bins)
                z[v] = Zk[idx[v]]
                rows_.append(z)
            if rows_:
                al[lab] = np.stack(rows_)
        aligned["t"], aligned["lab"] = tt_al, al
        for i, a in enumerate(sorted(al)):
            for b in sorted(al)[i + 1:]:
                A_, B_ = al[a], al[b]
                obs = np.linalg.norm(np.nanmean(A_, axis=0) - np.nanmean(B_, axis=0), axis=1)
                pool = np.concatenate([A_, B_])
                nl = np.zeros((min(n_shuffle, 200), len(tt_al)))
                for s_ in range(len(nl)):
                    perm = rng.permutation(len(pool))
                    nl[s_] = np.linalg.norm(np.nanmean(pool[perm[:len(A_)]], axis=0) - np.nanmean(pool[perm[len(A_):]], axis=0), axis=1)
                aligned["dist"][(a, b)] = (tt_al, obs, np.nanpercentile(nl, 95, axis=0), np.nanmean(nl, axis=0))

    pcb_rows, dec_rows, dec_null, xc_rows = [], [], {}, []
    dec_pred = pd.DataFrame()
    if beh:

        for lab in labs:
            m = label == lab
            for j in range(min(ncomp, 8)):
                for name in ("speed", "x", "y", "cos_hd", "sin_hd"):
                    v = beh[name]
                    g = m & np.isfinite(v)
                    if g.sum() > 20 and np.nanstd(v[g]) > 0:
                        pcb_rows.append({"recording": src.mouse, "label": lab, "component": f"PC{j + 1}", "behaviour": name,
                                         "r": float(np.corrcoef(Z[g, j], v[g])[0, 1]), "n_bins": int(g.sum())})

        okb = used & np.isfinite(beh["speed"]) & np.isfinite(beh["x"]) & np.isfinite(beh["y"]) & np.isfinite(beh["cos_hd"])
        idx = np.where(okb)[0]
        if len(idx) >= 200:
            fold = _fold_ids(t_c[idx], cv_block_s, cv_folds)
            feats = {f"latent_{k}pc": Zk[idx], "all_units": X[idx]}
            targets = {"speed": beh["speed"][idx][:, None], "x": beh["x"][idx][:, None], "y": beh["y"][idx][:, None],
                       "hd": np.c_[beh["cos_hd"][idx], beh["sin_hd"][idx]]}
            lab_i = label[idx]
            pred_cols = {}
            for fname, F in feats.items():
                Fz = (F - F.mean(0)) / np.where(F.std(0) > 0, F.std(0), 1)
                for bname, Y in targets.items():
                    Yz = (Y - Y.mean(0)) / np.where(Y.std(0) > 0, Y.std(0), 1)
                    P, alpha = _ridge_cv(Fz, Yz, fold)
                    Pb = P * np.where(Y.std(0) > 0, Y.std(0), 1) + Y.mean(0)

                    def score(Pm, Ym, mask):
                        if bname == "hd":
                            ang_t = np.degrees(np.arctan2(Ym[mask, 1], Ym[mask, 0])) % 360
                            ang_p = np.degrees(np.arctan2(Pm[mask, 1], Pm[mask, 0])) % 360
                            return float(np.nanmedian(_circ_err(ang_t, ang_p))), float(np.nanmean([_r2(Ym[mask, 0], Pm[mask, 0]), _r2(Ym[mask, 1], Pm[mask, 1])]))
                        return np.nan, _r2(Ym[mask, 0], Pm[mask, 0])
                    allm = np.ones(len(idx), bool)
                    err, r2 = score(Pb, Y, allm)

                    nl = np.zeros(max(n_shuffle // 2, 20))
                    for s_ in range(len(nl)):
                        sh = int(rng.integers(max(len(idx) // 10, 1), len(idx) - max(len(idx) // 10, 1)))
                        Ys = np.roll(Yz, sh, axis=0)
                        Ps, _ = _ridge_cv(Fz, Ys, fold, alpha=alpha)
                        Psb = Ps * np.where(Y.std(0) > 0, Y.std(0), 1) + Y.mean(0)
                        Ysb = Ys * np.where(Y.std(0) > 0, Y.std(0), 1) + Y.mean(0)
                        e_, r_ = score(Psb, Ysb, allm)
                        nl[s_] = -e_ if bname == "hd" else r_
                    dec_null[(bname, fname)] = nl
                    obs = -err if bname == "hd" else r2
                    for lab in ["all"] + labs:
                        mk = allm if lab == "all" else (lab_i == lab)
                        if mk.sum() < 30:
                            continue
                        e_l, r_l = score(Pb, Y, mk)
                        row = {"recording": src.mouse, "behaviour": bname, "features": fname, "label": lab, "n_bins": int(mk.sum()),
                               "r2": r_l, "hd_median_error_deg": e_l, "ridge_alpha": alpha}
                        if lab == "all":
                            row["null_mean"] = float(np.nanmean(nl))
                            row["null_95"] = float(np.nanpercentile(nl, 95))
                            row["p_shift"] = (1 + float((nl >= obs).sum())) / (1 + len(nl))
                        dec_rows.append(row)
                    if fname.startswith("latent"):
                        if bname == "hd":
                            pred_cols["pred_hd_deg"] = np.degrees(np.arctan2(Pb[:, 1], Pb[:, 0])) % 360
                        else:
                            pred_cols[f"pred_{bname}"] = Pb[:, 0]
            dec_pred = pd.DataFrame({"t_s": t_c[idx], "label": lab_i, **{f"true_{b}": beh[b][idx] for b in BEHAVIOURS}, **pred_cols})
        else:
            warns.append("Too little analysed time with valid behaviour for decoding (need >= 200 bins).")

        nsp = np.full(n_bins, np.nan)
        dZ = np.linalg.norm(np.diff(Zk, axis=0), axis=1) / dt
        nsp[1:] = dZ
        same_prev = np.r_[False, (epoch[1:] == epoch[:-1]) & (epoch[1:] >= 0)]
        nsp[~same_prev] = np.nan
        nl_max = int(round(max_lag_s / bin_s))
        lags = np.arange(-nl_max, nl_max + 1)
        bsp = beh["speed"]

        def _xc(bv, mask_lab):
            out = np.full(len(lags), np.nan)
            for ii, L in enumerate(lags):
                i0 = np.arange(n_bins)
                i1 = i0 + L
                g = (i1 >= 0) & (i1 < n_bins)
                i0, i1 = i0[g], i1[g]
                m = mask_lab[i0] & (epoch[i0] == epoch[i1]) & np.isfinite(nsp[i0]) & np.isfinite(bv[i1])
                if m.sum() > 30:
                    a_, b_ = nsp[i0[m]], bv[i1[m]]
                    if a_.std() > 0 and b_.std() > 0:
                        out[ii] = np.corrcoef(a_, b_)[0, 1]
            return out
        for lab in labs:
            ml = label == lab
            obs = _xc(bsp, ml)
            nl = []
            for s_ in range(min(n_shuffle // 2, 60)):
                sh = int(rng.integers(int(30 / bin_s), max(int(30 / bin_s) + 1, n_bins - int(30 / bin_s))))
                nl.append(_xc(np.roll(bsp, sh), ml))
            nl = np.abs(np.array(nl)) if nl else np.full((1, len(lags)), np.nan)
            for ii, L in enumerate(lags):
                xc_rows.append({"recording": src.mouse, "label": lab, "lag_s": L * bin_s, "r": obs[ii],
                                "null_abs_95": float(np.nanpercentile(nl[:, ii], 95))})
    cyc = None
    if cycles:
        try:
            cyc = run_cycles(mouse_dir, src, times, units, ok, track, lfp_source=lfp_source, band=cycle_band, n_stages=n_stages,
                             n_phase=n_phase, stage_by=stage_by, soft_norm_hz=soft_norm_hz, min_cycles=min_cycles_stage,
                             mode=wk.get("mode", "whole"), log=log)
            warns += cyc.warnings
        except Exception as e:
            warns.append(f"Cycle trajectories failed: {e}")
            log("WARNING: " + warns[-1])
    pc_behaviour = pd.DataFrame(pcb_rows)
    decoding = pd.DataFrame(dec_rows)
    xcorr = pd.DataFrame(xc_rows)
    for w in warns:
        log("WARNING: " + w)
    params = {"units": units, "dropped_units": dropped, "bin_s": bin_s, "smooth_s": smooth_s, "min_rate_hz": min_rate_hz,
              "var_target": var_target, "n_components_geometry": k, "explained_variance_first_k": float(ev[:k].sum()),
              "cycles": cycles, "lfp_source": lfp_source, "cycle_band": list(cycle_band), "n_stages": n_stages,
              "n_phase": n_phase, "stage_by": stage_by, "soft_norm_hz": soft_norm_hz, "min_epoch_bins": min_epoch_bins,
              "n_shuffle": n_shuffle, "cv_block_s": cv_block_s, "cv_folds": cv_folds,
              "max_lag_s": max_lag_s, "align": align, "pre_s": pre_s, "post_s": post_s, "seed": seed, "behaviour": bool(beh),
              "preprocessing": "counts -> gaussian smoothing -> sqrt -> z-score per unit -> PCA on the analysed bins",
              **{kk: wk.get(kk) for kk in WK_KEYS if kk in wk}}
    return TrajResult(recording=src.mouse, bin_s=bin_s, units=units, dropped=dropped, t_s=t_c, Z=Z, used=used, label=label, epoch=epoch,
                      explained=ev, loadings=loadings, k=k, behaviour=beh, epochs=epochs, dimensionality=dimensionality,
                      geometry=geometry, separation=separation, sep_null=sep_null, overlap=overlap, aligned=aligned,
                      pc_behaviour=pc_behaviour, decoding=decoding, decoding_null=dec_null, decoding_pred=dec_pred, xcorr=xcorr,
                      params=params, windows=windows, sync=qc, warnings=warns, cycle=cyc)


def bins_table(res: TrajResult, max_comp: int = 10) -> pd.DataFrame:
    m = res.used
    d = pd.DataFrame({"recording": res.recording, "t_s": res.t_s[m], "label": res.label[m], "epoch_uid": res.epoch[m]})
    for j in range(min(res.Z.shape[1], max_comp)):
        d[f"PC{j + 1}"] = res.Z[m, j]
    for name in ("speed", "x", "y", "hd"):
        if name in res.behaviour:
            d[name] = res.behaviour[name][m]
    return d


def aligned_table(res: TrajResult) -> pd.DataFrame:
    a = res.aligned
    if a["t"] is None:
        return pd.DataFrame()
    rows = []
    for lab, A in a["lab"].items():
        mean = np.nanmean(A, axis=0)
        n = np.isfinite(A[:, :, 0]).sum(axis=0)
        sem = np.nanstd(A, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))[:, None]
        for j in range(A.shape[2]):
            rows.append(pd.DataFrame({"label": lab, "component": f"PC{j + 1}", "time_s": a["t"], "mean": mean[:, j], "sem": sem[:, j],
                                      "n_epochs": n}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out


def _colors(labs):
    import matplotlib
    c = matplotlib.colormaps["tab10"].colors
    return {l: c[i % 10] for i, l in enumerate(labs)}


def _empty(fig, msg):
    fig.clear()
    ax = fig.subplots()
    ax.text(0.5, 0.5, msg, ha="center", va="center", color="0.4", fontsize=10)
    ax.axis("off")


def plot_space(fig, res: TrajResult, color_by="label"):
    from matplotlib.lines import Line2D
    fig.clear()
    fig.set_size_inches(13, 4.6)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 0.9], wspace=0.28)
    a2 = fig.add_subplot(gs[0, 0])
    a3 = fig.add_subplot(gs[0, 1], projection="3d")
    a4 = fig.add_subplot(gs[0, 2])
    labs = sorted(res.epochs["label"].unique())
    cm = _colors(labs)
    Z = res.Z
    n3 = Z.shape[1] >= 3
    if color_by == "label" or (color_by != "time" and color_by not in res.behaviour):
        for r in res.epochs.itertuples():
            sl = slice(int(round(r.start_s / res.bin_s)), int(round(r.end_s / res.bin_s)))
            z = Z[sl]
            a2.plot(z[:, 0], z[:, 1], color=cm[r.label], lw=0.5, alpha=0.55)
            a2.plot(z[0, 0], z[0, 1], "o", ms=3, color=cm[r.label])
            if n3:
                a3.plot(z[:, 0], z[:, 1], z[:, 2], color=cm[r.label], lw=0.5, alpha=0.55)
        a2.legend([Line2D([], [], color=cm[l]) for l in labs], labs, fontsize=7, frameon=False)
        ttl = "each line = one epoch (dot = start)"
    else:
        m = res.used
        v = res.t_s[m] if color_by == "time" else res.behaviour[color_by][m]
        ok = np.isfinite(v)
        cmap = "twilight" if color_by == "hd" else "viridis"
        vmin, vmax = (0, 360) if color_by == "hd" else (np.nanpercentile(v[ok], 1), np.nanpercentile(v[ok], 99)) if ok.any() else (0, 1)
        sc = a2.scatter(Z[m, 0][ok], Z[m, 1][ok], c=v[ok], s=3, cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
        if n3:
            a3.scatter(Z[m, 0][ok], Z[m, 1][ok], Z[m, 2][ok], c=v[ok], s=2, cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
        cb = fig.colorbar(sc, ax=a2, shrink=0.8, pad=0.02)
        cb.set_label({"speed": "speed (cm/s)", "x": "x (cm)", "y": "y (cm)", "hd": "head direction (deg)", "time": "time (s)"}[color_by], fontsize=7)
        ttl = f"every analysed bin coloured by {color_by}"
    a2.set_xlabel("PC1", fontsize=8)
    a2.set_ylabel("PC2", fontsize=8)
    a2.set_title(ttl, fontsize=8)
    a2.tick_params(labelsize=7)
    a3.set_xlabel("PC1", fontsize=7)
    a3.set_ylabel("PC2", fontsize=7)
    if n3:
        a3.set_zlabel("PC3", fontsize=7)
    a3.tick_params(labelsize=6)
    a3.set_title("PC1-3", fontsize=8)
    ev = res.explained
    a4.bar(np.arange(1, len(ev) + 1), 100 * ev, color="0.6")
    a4.plot(np.arange(1, len(ev) + 1), 100 * np.cumsum(ev), "k.-", lw=0.8)
    a4.axvline(res.k + 0.5, color="r", lw=0.8, ls="--")
    a4.set_xlabel("component", fontsize=8)
    a4.set_ylabel("variance explained (%)", fontsize=8)
    d = res.dimensionality
    txt = "\n".join(f"{r.label}: PR = {r.participation_ratio:.1f}, 80% in {int(r.dims_80pct) if np.isfinite(r.dims_80pct) else '?'} dims"
                    for r in d.itertuples() if np.isfinite(r.participation_ratio))
    a4.text(0.97, 0.55, txt, transform=a4.transAxes, ha="right", va="top", fontsize=6.5)
    a4.set_title(f"{len(res.units)} units, red = {res.k} components used", fontsize=8)
    a4.tick_params(labelsize=7)
    fig.suptitle(f"Neural trajectories - {res.recording}", fontsize=9)


def plot_aligned(fig, res: TrajResult):
    a = res.aligned
    if a["t"] is None or not a["lab"]:
        return _empty(fig, "aligned trajectories need 'behaviour epochs' on page 3")
    labs = sorted(a["lab"])
    cm = _colors(labs)
    fig.clear()
    fig.set_size_inches(13, 7)
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)
    t = a["t"]
    for j in range(min(3, res.k)):
        ax = fig.add_subplot(gs[0, j])
        for lab in labs:
            A = a["lab"][lab][:, :, j]
            n = np.isfinite(A).sum(axis=0)
            m = np.nanmean(A, axis=0)
            se = np.nanstd(A, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
            ax.plot(t, m, color=cm[lab], label=f"{lab} (n={A.shape[0]})")
            ax.fill_between(t, m - se, m + se, color=cm[lab], alpha=0.25, lw=0)
        ax.axvline(0, color="0.5", lw=0.7)
        ax.set_title(f"PC{j + 1}", fontsize=8)
        ax.set_xlabel("time from " + a["align"] + " (s)", fontsize=7)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=6, frameon=False)
    ax = fig.add_subplot(gs[1, 0])
    for lab in labs:
        m = np.nanmean(a["lab"][lab], axis=0)
        ax.plot(m[:, 0], m[:, 1], color=cm[lab], lw=1)
        step = max(1, int(round(1.0 / res.bin_s)))
        ax.plot(m[::step, 0], m[::step, 1], ".", color=cm[lab], ms=4)
        i0 = int(np.argmin(np.abs(t)))
        ax.plot(m[i0, 0], m[i0, 1], "o", ms=8, mfc="none", color=cm[lab])
    ax.set_xlabel("PC1", fontsize=8)
    ax.set_ylabel("PC2", fontsize=8)
    ax.set_title("mean path (dot per second, circle = time 0)", fontsize=8)
    ax.tick_params(labelsize=7)
    pairs = list(a["dist"])[:2]
    for i, p in enumerate(pairs):
        ax = fig.add_subplot(gs[1, 1 + i])
        tt, obs, n95, nm = a["dist"][p]
        ax.fill_between(tt, 0, n95, color="0.85", label="shuffled labels (95th pct)")
        ax.plot(tt, obs, color="C3", label="observed")
        ax.axvline(0, color="0.5", lw=0.7)
        ax.set_title(f"distance {p[0]} vs {p[1]}", fontsize=8)
        ax.set_xlabel("time (s)", fontsize=7)
        ax.set_ylabel("distance (PC units)", fontsize=7)
        ax.legend(fontsize=6, frameon=False)
        ax.tick_params(labelsize=7)
    fig.suptitle("Trajectories around the epochs", fontsize=9)


def plot_geometry(fig, res: TrajResult):
    g = res.geometry
    if g.empty:
        return _empty(fig, "no epoch long enough (min bins)")
    labs = sorted(g["label"].unique())
    cm = _colors(labs)
    fig.clear()
    fig.set_size_inches(13, 7)
    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.4)
    metrics = [("neural_speed", "neural speed (PC units / s)"), ("path_length_per_s", "path length / s"),
               ("dispersion", "dispersion (RMS distance from epoch mean)"), ("tangling", "tangling (median Q)")]
    rng = np.random.default_rng(0)
    for i, (col, ttl) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, i])
        for j, lab in enumerate(labs):
            v = g.loc[g["label"] == lab, col].dropna().to_numpy(float)
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=cm[lab], alpha=0.7, lw=0)
            if len(v):
                ax.errorbar([j], [v.mean()], yerr=[v.std(ddof=1) / np.sqrt(len(v))] if len(v) > 1 else None, color="k", marker="_", ms=14, mew=2, capsize=4)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, fontsize=7, rotation=15)
        ax.set_title(ttl, fontsize=8)
        ax.tick_params(labelsize=7)
    s = res.separation
    ax = fig.add_subplot(gs[1, 0:2])
    if len(s):
        x = 0
        ticks, tl = [], []
        for r in s.itertuples():
            for name, col in (("raw", "C0"), ("matched", "C1")):
                d_ = getattr(r, f"distance_{name}", np.nan)
                if not np.isfinite(d_):
                    continue
                nl = res.sep_null[(r.label_a, r.label_b)].get(name)
                if nl is not None:
                    ax.violinplot([nl[np.isfinite(nl)]], positions=[x], showextrema=False, widths=0.7)
                ax.plot([x - 0.3, x + 0.3], [d_, d_], color="r", lw=2)
                p = getattr(r, f"p_{name}")
                ax.text(x, d_, f" p={p:.3f}", fontsize=6.5, va="bottom")
                ticks.append(x)
                tl.append(f"{r.label_a} vs {r.label_b}\n{'all bins' if name == 'raw' else 'speed-matched'}")
                x += 1
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=6.5)
    ax.set_ylabel("distance between centroids", fontsize=8)
    ax.set_title("label separation (red = observed, violin = shuffled epoch labels)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 2:])
    o = res.overlap
    if len(o):
        x = np.arange(len(o))
        ax.bar(x, o["alignment_index"], color="0.6")
        ax.scatter(x, o["null_95"], marker="_", s=300, color="k", label="random subspace, 95th pct")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.subspace_of} -> {r.variance_of}" for r in o.itertuples()], fontsize=7, rotation=15)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6, frameon=False)
    ax.set_ylabel("alignment index", fontsize=8)
    ax.set_title("subspace overlap: variance of the 2nd label captured by the 1st label's subspace (1 = same dimensions)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    fig.suptitle("Geometry of the trajectories", fontsize=9)


def plot_behaviour(fig, res: TrajResult):
    if not res.behaviour:
        return _empty(fig, "needs the tracking (page 11)")
    fig.clear()
    fig.set_size_inches(14, 8)
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.35)
    labs = sorted(res.epochs["label"].unique())
    cm = _colors(labs)
    ax = fig.add_subplot(gs[0, 0])
    pc = res.pc_behaviour
    if len(pc):
        names = ["speed", "x", "y", "cos_hd", "sin_hd"]
        comps = sorted(pc["component"].unique(), key=lambda s: int(s[2:]))
        w = 0.8 / max(len(labs), 1)
        M = np.full((len(comps), len(names) * len(labs)), np.nan)
        for li, lab in enumerate(labs):
            for bi, b in enumerate(names):
                for ci, c in enumerate(comps):
                    v = pc[(pc["label"] == lab) & (pc["behaviour"] == b) & (pc["component"] == c)]["r"]
                    if len(v):
                        M[ci, bi * len(labs) + li] = v.iloc[0]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels(comps, fontsize=7)
        ax.set_xticks(np.arange(len(names)) * len(labs) + (len(labs) - 1) / 2)
        ax.set_xticklabels(names, fontsize=7)
        for bi in range(1, len(names)):
            ax.axvline(bi * len(labs) - 0.5, color="w", lw=2)
        fig.colorbar(im, ax=ax, shrink=0.8).set_label("r", fontsize=7)
        ax.set_title("component vs behaviour (columns inside a block = labels: " + ", ".join(labs) + ")", fontsize=7)
    d = res.decoding
    ax = fig.add_subplot(gs[0, 1])
    if len(d):
        da = d[d["label"] == "all"]
        fk = [f for f in da["features"].unique()]
        for bi, b in enumerate(BEHAVIOURS):
            for fi, f in enumerate(fk):
                r = da[(da["behaviour"] == b) & (da["features"] == f)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = bi + (fi - 0.5) * 0.35
                ax.bar(x, r["r2"], width=0.32, color=f"C{fi}", label=f if bi == 0 else None)
                if np.isfinite(r.get("null_95", np.nan)) and b != "hd":
                    ax.plot([x - 0.16, x + 0.16], [r["null_95"]] * 2, color="0.4", lw=1.5)
                ax.text(x, max(r["r2"], 0), f"p={r['p_shift']:.2f}" if np.isfinite(r.get("p_shift", np.nan)) else "", fontsize=5.5, ha="center", va="bottom")
        ax.set_xticks(range(len(BEHAVIOURS)))
        ax.set_xticklabels(BEHAVIOURS, fontsize=8)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.legend(fontsize=6, frameon=False)
        ax.set_ylabel("cross-validated R2", fontsize=8)
        ax.set_title("decoding behaviour (grey tick = shifted-behaviour 95th pct)", fontsize=8)
        ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[0, 2])
    if len(d):
        dl = d[(d["label"] != "all") & d["features"].str.startswith("latent")]
        w = 0.8 / max(len(labs), 1)
        for li, lab in enumerate(labs):
            vals = [dl[(dl["label"] == lab) & (dl["behaviour"] == b)]["r2"].mean() for b in BEHAVIOURS]
            ax.bar(np.arange(len(BEHAVIOURS)) + (li - (len(labs) - 1) / 2) * w, vals, width=w * 0.95, color=cm[lab], label=lab)
        ax.set_xticks(range(len(BEHAVIOURS)))
        ax.set_xticklabels(BEHAVIOURS, fontsize=8)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.legend(fontsize=6, frameon=False)
        ax.set_ylabel("R2 (held-out bins of the label)", fontsize=8)
        ax.set_title("is behaviour coded equally well in every label?", fontsize=8)
        ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 0])
    xc = res.xcorr
    if len(xc):
        for lab in labs:
            q = xc[xc["label"] == lab]
            ax.plot(q["lag_s"], q["r"], color=cm[lab], label=lab)
            ax.fill_between(q["lag_s"], -q["null_abs_95"], q["null_abs_95"], color=cm[lab], alpha=0.12, lw=0)
        ax.axvline(0, color="0.5", lw=0.7)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.legend(fontsize=6, frameon=False)
        ax.set_xlabel("lag of behaviour relative to neural speed (s)", fontsize=7)
        ax.set_ylabel("correlation", fontsize=8)
        ax.set_title("neural speed vs running speed (band = shifted-behaviour null)", fontsize=8)
        ax.tick_params(labelsize=7)
    p = res.decoding_pred
    if len(p):
        t0 = p["t_s"].iloc[0]
        seg = p[(p["t_s"] >= t0) & (p["t_s"] < t0 + 120)]
        ax = fig.add_subplot(gs[1, 1])
        ax.plot(seg["t_s"], seg["true_speed"], color="k", lw=0.8, label="measured")
        ax.plot(seg["t_s"], seg["pred_speed"], color="C0", lw=0.8, label="held-out prediction")
        ax.set_xlabel("time (s)", fontsize=7)
        ax.set_ylabel("speed (cm/s)", fontsize=8)
        ax.legend(fontsize=6, frameon=False)
        ax.tick_params(labelsize=7)
        ax.set_title("speed predicted from the trajectory (first 120 s)", fontsize=8)
        ax = fig.add_subplot(gs[1, 2])
        ax.plot(seg["t_s"], seg["true_hd"], ".", color="k", ms=2, label="measured")
        ax.plot(seg["t_s"], seg["pred_hd_deg"], ".", color="C0", ms=2, label="held-out prediction")
        ax.set_ylim(0, 360)
        ax.set_xlabel("time (s)", fontsize=7)
        ax.set_ylabel("head direction (deg)", fontsize=8)
        ax.legend(fontsize=6, frameon=False, markerscale=3)
        ax.tick_params(labelsize=7)
        ax.set_title("head direction predicted from the trajectory", fontsize=8)
    fig.suptitle("Neural trajectory and behaviour", fontsize=9)


@dataclass
class CycleResult:
    source: str
    band: tuple
    stage_by: str
    n_phase: int
    units: list
    labels: list
    n_stages: int
    n_pcs: int
    explained: np.ndarray
    pcs: np.ndarray
    counts: pd.DataFrame
    rates: dict
    proj: dict
    cyc_proj: dict
    cyc_var: dict
    stage_metrics: pd.DataFrame
    overlap: pd.DataFrame
    distance: pd.DataFrame
    label_distance: pd.DataFrame
    params: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _circ_smooth(a, sigma):
    return ndimage.gaussian_filter1d(a, sigma, axis=-1, mode="wrap") if sigma > 0 else a


def _pca_cov(M):
    Mc = M - M.mean(axis=1, keepdims=True)
    C = Mc @ Mc.T / max(M.shape[1] - 1, 1)
    w, V = np.linalg.eigh(C)
    return w[::-1], V[:, ::-1]


def _overlap(Ma, Mb, k):
    _, Va = _pca_cov(Ma)
    _, Vb = _pca_cov(Mb)
    Mbc = Mb - Mb.mean(axis=1, keepdims=True)
    Cb = Mbc @ Mbc.T / max(Mb.shape[1] - 1, 1)
    own = np.trace(Vb[:, :k].T @ Cb @ Vb[:, :k])
    return float(np.trace(Va[:, :k].T @ Cb @ Va[:, :k]) / own) if own > 0 else np.nan


def _rms(A, B, nu, nph):
    return float(np.sqrt(((A - B) ** 2).sum() / (nu * nph)))


def _tangling_divergence(X, dt, nph, kmax):
    P = len(X)
    S = P // nph
    idx = np.arange(P).reshape(S, nph)
    nxt = lambda dlt: idx[:, (np.arange(nph) + dlt) % nph].ravel()
    dX = (X[nxt(1)] - X[idx[:, (np.arange(nph) - 1) % nph].ravel()]) / (2 * dt)
    tot = float(X.var(axis=0).sum())
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    V2 = ((dX[:, None, :] - dX[None, :, :]) ** 2).sum(-1)
    Q = (V2 / (D2 + 0.1 * tot)).max(axis=1)
    alpha = 0.01 * tot
    den = D2 + alpha
    Dv = np.zeros(P)
    off = ~np.eye(P, dtype=bool)
    for dlt in range(1, kmax + 1):
        n_ = nxt(dlt)
        r = D2[np.ix_(n_, n_)] / den
        Dv = np.maximum(Dv, np.where(off, r, 0).max(axis=1))
    return Q.reshape(S, nph), Dv.reshape(S, nph)


def run_cycles(mouse_dir, src, times, units, ok_windows, track, *, lfp_source="", band=(6.0, 10.0), n_stages=5, n_phase=24,
               stage_by="auto", soft_norm_hz=1.0, min_cycles=30, n_pcs=12, smooth_bins=1.0, mode="whole", log=print) -> CycleResult:
    from . import phase as pl
    warns = []
    data, fs_l, channels, regions, meta = core.load_lfp_traces(mouse_dir)
    tok = [t for t in core.parse_tokens(lfp_source)][:1]
    srcs = core.build_lfp_sources(data, channels, regions, tok)
    del data
    sname, (tr_, _) = next(iter(srcs.items()))
    x = pl.notch_filter(tr_, fs_l, 50.0)
    u, _ = pl.bandpass_phase(x, fs_l, band[0], band[1], 4)
    ph = np.angle(u)
    nL = len(ph)
    wrap = np.where(np.diff(ph) < -np.pi)[0] + 1
    starts, ends = wrap[:-1], wrap[1:]
    dur = (ends - starts) / fs_l
    okc = (dur >= 1.0 / (1.5 * band[1])) & (dur <= 1.5 / band[0])
    starts, ends, dur = starts[okc], ends[okc], dur[okc]
    tmid = (starts + ends) / 2 / fs_l
    sel_lab = np.full(len(starts), "", dtype=object)
    sel_frac = np.full(len(starts), np.nan)
    for r in ok_windows.itertuples():
        a, b = r.sample_start / src.fs, r.sample_end / src.fs
        m = (starts / fs_l >= a) & (ends / fs_l <= b)
        sel_lab[m] = r.label
        sel_frac[m] = ((starts[m] / fs_l - a) / max(b - a, 1e-9))
    keep = sel_lab != ""
    starts, ends, dur, tmid, sel_lab, sel_frac = starts[keep], ends[keep], dur[keep], tmid[keep], sel_lab[keep], sel_frac[keep]
    ncyc = len(starts)
    if ncyc < n_stages * min_cycles:
        raise ValueError(f"Only {ncyc} {sname} cycles of {band[0]:g}-{band[1]:g} Hz inside the windows (need {n_stages * min_cycles}).")
    labs = sorted(set(sel_lab))

    cyc_of = np.full(nL, -1, np.int64)
    for i, (a, b) in enumerate(zip(starts, ends)):
        cyc_of[a:b] = i
    pbin = np.minimum(((ph + np.pi) / (2 * np.pi) * n_phase).astype(np.int64), n_phase - 1)
    v = cyc_of >= 0
    occ = np.bincount(cyc_of[v] * n_phase + pbin[v], minlength=ncyc * n_phase).reshape(ncyc, n_phase) / fs_l
    nu = len(units)
    spk = np.zeros((ncyc, n_phase, nu), np.float32)
    for j, g in enumerate(units):
        i_l = np.round(times[g] / src.fs * fs_l).astype(np.int64)
        i_l = i_l[(i_l >= 0) & (i_l < nL)]
        c = cyc_of[i_l]
        m = c >= 0
        spk[:, :, j] = np.bincount(c[m] * n_phase + pbin[i_l[m]], minlength=ncyc * n_phase).reshape(ncyc, n_phase)

    spd = np.full(ncyc, np.nan)
    if track is not None:
        spd = np.interp(tmid, track.t_s, np.nan_to_num(track.speed_cm_s, nan=np.nan), left=np.nan, right=np.nan)
    if stage_by == "auto":
        stage_by = "epoch_time" if mode == "epochs" else "time"
    if stage_by == "speed" and not np.isfinite(spd).any():
        warns.append("stage_by = speed needs the tracking: using time.")
        stage_by = "time"
    stage = np.full(ncyc, -1, np.int64)
    for lab in labs:
        m = np.where(sel_lab == lab)[0]
        if stage_by == "epoch_time":
            st = np.minimum((sel_frac[m] * n_stages).astype(int), n_stages - 1)
        else:
            key = tmid[m] if stage_by == "time" else spd[m]
            okk = np.isfinite(key)
            st = np.full(len(m), -1)
            qs = np.quantile(key[okk], np.linspace(0, 1, n_stages + 1))
            st[okk] = np.clip(np.searchsorted(qs[1:-1], key[okk], side="right"), 0, n_stages - 1)
        stage[m] = st

    R, Rodd, Reven, rows = {}, {}, {}, []
    for lab in labs:
        for s_ in range(n_stages):
            m = np.where((sel_lab == lab) & (stage == s_))[0]
            nc = len(m)
            rows.append({"label": lab, "stage": s_ + 1, "n_cycles": nc, "mean_duration_s": float(dur[m].mean()) if nc else np.nan,
                         "mean_speed_cm_s": float(np.nanmean(spd[m])) if nc and np.isfinite(spd[m]).any() else np.nan,
                         "mean_time_s": float(tmid[m].mean()) if nc else np.nan})
            if nc < min_cycles:
                continue
            for name, mm in (("all", m), ("odd", m[::2]), ("even", m[1::2])):
                num = _circ_smooth(spk[mm].sum(axis=0).T, smooth_bins)
                den = _circ_smooth(occ[mm].sum(axis=0)[None, :], smooth_bins)
                rate = num / np.maximum(den, 1e-9)
                {"all": R, "odd": Rodd, "even": Reven}[name][(lab, s_ + 1)] = rate
    counts = pd.DataFrame(rows)
    thin = counts[counts["n_cycles"] < min_cycles]
    if len(thin):
        warns.append(f"{len(thin)} stage(s) have fewer than {min_cycles} cycles and were left out: " +
                     ", ".join(f"{r.label}/{r.stage} (n={r.n_cycles})" for r in thin.itertuples()))
    if len(R) < 2:
        raise ValueError("Fewer than two usable stages.")

    allr = np.concatenate(list(R.values()), axis=1)
    rg = allr.max(axis=1) - allr.min(axis=1)
    N = lambda D: {k: vv / (rg[:, None] + soft_norm_hz) for k, vv in D.items()}
    Rn, On, En = N(R), N(Rodd), N(Reven)
    keys = list(Rn)
    big = np.concatenate([Rn[k] for k in keys], axis=1)
    mu = big.mean(axis=1, keepdims=True)
    from sklearn.decomposition import PCA
    npc = int(min(n_pcs, nu - 1, big.shape[1] - 1))
    pca = PCA(n_components=npc).fit((big - mu).T)
    proj = lambda M: pca.transform((M - mu).T)
    P_ = {k: proj(Rn[k]) for k in keys}
    Po = {k: proj(On[k]) for k in keys}
    Pe = {k: proj(En[k]) for k in keys}
    cyc_proj, cyc_var = {}, {}
    for k in keys:
        pc = PCA(n_components=2).fit(Rn[k].T)
        cyc_proj[k] = pc.transform(Rn[k].T)
        cyc_var[k] = pc.explained_variance_ratio_
    kk = int(min(6, nu - 1))
    dt = 1.0 / n_phase

    sm_rows, ov_rows, di_rows, ld_rows = [], [], [], []
    for lab in labs:
        ks = [k for k in keys if k[0] == lab]
        if len(ks) < 2:
            continue
        X = np.concatenate([P_[k] for k in ks])
        Q, D = _tangling_divergence(X, dt, n_phase, max(2, n_phase // 4))
        c1 = P_[ks[0]].mean(axis=0)
        rad = {k: float(np.sqrt(((P_[k] - P_[k].mean(axis=0)) ** 2).sum(axis=1).mean())) for k in ks}
        mean_rad = float(np.mean(list(rad.values())))
        for i, k in enumerate(ks):
            cen = P_[k].mean(axis=0)
            noise_c = float(np.linalg.norm(Po[k].mean(axis=0) - Pe[k].mean(axis=0)))
            sm_rows.append({"recording": src.mouse, "label": lab, "stage": k[1], "tangling_median": float(np.median(Q[i])),
                            "tangling_p90": float(np.percentile(Q[i], 90)), "divergence_median": float(np.median(D[i])),
                            "divergence_p90": float(np.percentile(D[i], 90)), "loop_radius": rad[k],
                            "cycle_pc12_variance": float(cyc_var[k].sum()), "centroid_shift_from_first": float(np.linalg.norm(cen - c1)),
                            "centroid_shift_noise_floor": noise_c,
                            "translation_index": float(np.linalg.norm(cen - c1) / mean_rad),
                            "mean_speed_cm_s": float(counts[(counts["label"] == lab) & (counts["stage"] == k[1])]["mean_speed_cm_s"].iloc[0])})
        for ka in ks:
            for kb in ks:
                if ka == kb:
                    continue
                ov = _overlap(Rn[ka], Rn[kb], kk)
                fl = 0.5 * (_overlap(On[ka], En[ka], kk) + _overlap(En[ka], On[ka], kk))
                dev = lambda k: float(np.sqrt(((P_[k] - P_[k].mean(axis=0)) ** 2).sum() / (nu * n_phase)))
                den = np.sqrt(0.5 * (dev(ka) ** 2 + dev(kb) ** 2))
                full = _rms(P_[ka], P_[kb], nu, n_phase) / den
                cross = 0.5 * (_rms(Po[ka], Pe[kb], nu, n_phase) + _rms(Pe[ka], Po[kb], nu, n_phase)) / den
                floor = 0.5 * (_rms(Po[ka], Pe[ka], nu, n_phase) + _rms(Po[kb], Pe[kb], nu, n_phase)) / den
                ov_rows.append({"recording": src.mouse, "label": lab, "reference_stage": ka[1], "compared_stage": kb[1], "k": kk,
                                "overlap": ov, "same_stage_odd_even_overlap": fl})
                if ka[1] < kb[1]:
                    di_rows.append({"recording": src.mouse, "label": lab, "stage_a": ka[1], "stage_b": kb[1],
                                    "response_distance": full, "distance_half_data": cross, "noise_floor_odd_even": floor,
                                    "excess_over_noise": cross - floor})
    labkeys = sorted(set(k[1] for k in keys))
    for st in labkeys:
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                ka, kb = (a, st), (b, st)
                if ka in P_ and kb in P_:
                    dev = lambda k: float(np.sqrt(((P_[k] - P_[k].mean(axis=0)) ** 2).sum() / (nu * n_phase)))
                    den = np.sqrt(0.5 * (dev(ka) ** 2 + dev(kb) ** 2))
                    cross = 0.5 * (_rms(Po[ka], Pe[kb], nu, n_phase) + _rms(Pe[ka], Po[kb], nu, n_phase)) / den
                    floor = 0.5 * (_rms(Po[ka], Pe[ka], nu, n_phase) + _rms(Po[kb], Pe[kb], nu, n_phase)) / den
                    ld_rows.append({"recording": src.mouse, "stage": st, "label_a": a, "label_b": b,
                                    "response_distance": _rms(P_[ka], P_[kb], nu, n_phase) / den, "distance_half_data": cross,
                                    "noise_floor_odd_even": floor, "excess_over_noise": cross - floor})
    params = {"lfp_source": sname, "band_hz": list(band), "stage_by": stage_by, "n_stages": n_stages, "n_phase": n_phase,
              "soft_norm_hz": soft_norm_hz, "min_cycles_per_stage": min_cycles, "n_pcs_metrics": npc, "k_overlap": kk,
              "phase_smooth_bins": smooth_bins, "total_cycles": int(ncyc)}
    log(f"Cycles: {ncyc} {sname} cycles ({band[0]:g}-{band[1]:g} Hz), {len(keys)} label x stage trajectories, PCA {npc} PCs = {100 * pca.explained_variance_ratio_.sum():.0f}%")
    return CycleResult(source=sname, band=tuple(band), stage_by=stage_by, n_phase=n_phase, units=list(units), labels=labs, n_stages=n_stages,
                       n_pcs=npc, explained=pca.explained_variance_ratio_, pcs=pca.components_, counts=counts,
                       rates={k: R[k] for k in keys}, proj=P_, cyc_proj=cyc_proj, cyc_var=cyc_var, stage_metrics=pd.DataFrame(sm_rows),
                       overlap=pd.DataFrame(ov_rows), distance=pd.DataFrame(di_rows), label_distance=pd.DataFrame(ld_rows),
                       params=params, warnings=warns)


def cycle_tables(c: CycleResult) -> dict:
    ph = np.linspace(-180, 180, c.n_phase, endpoint=False) + 180 / c.n_phase
    proj_rows, rate_rows = [], []
    for (lab, st), P in c.proj.items():
        d = pd.DataFrame({"label": lab, "stage": st, "phase_deg": ph, **{f"PC{j + 1}": P[:, j] for j in range(min(P.shape[1], 6))},
                          "cycle_PC1": c.cyc_proj[(lab, st)][:, 0], "cycle_PC2": c.cyc_proj[(lab, st)][:, 1]})
        proj_rows.append(d)
        R = c.rates[(lab, st)]
        rate_rows.append(pd.DataFrame({"label": lab, "stage": st, "unit": np.repeat(c.units, c.n_phase), "phase_deg": np.tile(ph, len(c.units)),
                                       "rate_hz": R.ravel()}))
    return {"cycle_counts": c.counts, "cycle_stage_metrics": c.stage_metrics, "cycle_overlap": c.overlap, "cycle_distance": c.distance,
            "cycle_label_distance": c.label_distance, "cycle_projections": pd.concat(proj_rows, ignore_index=True),
            "cycle_rates": pd.concat(rate_rows, ignore_index=True)}


def plot_cycles(fig, res: TrajResult):
    from matplotlib.colors import LinearSegmentedColormap
    c = res.cycle
    if c is None:
        return _empty(fig, "Tick 'Cycle-locked trajectories' and give an LFP source")
    if not c.proj or next(iter(c.proj.values())).shape[1] < 3:
        return _empty(fig, "The 3D loops need at least 3 principal components: include more units")
    cmap = LinearSegmentedColormap.from_list("tan_black", ["#e6b95a", "#a8662a", "#4a2a10", "#111111"])
    labs = c.labels
    ns = c.n_stages
    fig.clear()
    fig.set_size_inches(5.6 * len(labs), 7)
    gs = fig.add_gridspec(2, len(labs), height_ratios=[3, 1], hspace=0.12, wspace=0.12)
    for li, lab in enumerate(labs):
        ax = fig.add_subplot(gs[0, li], projection="3d")
        sub = gs[1, li].subgridspec(1, ns, wspace=0.15)
        for s_ in range(1, ns + 1):
            k = (lab, s_)
            if k not in c.proj:
                continue
            col = cmap((s_ - 1) / max(ns - 1, 1))
            P = np.vstack([c.proj[k], c.proj[k][:1]])
            ax.plot(P[:, 0], P[:, 1], P[:, 2], color=col, lw=2)
            ax.plot(P[:1, 0], P[:1, 1], P[:1, 2], "o", ms=3, color=col)
            q = np.vstack([c.cyc_proj[k], c.cyc_proj[k][:1]])
            a2 = fig.add_subplot(sub[0, s_ - 1])
            a2.plot(q[:, 0], q[:, 1], color=col, lw=2)
            a2.plot(q[0, 0], q[0, 1], "o", ms=2.5, color=col)
            a2.set_aspect("equal", adjustable="datalim")
            a2.set_xticks([])
            a2.set_yticks([])
            a2.set_title(f"{s_}", fontsize=7, pad=1)
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
        ax.set_zlabel("PC3", fontsize=8)
        ax.tick_params(labelsize=6)
        n = c.counts[c.counts["label"] == lab]["n_cycles"].sum()
        ax.set_title(f"{lab}  ({n} cycles, {100 * c.explained[:3].sum():.0f}% variance in 3 PCs)", fontsize=9)
    fig.suptitle(f"Cycle-locked population trajectories - {c.source} {c.band[0]:g}-{c.band[1]:g} Hz, stages by {c.stage_by} "
                 f"(tan = first, black = last); small panels: cycle-specific PCs", fontsize=9)


def plot_cycle_metrics(fig, res: TrajResult):
    c = res.cycle
    if c is None:
        return _empty(fig, "Tick 'Cycle-locked trajectories' and give an LFP source")
    fig.clear()
    fig.set_size_inches(14, 8)
    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.4)
    sm = c.stage_metrics
    cm = _colors(c.labels)
    for i, (col, ttl) in enumerate((("tangling_median", "tangling Q (median)"), ("divergence_median", "divergence D (median)"),
                                    ("translation_index", "translation index (stacking of the loops)"), ("mean_speed_cm_s", "mean running speed (cm/s)"))):
        ax = fig.add_subplot(gs[0, i])
        for lab in c.labels:
            q = sm[sm["label"] == lab]
            ax.plot(q["stage"], q[col], "o-", color=cm[lab], label=lab)
            if col == "translation_index":
                ax.plot(q["stage"], q["centroid_shift_noise_floor"] / q["loop_radius"].mean(), "--", color=cm[lab], lw=0.8)
        ax.set_xlabel("stage", fontsize=8)
        ax.set_title(ttl, fontsize=8)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=6, frameon=False)
    ov = c.overlap
    ax = fig.add_subplot(gs[1, 0])
    if len(ov):
        lab = c.labels[0]
        o = ov[ov["label"] == lab]
        S = c.n_stages
        M = np.full((S, S), np.nan)
        for r in o.itertuples():
            M[r.reference_stage - 1, r.compared_stage - 1] = r.overlap
            M[r.reference_stage - 1, r.reference_stage - 1] = r.same_stage_odd_even_overlap
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xticks(range(S))
        ax.set_xticklabels(range(1, S + 1), fontsize=7)
        ax.set_yticks(range(S))
        ax.set_yticklabels(range(1, S + 1), fontsize=7)
        ax.set_xlabel("compared stage", fontsize=8)
        ax.set_ylabel("reference stage", fontsize=8)
        ax.set_title(f"subspace overlap ({lab}; diagonal = odd vs even)", fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    d = c.distance
    if len(d):
        for lab in c.labels:
            q = d[d["label"] == lab]
            q1 = q[q["stage_a"] == 1]
            ax.plot(q1["stage_b"], q1["distance_half_data"], "o-", color=cm[lab], label=lab)
            ax.plot(q1["stage_b"], q1["noise_floor_odd_even"], "--", color=cm[lab], lw=0.8)
        ax.set_xlabel("stage compared with stage 1", fontsize=8)
        ax.set_ylabel("response distance", fontsize=8)
        ax.set_title("response distance (dashed = odd vs even noise floor)", fontsize=8)
        ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[1, 2:])
    ld = c.label_distance
    if len(ld):
        for (a, b), q in ld.groupby(["label_a", "label_b"]):
            ax.plot(q["stage"], q["distance_half_data"], "o-", label=f"{a} vs {b}")
            ax.plot(q["stage"], q["noise_floor_odd_even"], "--", color="0.5", lw=0.8)
        ax.legend(fontsize=6, frameon=False)
        ax.set_xlabel("stage", fontsize=8)
        ax.set_ylabel("response distance", fontsize=8)
        ax.set_title("distance between labels at the same stage (dashed = noise floor)", fontsize=8)
        ax.tick_params(labelsize=7)
    else:
        ax.axis("off")
    fig.suptitle("Cycle-locked trajectories: geometry", fontsize=9)

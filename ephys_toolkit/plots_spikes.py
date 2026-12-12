from __future__ import annotations

import zlib

import matplotlib
import numpy as np

from . import sorting as ss, spikes as sa
from .core import dot_panel, narrow_width

_REGION_BASE = {"PFC": "#1f77b4", "RSC": "#d62728", "other": "#7f7f7f"}
_REGION_PALETTE = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


def region_color(region):
    if region in _REGION_BASE:
        return _REGION_BASE[region]
    return _REGION_PALETTE[zlib.crc32(str(region).encode()) % len(_REGION_PALETTE)]


TYPE_COLORS = {"FS": "#e6550d", "RS": "#3182bd", "NA": "#969696"}
PASS_COLORS = {True: "#2ca02c", False: "#d62728"}
UNITS = {"Hz": "Rate (Hz)", "fold": "Rate / whole-recording mean", "z": "z-score vs whole recording",
         "per_member": "Rate per unit / channel (Hz)"}
METRIC_LABELS = {"unit_rate_hz": "Rate of each unit (Hz)", "rate_hz": "Rate (Hz)", "rate_per_member_hz": "Rate per unit / channel (Hz)",
                 "rate_fold": UNITS["fold"], "rate_z": UNITS["z"]}


def _colors(n):
    return [matplotlib.colormaps["tab10"].colors[i % 10] for i in range(n)]


def _label_colors(labels):
    return dict(zip(sorted(set(labels)), _colors(len(set(labels)))))


def _shade_segments(ax, segments, minutes=True, alpha=0.18):
    if segments is None or len(segments) == 0:
        return {}
    cmap = _label_colors(segments["label"])
    k = 60.0 if minutes else 1.0
    for _, r in segments.iterrows():
        ax.axvspan(r["start_s"] / k, r["end_s"] / k, color=cmap[r["label"]], alpha=alpha, lw=0)
    return cmap


def plot_noise_rate(fig, det, segments=None):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    t_min = (np.arange(det.block_sigma.shape[0]) + 0.5) * det.block_s / 60
    for i, c in enumerate(det.channels):
        ax1.plot(t_min, det.block_sigma[:, i], lw=0.7, color=region_color(det.regions.get(c, "other")))
    ax1.set_ylabel("Noise sigma (µV)")
    for r in dict.fromkeys(det.regions.get(c, "other") for c in det.channels):
        ax1.plot([], [], color=region_color(r), label=r)
    cmap = _shade_segments(ax1, segments)
    for lab, col in cmap.items():
        ax1.axvspan(np.nan, np.nan, color=col, alpha=0.3, label=lab)
    ax1.legend(ncol=6, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)

    rates = sa.block_rates(det)
    im = ax2.imshow(rates.T, aspect="auto", origin="upper", cmap="magma", interpolation="nearest",
                    extent=[0, det.duration_s / 60, len(det.channels), 0])
    ax2.set_yticks(np.arange(len(det.channels)) + 0.5)
    ax2.set_yticklabels(det.channels, fontsize=7)
    ax2.set_xlabel("Time since LED (min)")
    fig.colorbar(im, ax=[ax1, ax2], label="Event rate (Hz)", pad=0.01, fraction=0.03)


def plot_amplitude_isi(fig, det, times=None, groups=None):
    fig.clear()
    a1, a2, a3 = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    thr = det.params.get("threshold_sd", 5.0)
    all_sd = np.abs(det.amp_uV[det.good]) / det.sigma_uV[det.ch[det.good]] if det.good.any() else np.array([thr])
    bins = np.linspace(thr, max(thr + 5, np.percentile(all_sd, 99.9) * 1.1), 61)
    for i, c in enumerate(det.channels):
        m = (det.ch == i) & det.good
        h, _ = np.histogram(np.abs(det.amp_uV[m]) / det.sigma_uV[i], bins=bins)
        a1.step(bins[:-1], np.maximum(h, 0.8), where="post", lw=0.8,
                color=region_color(det.regions.get(c, "other")))
    a1.set_yscale("log")
    a1.set_xlabel("Amplitude (× noise sigma)")
    a1.set_ylabel("Events")

    if times is not None and groups is not None:
        sel = [g for g, v in groups.items() if v["kind"] != "channel"] or list(groups)
        ibins = np.logspace(-3, 1, 60)
        for g, col in zip(sel, _colors(len(sel))):
            isi = np.diff(times[g]) / det.fs
            if len(isi):
                h, _ = np.histogram(isi, bins=ibins)
                a2.plot(np.sqrt(ibins[:-1] * ibins[1:]), h / max(h.sum(), 1), color=col, lw=1.1, label=g)
        a2.set_xscale("log")
        a2.set_xlabel("Inter-event interval (s)")
        a2.set_ylabel("Fraction")
        a2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    else:
        a2.text(0.5, 0.5, "run an analysis first", ha="center", transform=a2.transAxes, color="0.5")

    tab = sa.channel_table(det)
    a3.scatter(np.arange(len(tab)), tab["rate_hz"], s=40, edgecolor="k", lw=0.5,
               color=[region_color(r) for r in tab["region"]])
    a3.set_xticks(np.arange(len(tab)))
    a3.set_xticklabels(tab["channel"], rotation=90, fontsize=7)
    a3.set_ylim(bottom=0)
    a3.grid(axis="y", color="0.9", lw=0.6)
    a3.set_ylabel("Mean rate (Hz)")
    fig.tight_layout()


def plot_waveforms(fig, wave, det, max_traces=60):
    fig.clear()
    chans = det.channels
    n = len(chans)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    axes = np.atleast_1d(fig.subplots(nrows, ncols, sharex=True)).ravel()
    t = wave["t_ms"]
    for ax, c in zip(axes, chans):
        W = wave["waveforms"][c]
        col = region_color(det.regions.get(c, "other"))
        if len(W):
            for w in W[:max_traces]:
                ax.plot(t, w, color=col, alpha=0.12, lw=0.6)
            ax.plot(t, W.mean(0), color="k", lw=1.2)
        ax.set_title(f"{c} (n={len(W)})", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("ms", fontsize=7)
    fig.tight_layout()


def _kind_filter(rates, kinds):
    return rates[rates["kind"].isin(kinds)]


def _replicate_text(result, lab):
    p = getattr(result, "params", {}) or {}
    w = result.rates[result.rates["label"] == lab]
    n = int(w["window_id"].nunique())
    mode = p.get("mode", "epochs")
    if mode in ("whole", "interval"):
        d = float(w["duration_s"].median()) if len(w) else float("nan")
        return f"{lab}: mean ± SEM of {n} blocks of ~{d:g} s"
    return f"{lab}: mean ± SEM over {n} epochs"


def plot_rate_bars(fig, result, metric="rate_hz", kinds=("region", "custom")):
    if metric == "unit_rate_hz":
        return _plot_unit_rates(fig, result)
    r = _kind_filter(result.rates, kinds)
    if r.empty:
        r = result.rates
    if metric not in r:
        metric = "rate_hz"
    groups = [g for g in result.groups if g in set(r["group"])]
    labels = sorted(r["label"].unique())
    cmap = _label_colors(labels)
    fig.clear()
    fig.set_size_inches(narrow_width(len(groups), len(labels)), 4.8)
    ax = fig.subplots(1, 1)
    mean, err, pts = {}, {}, {}
    for lab in labels:
        for g in groups:
            v = r[(r["group"] == g) & (r["label"] == lab)][metric].dropna().to_numpy()
            if len(v):
                mean[(g, lab)] = v.mean()
                err[(g, lab)] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
                pts[(g, lab)] = v
    dot_panel(ax, groups, labels, cmap, mean, err, pts)
    members = r.drop_duplicates("group").set_index("group")["n_members"].to_dict() if "n_members" in r else {}
    tick = [f"{g}\n(sum of {int(members[g])})" if metric == "rate_hz" and members.get(g, 1) > 1 else g for g in groups]
    ax.set_xticklabels(tick, rotation=60 if len(groups) > 6 else 0, ha="right" if len(groups) > 6 else "center", fontsize=8)
    ax.set_ylabel(METRIC_LABELS[metric])
    if metric == "rate_z":
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
    else:
        ax.set_ylim(bottom=0)
    if metric == "rate_fold":
        ax.axhline(1, color="0.4", lw=0.8, ls="--")
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h, [_replicate_text(result, lab) for lab in labels], ncol=1, fontsize=7.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.22 if len(groups) > 6 else -0.12), frameon=False)
    fig.tight_layout()


def _plot_unit_rates(fig, result):
    r = result.rates
    u = r[r["kind"] == "unit"]
    if u.empty:
        fig.clear()
        ax = fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, "no single units in this result:\nrun the analysis with 'Single units' or 'All groups' "
                          "(single-unit mode)", ha="center", va="center", color="0.5")
        ax.axis("off")
        return
    per = u.groupby(["label", "group", "region"], as_index=False)["rate_hz"].mean()
    regions = sorted(per["region"].unique())
    labels = sorted(per["label"].unique())
    cmap = _label_colors(labels)
    mean, err, pts = {}, {}, {}
    for lab in labels:
        for reg in regions:
            v = per[(per["label"] == lab) & (per["region"] == reg)]["rate_hz"].to_numpy(float)
            if len(v):
                mean[(reg, lab)] = v.mean()
                err[(reg, lab)] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
                pts[(reg, lab)] = v
    fig.clear()
    fig.set_size_inches(narrow_width(len(regions), len(labels)), 4.8)
    ax = fig.subplots(1, 1)
    dot_panel(ax, regions, labels, cmap, mean, err, pts)
    ax.set_xticklabels(regions)
    ax.set_ylabel("Rate of each unit (Hz)")
    ax.set_ylim(bottom=0)
    h, _ = ax.get_legend_handles_labels()
    nu = per.groupby(["label", "region"]).size()
    ax.legend(h, [f"{lab}: units mean ± SEM (" + ", ".join(f"{reg} n={int(nu.get((lab, reg), 0))}" for reg in regions) + ")" for lab in labels],
              ncol=1, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.set_title("small dots = single units", fontsize=9)
    fig.tight_layout()


def _convert(peth, group, units):
    r = peth.rates[group]
    if units == "fold":
        return r / peth.whole_rate[group] if peth.whole_rate[group] > 0 else r * np.nan
    if units == "per_member":
        return r / max(getattr(peth, "members", {}).get(group, 1), 1)
    if units == "z":
        sd = peth.null_sd[group]
        return (r - peth.null_mean[group]) / sd if sd and np.isfinite(sd) and sd > 0 else r * np.nan
    return r


def plot_peth(fig, peth, groups, units="Hz", smooth_bins=1):
    fig.clear()
    groups = list(groups)
    ncols = min(len(groups), 3)
    nrows = int(np.ceil(len(groups) / ncols))
    axes = np.atleast_1d(fig.subplots(nrows, ncols, sharex=True)).ravel()
    labels = sorted(peth.epochs["label"].unique())
    cmap = _label_colors(labels)
    k = np.ones(max(smooth_bins, 1)) / max(smooth_bins, 1)
    for ax, g in zip(axes, groups):
        r = _convert(peth, g, units)
        for lab in labels:
            sel = (peth.epochs["label"] == lab).to_numpy()
            m = np.nanmean(r[sel], axis=0)
            n_ep = np.sum(~np.isnan(r[sel]), axis=0)
            sem = np.nanstd(r[sel], axis=0, ddof=1) / np.sqrt(np.maximum(n_ep, 1)) if sel.sum() > 1 else 0 * m
            if smooth_bins > 1:
                m, sem = np.convolve(m, k, "same"), np.convolve(sem, k, "same")
            ax.plot(peth.t, m, color=cmap[lab], lw=1.3, label=f"{lab} (n={sel.sum()})")
            ax.fill_between(peth.t, m - sem, m + sem, color=cmap[lab], alpha=0.2, lw=0)
        ax.axvline(0, color="0.3", lw=0.8, ls="--")
        ax.set_title(g, fontsize=9)
        ax.set_ylabel(UNITS[units], fontsize=7)
    for ax in axes[len(groups):]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel(f"Time from segment {peth.align} (s)", fontsize=8)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def plot_peth_heatmap(fig, peth, group, units="Hz", label=None):
    fig.clear()
    sel = np.ones(len(peth.epochs), bool) if label in (None, "all") else (peth.epochs["label"] == label).to_numpy()
    r = _convert(peth, group, units)[sel]
    order = np.argsort(peth.epochs["align_s"].to_numpy()[sel])
    r = r[order]
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    dt = peth.bin_s
    vmax = np.nanpercentile(r, 98) if np.isfinite(r).any() else 1
    kw = dict(cmap="magma", vmin=0, vmax=vmax)
    if units == "z":
        kw = dict(cmap="RdBu_r", vmin=-max(abs(np.nanpercentile(r, 2)), vmax), vmax=max(abs(np.nanpercentile(r, 2)), vmax))
    im = ax1.imshow(r, aspect="auto", interpolation="nearest", origin="upper",
                    extent=[peth.t[0] - dt / 2, peth.t[-1] + dt / 2, len(r), 0], **kw)
    ax1.axvline(0, color="w", lw=0.8, ls="--")
    ax1.set_ylabel("Epoch (in time order)")
    ax1.set_title(f"{group}" + ("" if label in (None, "all") else f" · {label}"), fontsize=9)
    ax2.plot(peth.t, np.nanmean(r, axis=0), color="k", lw=1.2)
    ax2.axvline(0, color="0.3", lw=0.8, ls="--")
    ax2.set_xlabel(f"Time from segment {peth.align} (s)")
    ax2.set_ylabel("Mean", fontsize=8)
    fig.colorbar(im, ax=[ax1, ax2], label=UNITS[units], pad=0.01, fraction=0.03)


def plot_timecourse(fig, det, times, groups, segments=None, bin_s=10.0):
    fig.clear()
    ax = fig.subplots(1, 1)
    cmap = _shade_segments(ax, segments)
    for g, col in zip(groups, _colors(len(groups))):
        t, r = sa.binned_rate(times[g], det.n_samples, det.fs, bin_s)
        ax.plot(t / 60, r, color=col, lw=1.0, label=g)
    for lab, col in cmap.items():
        ax.axvspan(np.nan, np.nan, color=col, alpha=0.3, label=f"epoch: {lab}")
    ax.set_xlabel("Time since LED (min)")
    ax.set_ylabel(f"Rate (Hz, {bin_s:g}-s bins)")
    ax.set_xlim(0, det.duration_s / 60)
    ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()


def plot_epoch_heatmap(fig, result, metric="rate_z", kind="channel"):
    fig.clear()
    ax = fig.subplots(1, 1)
    kinds = None if kind is None else ([kind] if isinstance(kind, str) else list(kind))
    r = result.rates if kinds is None else result.rates[result.rates["kind"].isin(kinds)]
    if r.empty:
        r = result.rates
    piv = r.pivot_table(index=["sample_start", "label"], columns="group", values=metric, sort=True)
    piv = piv[[g for g in result.groups if g in piv.columns]]
    v = piv.to_numpy()
    lim = np.nanpercentile(np.abs(v), 98) if np.isfinite(v).any() else 1
    if metric == "rate_z":
        kw = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
    elif metric == "rate_fold":
        kw = dict(cmap="RdBu_r", vmin=max(2 - np.nanpercentile(v, 98), 0), vmax=np.nanpercentile(v, 98))
    else:
        kw = dict(cmap="magma", vmin=0, vmax=np.nanpercentile(v, 98))
    fig.set_size_inches(max(5.0, 2.2 + 0.55 * piv.shape[1]), 7.0)
    im = ax.imshow(v, aspect="auto", interpolation="nearest", **kw)
    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=60, fontsize=7)
    step = max(1, len(piv) // 25)
    ax.set_yticks(np.arange(0, len(piv), step))
    ax.set_yticklabels([f"{piv.index[i][1]} @ {piv.index[i][0] / result.fs:.0f}s" for i in range(0, len(piv), step)],
                       fontsize=6)
    fig.colorbar(im, ax=ax, label={"rate_hz": "Rate (Hz)", "rate_per_member_hz": "Rate per unit / channel (Hz)",
                                   "rate_fold": "Fold", "rate_z": "z-score"}[metric], pad=0.01, fraction=0.04)
    fig.tight_layout()


def _empty(fig, text="no units"):
    fig.clear()
    fig.add_subplot(1, 1, 1).text(0.5, 0.5, text, ha="center", va="center", color="0.5")
    fig.axes[0].axis("off")


def _best_index(units, name):
    ch = units.unit_channels[name]
    row = units.table[units.table["unit"] == name].iloc[0]
    return ch.index(row["best_channel"]) if row["best_channel"] in ch else 0


def plot_unit_metrics(fig, units, thresholds=None):
    t = units.table
    if len(t) == 0:
        return _empty(fig)
    thr = {**ss.DEFAULT_THRESHOLDS, **(thresholds or units.params.get("thresholds", {}))}
    fs_w = units.params.get("fs_width_ms", ss.DEFAULT_FS_WIDTH_MS)
    fs_r = units.params.get("fs_rate_hz", ss.DEFAULT_FS_RATE_HZ)
    fig.clear()
    (a1, a2), (a3, a4) = fig.subplots(2, 2)
    col = [PASS_COLORS[bool(p)] for p in t["passed"]]
    short = [str(u).split("-", 1)[-1] for u in t["unit"]]

    a1.scatter(t["snr"], t["isi_viol_frac"] * 100, c=col, s=28, edgecolor="k", lw=0.4)
    a1.axvline(thr["snr_min"], color="0.4", ls="--", lw=0.8)
    a1.axhline(thr["isi_viol_max"] * 100, color="0.4", ls="--", lw=0.8)
    a1.set_ylim(bottom=0)
    a1.set_xlabel("SNR")
    a1.set_ylabel("ISI < 1.5 ms (% of spikes)")

    a2.scatter(t["presence_ratio"], t["amplitude_cutoff"], c=col, s=28, edgecolor="k", lw=0.4)
    a2.axvline(thr["presence_min"], color="0.4", ls="--", lw=0.8)
    a2.axhline(thr["amp_cutoff_max"], color="0.4", ls="--", lw=0.8)
    a2.set_xlabel("Presence ratio")
    a2.set_ylabel("Amplitude cutoff")
    for ax in (a1, a2):
        x, y = (t["snr"], t["isi_viol_frac"] * 100) if ax is a1 else (t["presence_ratio"], t["amplitude_cutoff"])
        for xi, yi, lab in zip(x, y, short):
            if np.isfinite(xi) and np.isfinite(yi):
                ax.annotate(lab, (xi, yi), fontsize=6, xytext=(3, 3), textcoords="offset points")

    for typ, c in TYPE_COLORS.items():
        m = (t["neuron_type"] == typ).to_numpy()
        if m.any():
            a3.scatter(t["width_ms"][m], t["rate_hz"][m], s=34, color=c, label=typ, edgecolor="k", lw=0.4)
    fail = ~t["passed"].to_numpy(bool)
    a3.scatter(t["width_ms"][fail], t["rate_hz"][fail], s=70, facecolor="none", edgecolor=PASS_COLORS[False], lw=1)
    a3.axvline(fs_w, color="0.4", ls="--", lw=0.8)
    a3.axhline(fs_r, color="0.4", ls="--", lw=0.8)
    a3.set_ylim(bottom=0)
    a3.set_xlabel("Spike width, peak-to-valley (ms)")
    a3.set_ylabel("Firing rate (Hz)")
    a3.legend(fontsize=7, frameon=False, title="red ring = fails QC", title_fontsize=7)

    checks = {"SNR": t["snr"] > thr["snr_min"], "ISI": t["isi_viol_frac"] < thr["isi_viol_max"],
              "presence": t["presence_ratio"] > thr["presence_min"],
              "amp. cutoff": t["amplitude_cutoff"] < thr["amp_cutoff_max"]}
    n_fail = [int((~v.fillna(False).astype(bool)).sum()) for v in checks.values()] + [int(fail.sum())]
    labs = list(checks) + ["any"]
    a4.scatter(range(len(labs)), n_fail, s=70, edgecolor="k", lw=0.5, color=["0.6"] * 4 + [PASS_COLORS[False]], zorder=3)
    for i, v in enumerate(n_fail):
        a4.annotate(str(v), (i, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    a4.set_xticks(range(len(labs)))
    a4.set_xticklabels(labs)
    a4.set_ylim(-0.5, max(n_fail + [1]) * 1.25 + 0.5)
    a4.grid(axis="y", color="0.9", lw=0.6)
    a4.set_ylabel(f"Units failing (of {len(t)})")
    fig.tight_layout()


def plot_unit_templates(fig, units, max_units=48):
    n = len(units.names)
    if n == 0:
        return _empty(fig)
    names = units.names[:max_units]
    ncols = int(min(8, np.ceil(np.sqrt(len(names) * 1.6))))
    nrows = int(np.ceil(len(names) / ncols))
    fig.clear()
    axes = np.atleast_1d(fig.subplots(nrows, ncols, sharex=True)).ravel()
    pas = dict(zip(units.table["unit"], units.table["passed"]))
    typ = dict(zip(units.table["unit"], units.table["neuron_type"]))
    nsp = dict(zip(units.table["unit"], units.table["n_spikes"]))
    for ax, name in zip(axes, names):
        T, S = units.templates[name], units.template_std[name]
        b = _best_index(units, name)
        for c in range(T.shape[1]):
            ax.plot(units.t_ms, T[:, c], color="0.65", lw=0.8)
        ax.fill_between(units.t_ms, T[:, b] - S[:, b], T[:, b] + S[:, b], color=TYPE_COLORS.get(typ.get(name), "0.5"), alpha=0.2, lw=0)
        ax.plot(units.t_ms, T[:, b], color=TYPE_COLORS.get(typ.get(name), "0.3"), lw=1.5)
        ax.set_title(f"{name} · {typ.get(name, '')} · {nsp.get(name, 0):,} sp", fontsize=7,
                     color=PASS_COLORS[bool(pas.get(name, False))])
        ax.tick_params(labelsize=6)
    for ax in axes[len(names):]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("ms", fontsize=7)
    fig.tight_layout()


def plot_unit_similarity(fig, units, max_pairs=8, window_ms=30.0):
    names, S = ss.template_similarity(units)
    if len(names) < 2:
        return _empty(fig, "needs at least 2 units")
    fig.clear()
    gs = fig.add_gridspec(2, 6, wspace=0.6, hspace=0.55)
    ax = fig.add_subplot(gs[:, 0:2])
    im = ax.imshow(S, vmin=0, vmax=1, cmap="viridis")
    short = [n.split("-", 1)[-1] if len(set(units.regions.values())) == 1 else n for n in names]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(short, fontsize=6)
    if len(names) <= 14:
        for i in range(len(names)):
            for j in range(len(names)):
                if np.isfinite(S[i, j]):
                    ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=5,
                            color="w" if S[i, j] < 0.6 else "k")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Template similarity")
    iu = np.triu_indices(len(names), 1)
    vals = S[iu]
    order = np.argsort(np.where(np.isfinite(vals), vals, -1))[::-1][:max_pairs]
    for k, o in enumerate(order):
        i, j = iu[0][o], iu[1][o]
        if not np.isfinite(vals[o]):
            continue
        a = fig.add_subplot(gs[k // 4, 2 + k % 4])
        lag, r = ss.correlogram(units.times[names[i]], units.times[names[j]], units.fs, window_ms, 1.0)
        a.bar(lag, r, width=1.0, color="0.35")
        a.axvline(0, color="r", lw=0.6)
        a.set_title(f"{short[i]} × {short[j]}  s={vals[o]:.2f}", fontsize=7)
        a.tick_params(labelsize=6)
        if k // 4 == 1:
            a.set_xlabel("lag (ms)", fontsize=7)


def plot_population_rates(fig, units, segments=None, bin_s=30.0):
    if not units.names:
        return _empty(fig)
    typ = dict(zip(units.table["unit"], units.table["neuron_type"]))
    rate = dict(zip(units.table["unit"], units.table["rate_hz"]))
    order = sorted(units.names, key=lambda n: (units.regions[n], typ.get(n, ""), -rate.get(n, 0)))
    rows = []
    for n in order:
        t, r = sa.binned_rate(units.times[n], units.n_samples, units.fs, bin_s)
        sd = r.std()
        rows.append((r - r.mean()) / sd if sd > 0 else r * 0)
    M = np.array(rows)
    fig.clear()
    a0, a1 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [0.18, 1]})
    cmap = _shade_segments(a0, segments, alpha=0.6)
    a0.set_yticks([])
    for lab, col in cmap.items():
        a0.axvspan(np.nan, np.nan, color=col, alpha=0.6, label=lab)
    if cmap:
        a0.legend(ncol=6, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    im = a1.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                   extent=[0, units.duration_s / 60, len(order), 0])
    a1.set_yticks(np.arange(len(order)) + 0.5)
    a1.set_yticklabels([f"{n} ({typ.get(n, '')})" for n in order], fontsize=6)
    a1.set_xlabel("Time since LED (min)")
    fig.colorbar(im, ax=[a0, a1], label=f"Rate z-score ({bin_s:g}-s bins)", pad=0.01, fraction=0.03)


def plot_unit_summary(fig, units, unit, segments=None, rate_bin_s=30.0):
    fig.clear()
    if unit not in units.names:
        return _empty(fig, "choose a unit")
    row = units.table[units.table["unit"] == unit].iloc[0]
    T, S = units.templates[unit], units.template_std[unit]
    chans = units.unit_channels[unit]
    b = _best_index(units, unit)
    times, amps = units.times[unit], units.amps[unit]
    fs, tm = units.fs, units.t_ms
    gs = fig.add_gridspec(4, 6, height_ratios=[1.15, 1.0, 0.8, 0.8], hspace=0.7, wspace=1.3)
    ax_t, ax_w, ax_x = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
    ax_i, ax_a, ax_h = fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])
    ax_amp = fig.add_subplot(gs[2, :])
    ax_r = fig.add_subplot(gs[3, :], sharex=ax_amp)
    tcol = TYPE_COLORS.get(row["neuron_type"], "0.3")

    for c, name in enumerate(chans):
        ax_t.plot(tm, T[:, c], lw=2 if c == b else 0.9, color=_colors(len(chans))[c], label=name)
    ax_t.fill_between(tm, T[:, b] - S[:, b], T[:, b] + S[:, b], color=_colors(len(chans))[b], alpha=0.15, lw=0)
    ax_t.set_title("Template (4 wires)", fontsize=8)
    ax_t.set_xlabel("ms", fontsize=7)
    ax_t.set_ylabel(units.amp_unit, fontsize=7)
    ax_t.legend(fontsize=6, ncol=2, frameon=False, loc="lower right")

    W = units.snippets[unit]
    if len(W):
        for w in W[:, :, b]:
            ax_w.plot(tm, w, color=tcol, alpha=0.12, lw=0.6)
    ax_w.plot(tm, T[:, b], color="k", lw=1.5)
    ax_w.set_title(f"Waveforms on {chans[b]} (n={len(W)})", fontsize=8)
    ax_w.set_xlabel("ms", fontsize=7)

    ok = bool(row["passed"])
    f = lambda v, fmt: "n/a" if v is None or not np.isfinite(v) else format(v, fmt)
    txt = (f"{unit}   [{row['neuron_type']}]\n"
           f"{'PASSES QC' if ok else 'FAILS: ' + str(row['fail_reasons'])}\n\n"
           f"spikes        {int(row['n_spikes']):,}\n"
           f"rate          {f(row['rate_hz'], '.2f')} Hz\n"
           f"SNR           {f(row['snr'], '.2f')}\n"
           f"ISI < 1.5 ms  {f(row['isi_viol_frac'] * 100, '.2f')} %\n"
           f"presence      {f(row['presence_ratio'], '.2f')}\n"
           f"amp. cutoff   {f(row['amplitude_cutoff'], '.3f')}\n"
           f"width p-v     {f(row['width_ms'], '.3f')} ms\n"
           f"best wire     {row['best_channel']}")
    ax_x.axis("off")
    ax_x.text(0, 1, txt, va="top", family="monospace", fontsize=7.5, color=PASS_COLORS[ok] if ok else "k")

    c_isi, h_isi, frac = ss.isi_histogram(times, fs)
    ax_i.bar(c_isi, h_isi, width=0.5, color="0.35")
    ax_i.axvline(ss.ISI_THRESHOLD_MS, color="r", lw=0.9)
    ax_i.set_title(f"ISI · {frac * 100:.2f}% < {ss.ISI_THRESHOLD_MS} ms" if np.isfinite(frac) else "ISI", fontsize=8)
    ax_i.set_xlabel("ms", fontsize=7)

    lag, r = ss.correlogram(times, times, fs, 50.0, 1.0, auto=True)
    ax_a.bar(lag, r, width=1.0, color="0.35")
    ax_a.axvline(0, color="r", lw=0.6)
    ax_a.set_title("Autocorrelogram", fontsize=8)
    ax_a.set_xlabel("lag (ms)", fontsize=7)
    ax_a.set_ylabel("Hz", fontsize=7)

    have_amp = len(amps) == len(times) and len(amps) > 0
    if have_amp:
        ax_h.hist(amps, bins=60, color=tcol, alpha=0.8)
        ax_h.axvline(np.median(amps), color="k", lw=0.8)
        ax_h.set_title("Amplitude distribution", fontsize=8)
        ax_h.set_xlabel(units.amp_unit, fontsize=7)
        sel = np.linspace(0, len(times) - 1, min(len(times), 6000)).astype(int)
        cmap = _shade_segments(ax_amp, segments)
        ax_amp.scatter(times[sel] / fs / 60, amps[sel], s=1.5, color=tcol, alpha=0.35, rasterized=True)
        edges = np.arange(0, units.n_samples / fs + rate_bin_s, rate_bin_s)
        idx = np.digitize(times / fs, edges) - 1
        med = [np.median(amps[idx == i]) if (idx == i).sum() > 5 else np.nan for i in range(len(edges) - 1)]
        ax_amp.plot((edges[:-1] + rate_bin_s / 2) / 60, med, color="k", lw=1)
        ax_amp.set_ylabel(f"Amplitude ({units.amp_unit})", fontsize=7)
    else:
        for a in (ax_h, ax_amp):
            a.text(0.5, 0.5, "amplitudes not available", ha="center", transform=a.transAxes, color="0.5")
        cmap = _shade_segments(ax_r, segments)

    cmap = _shade_segments(ax_r, segments)
    tb, rb = sa.binned_rate(times, units.n_samples, fs, rate_bin_s)
    ax_r.step(tb / 60, rb, where="mid", color=tcol, lw=1)
    ax_r.set_ylabel("Rate (Hz)", fontsize=7)
    ax_r.set_xlabel("Time since LED (min)")
    ax_r.set_xlim(0, units.duration_s / 60)
    for lab, col in cmap.items():
        ax_r.axvspan(np.nan, np.nan, color=col, alpha=0.3, label=f"epoch: {lab}")
    if cmap:
        ax_r.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    for a in (ax_t, ax_w, ax_i, ax_a, ax_h, ax_amp, ax_r):
        a.tick_params(labelsize=6)


def plot_peth_population(fig, peth, groups, units="z", label=None):
    sel = np.ones(len(peth.epochs), bool) if label in (None, "all") else (peth.epochs["label"] == label).to_numpy()
    rows, names = [], []
    for g in groups:
        r = _convert(peth, g, units)[sel]
        if r.size == 0 or not np.isfinite(r).any():
            continue
        m = np.nanmean(r, axis=0)
        if units != "z":
            sd = np.nanstd(m)
            m = (m - np.nanmean(m)) / sd if sd > 0 else m * 0
        rows.append(m)
        names.append(g)
    if not rows:
        return _empty(fig, "no data (the peri-event window must lie inside the recording)")
    M = np.array(rows)
    order = np.argsort(np.nanargmax(np.where(np.isfinite(M), M, -np.inf), axis=1))
    M, names = M[order], [names[i] for i in order]
    fig.clear()
    a1, a2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    dt = peth.bin_s
    lim = max(np.nanpercentile(np.abs(M), 98), 1e-6)
    im = a1.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[peth.t[0] - dt / 2, peth.t[-1] + dt / 2, len(M), 0])
    a1.axvline(0, color="k", lw=0.8, ls="--")
    a1.set_yticks(np.arange(len(M)) + 0.5)
    a1.set_yticklabels(names, fontsize=6)
    a1.set_title("all units" + ("" if label in (None, "all") else f" · {label}") + " (sorted by peak time)", fontsize=9)
    a2.plot(peth.t, np.nanmean(M, axis=0), color="k", lw=1.2)
    a2.axvline(0, color="0.3", lw=0.8, ls="--")
    a2.set_xlabel(f"Time from segment {peth.align} (s)")
    a2.set_ylabel("Mean z", fontsize=8)
    fig.colorbar(im, ax=[a1, a2], pad=0.01, fraction=0.03,
                 label="z vs whole recording" if units == "z" else "z over time (row-normalised)")


def plot_raster_peth(fig, det, groups, windows, group, align="start", pre_s=5.0, post_s=5.0, bin_s=0.25,
                     label=None, smooth_bins=1):
    seg = sa.segments_for_plot(windows)
    if label not in (None, "all"):
        seg = seg[seg["label"] == label]
    if seg.empty:
        return _empty(fig, "no behaviour segments (epochs mode needed)")
    al = {"start": seg["start_s"], "end": seg["end_s"], "center": (seg["start_s"] + seg["end_s"]) / 2}[align].to_numpy()
    order = np.argsort(al)
    seg, al = seg.iloc[order], al[order]
    t = det.group_times({group: groups[group]})[group] / det.fs
    cmap = _label_colors(seg["label"])
    fig.clear()
    a1, a2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    edges = np.arange(-pre_s, post_s + bin_s / 2, bin_s)
    H = np.full((len(al), len(edges) - 1), np.nan)
    for k, (a, (_, s)) in enumerate(zip(al, seg.iterrows())):
        i0, i1 = np.searchsorted(t, [a - pre_s, a + post_s])
        sp_ = t[i0:i1] - a
        a1.plot(sp_, np.full(len(sp_), k), "|", ms=3, color=cmap[s["label"]], mew=0.7)
        if align != "center":
            other = (s["end_s"] if align == "start" else s["start_s"]) - a
            if -pre_s <= other <= post_s:
                a1.plot([other], [k], "|", ms=5, color="r", mew=1.2)
        if a - pre_s >= 0 and a + post_s <= det.n_samples / det.fs:
            H[k] = np.histogram(sp_, bins=edges)[0] / bin_s
    a1.axvline(0, color="0.3", lw=0.8, ls="--")
    a1.set_ylim(len(al) - 0.5, -0.5)
    a1.set_ylabel("Epoch (in time order)")
    a1.set_title(f"{group}", fontsize=9, pad=22)
    m = np.nanmean(H, axis=0) if np.isfinite(H).any() else np.zeros(len(edges) - 1)
    n_ok = np.sum(np.isfinite(H), axis=0)
    sem = np.nanstd(H, axis=0, ddof=1) / np.sqrt(np.maximum(n_ok, 1)) if len(al) > 1 and np.isfinite(H).any() else 0 * m
    if smooth_bins > 1:
        k_ = np.ones(smooth_bins) / smooth_bins
        m, sem = np.convolve(m, k_, "same"), np.convolve(sem, k_, "same")
    c = (edges[:-1] + edges[1:]) / 2
    a2.plot(c, m, color="k", lw=1.2)
    a2.fill_between(c, m - sem, m + sem, color="k", alpha=0.2, lw=0)
    a2.axvline(0, color="0.3", lw=0.8, ls="--")
    a2.set_ylabel("Rate (Hz)")
    a2.set_xlabel(f"Time from segment {align} (s)")
    a2.set_xlim(-pre_s, post_s)
    for lab, col in cmap.items():
        a1.plot([], [], "|", color=col, label=f"{lab} (n={(seg['label'] == lab).sum()})")
    a1.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)


def plot_unit_label_scatter(fig, result, metric="rate_hz", max_panels=3):
    r = result.rates[result.rates["kind"] == "unit"]
    labels = sorted(r["label"].unique())
    if r.empty or len(labels) < 2:
        return _empty(fig, "needs at least 2 labels and sorted units")
    piv = r.pivot_table(index="group", columns="label", values=metric, aggfunc="mean")
    table = getattr(result.det, "unit_table", None)
    typ = dict(zip(table["unit"], table["neuron_type"])) if table is not None else {}
    ref, others = labels[0], labels[1:1 + max_panels]
    fig.clear()
    fig.set_size_inches(min(11.0, 4.6 * len(others) + 0.8), 4.8)
    axes = np.atleast_1d(fig.subplots(1, len(others)))
    for ax, lab in zip(axes, others):
        d = piv[[ref, lab]].dropna()
        for t_, col in TYPE_COLORS.items():
            sel = [typ.get(u) == t_ for u in d.index]
            if any(sel):
                ax.scatter(d[ref][sel], d[lab][sel], s=34, color=col, edgecolor="k", lw=0.4, label=t_)
        hi = d.to_numpy().max() * 1.08 if len(d) else 1
        lo = 0 if metric != "rate_z" else (d.to_numpy().min() * 1.08 if len(d) else -1)
        ax.plot([lo, hi], [lo, hi], color="0.5", ls="--", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        up = int((d[lab] > d[ref]).sum())
        ax.set_title(f"{lab} vs {ref}: {up} up / {len(d) - up} down", fontsize=8)
        ax.set_xlabel(f"{ref} ({metric})")
        ax.set_ylabel(f"{lab} ({metric})")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()


def save_unit_report(units, path, segments=None, only_passed=False, log=print):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    u = units.curated() if only_passed else units
    if not u.names:
        raise ValueError("No unit to report.")
    with PdfPages(path) as pdf:
        for fn in (lambda f: plot_unit_metrics(f, u), lambda f: plot_unit_templates(f, u),
                   lambda f: plot_unit_similarity(f, u), lambda f: plot_population_rates(f, u, segments)):
            fig = Figure(figsize=(11, 8))
            fn(fig)
            pdf.savefig(fig)
        for i, name in enumerate(u.names):
            fig = Figure(figsize=(11, 8.5))
            plot_unit_summary(fig, u, name, segments)
            pdf.savefig(fig)
            if i % 5 == 0:
                log(f"  report: {i + 1}/{len(u.names)} units")
    return path

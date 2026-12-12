from __future__ import annotations

import itertools
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats as st

from . import core

ANALYSES = ["lfp_power", "multiunit", "single_units", "phase_locking", "cross_frequency_coupling", "spectrogram",
            "autocorrelogram_bursting", "population_decoder", "tracking", "spatial_firing", "neural_trajectories"]
_NAME_RE = re.compile(r"^(?P<rec>.+?)_(?P<an>" + "|".join(ANALYSES) + r")_(?P<stamp>\d{8}-\d{4})(?:_\d+)?$")
SKIP_FILES = ("spectra_per_window",)
BEHAV_SPEED_MOVING = 2.0
N_PERM = 20000
SETTING_KEYS_CHECKED = ("mode", "labels", "epoch_type", "window_s", "interval", "bands", "fps", "bin_s", "model", "merge_ms",
                        "block_s", "n_surrogates", "alpha", "phase_band", "amp_band", "lfp_source", "pad_s")


@dataclass
class Collection:
    master: Path
    index: pd.DataFrame = None
    tables: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    mice: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    settings_check: pd.DataFrame = None


def read_groups_file(master) -> dict:
    p = Path(master) / "groups.csv"
    if not p.exists():
        return {}
    try:
        d = pd.read_csv(p)
        d.columns = [c.strip().lower() for c in d.columns]
        return dict(zip(d["mouse"].astype(str), d["group"].astype(str)))
    except Exception:
        return {}


def find_exports(master) -> pd.DataFrame:
    master = Path(master)
    rows = []
    for mdir in sorted(p for p in master.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        for fc in mdir.rglob("for_coding"):
            if not fc.is_dir():
                continue
            m = _NAME_RE.match(fc.parent.name)
            if not m:
                continue
            rows.append(dict(mouse=mdir.name, analysis=m["an"], recording=m["rec"], stamp=m["stamp"],
                             export=fc.parent.name, path=str(fc.parent), mtime=fc.parent.stat().st_mtime,
                             n_files=len(list(fc.glob("*.csv")))))
    if not rows:
        return pd.DataFrame(columns=["mouse", "analysis", "recording", "stamp", "export", "path", "mtime", "n_files"])
    return pd.DataFrame(rows).sort_values(["mouse", "analysis", "stamp", "mtime"]).reset_index(drop=True)


def _read_csv(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def _flat(d, prefix=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: d}


def collect(master, groups: dict | None = None, which: str = "latest", log=print) -> Collection:
    master = Path(master)
    col = Collection(master=master)
    idx = find_exports(master)
    if idx.empty:
        raise ValueError(f"No exports found below {master}. Each mouse folder must contain the folders created by the suite "
                         "(<recording>_<analysis>_<date>/for_coding).")
    idx["used"] = True
    if which == "latest":
        for (m, a), g in idx.groupby(["mouse", "analysis"]):
            keep = g.sort_values(["stamp", "mtime"]).index[-1]
            idx.loc[g.index.difference([keep]), "used"] = False
            if len(g) > 1:
                col.warnings.append(f"{m}: {len(g)} exports of '{a}': only the newest ({idx.loc[keep, 'export']}) is used.")
    col.index = idx
    col.mice = sorted(idx["mouse"].unique())
    gf = {**read_groups_file(master), **(groups or {})}
    col.groups = {m: str(gf.get(m, "all")) for m in col.mice}
    used = idx[idx["used"]]
    parts: dict = {}
    for _, r in used.iterrows():
        fc = Path(r["path"]) / "for_coding"
        for f in sorted(fc.glob("*.csv")):
            if f.stem in SKIP_FILES:
                continue
            df = _read_csv(f)
            if df is None or df.empty:
                continue
            if "group" in df.columns:
                df = df.rename(columns={"group": "unit_group"})
            df.insert(0, "analysis", r["analysis"])
            df.insert(0, "mouse_group", col.groups[r["mouse"]])
            df.insert(0, "mouse", r["mouse"])
            if which == "all":
                df.insert(3, "variant", r["stamp"])
            parts.setdefault((r["analysis"], f.stem), []).append(df)
        sj = fc / "settings.json"
        if not sj.exists():
            sj = fc / "params.json"
        if sj.exists():
            try:
                col.settings[(r["mouse"], r["analysis"])] = json.loads(sj.read_text(encoding="utf-8"))
            except Exception:
                pass
    for k, lst in parts.items():
        col.tables[k] = pd.concat(lst, ignore_index=True, sort=False)
    log(f"Collected {len(used)} exports from {len(col.mice)} mice -> {len(col.tables)} merged tables.")
    _check_consistency(col)
    return col


def _check_consistency(col: Collection):
    rows = []
    for an in sorted({a for _, a in col.settings}):
        flat = {m: _flat(s) for (m, a), s in col.settings.items() if a == an}
        keys = sorted({k for d in flat.values() for k in d})
        for k in keys:
            if k.split(".")[-1] not in SETTING_KEYS_CHECKED and k.split(".")[0] not in SETTING_KEYS_CHECKED:
                continue
            vals = {m: json.dumps(d.get(k), default=str) for m, d in flat.items()}
            if len(set(vals.values())) > 1:
                rows.append(dict(analysis=an, setting=k, **{m: v for m, v in vals.items()}))
                col.warnings.append(f"'{an}': setting '{k}' differs between mice.")
    col.settings_check = pd.DataFrame(rows)
    for (an, stem), df in col.tables.items():
        if "label" in df.columns and df["mouse"].nunique() > 1:
            labs = df.groupby("mouse")["label"].agg(lambda s: tuple(sorted(set(map(str, s)))))
            if labs.nunique() > 1:
                col.warnings.append(f"'{an}/{stem}': labels differ between mice ({dict(labs)}).")
    missing = [(m, a) for m in col.mice for a in sorted(col.index["analysis"].unique())
               if not ((col.index["mouse"] == m) & (col.index["analysis"] == a) & col.index["used"]).any()]
    for m, a in missing:
        col.warnings.append(f"{m}: no '{a}' export (that mouse is simply absent from this analysis).")
    gs = pd.Series(col.groups).value_counts()
    if len(gs) > 1 and (gs < 3).any():
        col.warnings.append("Some groups have fewer than 3 mice: group tests are almost meaningless there.")


SPECS = [
    dict(id="lfp_rel_power", title="LFP relative band power", analysis=["lfp_power"], file="bands_long", keys=["region", "band"],
         value="rel_power", null=None),
    dict(id="lfp_abs_power", title="LFP absolute band power (log10 uV2)", analysis=["lfp_power"], file="bands_long",
         keys=["region", "band"], value="abs_power_uV2", log10=True, null=None),
    dict(id="lfp_peak_hz", title="LFP peak frequency in band (Hz)", analysis=["lfp_power"], file="bands_long",
         keys=["region", "band"], value="peak_hz", null=None),
    dict(id="rate_hz", title="Firing rate per unit / channel (Hz)", analysis=["multiunit", "single_units"], file="rates_long",
         keys=["analysis", "kind", "region"], value="rate_per_member_hz", null=None),
    dict(id="rate_fold", title="Firing rate, fold of the recording mean", analysis=["multiunit", "single_units"],
         file="rates_long", keys=["analysis", "kind", "region"], value="rate_fold", null=1.0),
    dict(id="ppc", title="Spike-LFP phase locking (PPC)", analysis=["phase_locking"], file="stats",
         keys=["lfp_source", "band", "spike_region", "kind"], value="ppc", null=0.0),
    dict(id="frac_locked", title="Fraction of significantly locked units", analysis=["phase_locking"], file="stats",
         keys=["lfp_source", "band", "spike_region", "kind"], value="locked", frac=True, null=None),
    dict(id="mi", title="Cross-frequency coupling (modulation index)", analysis=["cross_frequency_coupling"], file="cfc_stats",
         keys=["lfp_source", "phase_band", "amp_band"], value="mi", null=None),
    dict(id="mi_z", title="Cross-frequency coupling (z vs surrogates)", analysis=["cross_frequency_coupling"], file="cfc_stats",
         keys=["lfp_source", "phase_band", "amp_band"], value="mi_z", null=0.0),
    dict(id="cfc_trig_depth", title="CFC: depth of the fast amplitude around slow-wave peaks (% of mean)", analysis=["cross_frequency_coupling"],
         file="cfc_triggered_per_epoch", keys=["lfp_source", "phase_band", "amp_band"], value="trig_depth_pct", null=0.0),
    dict(id="band_change_db", title="Spectrogram band change vs baseline (dB)", analysis=["spectrogram"],
         file="band_change_summary", keys=["lfp_source", "band"], value="change_db_mean", null=0.0),
    dict(id="burst_frac", title="Fraction of spikes in bursts", analysis=["autocorrelogram_bursting"], file="bursting_stats",
         keys=["kind", "region"], value="burst_frac", null=None),
    dict(id="royer_bi", title="Royer bursting index", analysis=["autocorrelogram_bursting"], file="bursting_stats",
         keys=["kind", "region"], value="royer_bi", null=None),
    dict(id="theta_index", title="Spike-train theta index", analysis=["autocorrelogram_bursting"], file="bursting_stats",
         keys=["kind", "region"], value="theta_index", null=None),
    dict(id="isi_cv2", title="ISI CV2 (irregularity)", analysis=["autocorrelogram_bursting"], file="bursting_stats",
         keys=["kind", "region"], value="isi_cv2", null=None),
    dict(id="skaggs_info", title="Spatial information (bits/spike)", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="info_bits_spike", null=None),
    dict(id="spatial_sparsity", title="Spatial sparsity", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="sparsity", null=None),
    dict(id="spatial_stability", title="Place-map stability (split-half r)", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="stability", null=None),
    dict(id="hd_mvl", title="Head-direction tuning (MVL)", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="mvl", null=None),
    dict(id="speed_score", title="Speed score", analysis=["spatial_firing"], file="spatial_stats", keys=["region", "kind"],
         value="speed_score", null=0.0),
    dict(id="peak_rate_hz", title="Spatial analysis: peak rate of the map (Hz, raw)", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="peak_rate_hz", null=None),
    dict(id="mean_rate_spatial_hz", title="Spatial analysis: mean rate (Hz, raw)", analysis=["spatial_firing"], file="spatial_stats",
         keys=["region", "kind"], value="mean_rate_hz", null=None),
    dict(id="remap_map_corr", title="Remapping: map correlation between labels", analysis=["spatial_firing"], file="remapping",
         keys=["region", "kind"], value="spatial_corr", null=None),
    dict(id="remap_ratio", title="Remapping: map correlation / lower within-label stability (1 = no remapping)",
         analysis=["spatial_firing"], file="remapping", keys=["region", "kind"], value="remap_ratio", null=None,
         derive=lambda d: d.assign(remap_ratio=d["spatial_corr"] / np.fmin(d["stability_a"], d["stability_b"]).where(lambda z: z > 0))),
    dict(id="remap_peak_shift", title="Remapping: shift of the peak (cm)", analysis=["spatial_firing"], file="remapping",
         keys=["region", "kind"], value="peak_shift_cm", null=None),
    dict(id="remap_rate_index", title="Remapping: rate index (B-A)/(A+B)", analysis=["spatial_firing"], file="remapping",
         keys=["region", "kind"], value="mean_rate_index", null=0.0),
    dict(id="traj_pr", title="Trajectories: participation ratio (effective dimensions)", analysis=["neural_trajectories"],
         file="trajectory_dimensionality", keys=[], value="participation_ratio", null=None, derive=lambda d: d[d["label"] != "all"]),
    dict(id="traj_neural_speed", title="Trajectories: neural speed (PC units / s)", analysis=["neural_trajectories"],
         file="trajectory_geometry", keys=[], value="neural_speed", null=None),
    dict(id="traj_dispersion", title="Trajectories: dispersion (RMS distance from the epoch mean)", analysis=["neural_trajectories"],
         file="trajectory_geometry", keys=[], value="dispersion", null=None),
    dict(id="traj_tangling", title="Trajectories: tangling", analysis=["neural_trajectories"], file="trajectory_geometry",
         keys=[], value="tangling", null=None),
    dict(id="traj_sep_distance", title="Trajectories: distance between label centroids", analysis=["neural_trajectories"],
         file="trajectory_separation", keys=[], value="distance_raw", null=None),
    dict(id="traj_sep_matched", title="Trajectories: distance between label centroids, speed-matched bins",
         analysis=["neural_trajectories"], file="trajectory_separation", keys=[], value="distance_matched", null=None),
    dict(id="traj_alignment", title="Trajectories: subspace alignment index between labels (1 = same dimensions)",
         analysis=["neural_trajectories"], file="trajectory_overlap", keys=[], value="alignment_index", null=None,
         derive=lambda d: d.assign(label=d["subspace_of"].astype(str) + " -> " + d["variance_of"].astype(str))),
    dict(id="traj_decode_r2", title="Trajectories: behaviour decoded from the latent space (cross-validated R2)",
         analysis=["neural_trajectories"], file="trajectory_decoding", keys=["behaviour"], value="r2",
         null=None, derive=lambda d: d[d["features"].astype(str).str.startswith("latent") & (d["label"] != "all")]),
    dict(id="traj_decode_r2_units", title="Trajectories: behaviour decoded from all units (cross-validated R2)",
         analysis=["neural_trajectories"], file="trajectory_decoding", keys=["behaviour"], value="r2",
         null=None, derive=lambda d: d[(d["features"].astype(str) == "all_units") & (d["label"] != "all")]),
    dict(id="cyc_tangling", title="Cycle-locked trajectories: tangling Q (median)", analysis=["neural_trajectories"],
         file="cycle_stage_metrics", keys=[], value="tangling_median", null=None),
    dict(id="cyc_divergence", title="Cycle-locked trajectories: divergence D (median)", analysis=["neural_trajectories"],
         file="cycle_stage_metrics", keys=[], value="divergence_median", null=None),
    dict(id="cyc_translation", title="Cycle-locked trajectories: translation index (loops stacked = > 0)", analysis=["neural_trajectories"],
         file="cycle_stage_metrics", keys=[], value="translation_index", null=None, derive=lambda d: d[d["stage"] == d["stage"].max()]),
    dict(id="cyc_loop_radius", title="Cycle-locked trajectories: loop radius", analysis=["neural_trajectories"],
         file="cycle_stage_metrics", keys=[], value="loop_radius", null=None),
    dict(id="cyc_stage_distance", title="Cycle-locked trajectories: distance first vs last stage, excess over noise",
         analysis=["neural_trajectories"], file="cycle_distance", keys=[], value="excess_over_noise", null=0.0,
         derive=lambda d: d[(d["stage_a"] == 1) & (d["stage_b"] == d["stage_b"].max())]),
    dict(id="cyc_label_distance", title="Cycle-locked trajectories: distance between labels, excess over noise",
         analysis=["neural_trajectories"], file="cycle_label_distance", keys=[], value="excess_over_noise", null=0.0),
    dict(id="cyc_overlap", title="Cycle-locked trajectories: subspace overlap first -> last stage", analysis=["neural_trajectories"],
         file="cycle_overlap", keys=[], value="overlap", null=None,
         derive=lambda d: d[(d["reference_stage"] == 1) & (d["compared_stage"] == d["compared_stage"].max())]),
    dict(id="cell_fraction", title="Fraction of place / head-direction cells", analysis=["spatial_firing"],
         file="cell_type_counts", keys=["region", "kind", "cell type"], value="fraction", null=None),
]


def _ordered(s: pd.Series) -> list:
    return [x for x in pd.unique(s.dropna().astype(str))]


def _group_order(col: Collection) -> list:
    out = []
    for m in col.mice:
        if col.groups[m] not in out:
            out.append(col.groups[m])
    return out


def mouse_table(col: Collection, spec: dict) -> pd.DataFrame:
    parts = [col.tables.get((a, spec["file"])) for a in spec["analysis"]]
    parts = [p for p in parts if p is not None]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True, sort=False)
    v = spec["value"]
    if v not in df.columns and not spec.get("derive"):
        return pd.DataFrame()
    df = df.copy()
    if spec.get("derive"):
        df = spec["derive"](df)
    if "label" not in df.columns:
        df["label"] = (df["label_a"].astype(str) + " vs " + df["label_b"].astype(str)) if {"label_a", "label_b"} <= set(df.columns) else "all"
    if spec.get("frac"):
        df[v] = df[v].map(lambda x: float(str(x).lower() in ("true", "1", "1.0")) if pd.notna(x) else np.nan)
    if v not in df.columns:
        return pd.DataFrame()
    df[v] = pd.to_numeric(df[v], errors="coerce")
    if spec.get("log10"):
        df[v] = np.log10(df[v].where(df[v] > 0))
    keys = [k for k in spec["keys"] if k in df.columns]
    if "variant" in df.columns:
        keys = ["variant", *keys]
    for k in keys:
        df[k] = df[k].astype(str)
    df["label"] = df["label"].astype(str)
    g = df.dropna(subset=[v]).groupby(["mouse", "mouse_group", "label", *keys], sort=False)[v]
    out = g.agg(value="mean", n_obs="count").reset_index()
    out.insert(0, "metric", spec["id"])
    return out


def _sem(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def _perm_between(a, b, rng) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pool = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    from math import comb
    total = comb(na + nb, na)
    if total <= N_PERM:
        idx = np.array(list(itertools.combinations(range(na + nb), na)))
        m = np.ones((len(idx), na + nb), bool)
        m[np.arange(len(idx))[:, None], idx] = False
        d = np.abs(np.array([pool[~r].mean() - pool[r].mean() for r in m]))
        return float((np.sum(d >= obs - 1e-12)) / len(d))
    cnt = 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        cnt += abs(pool[:na].mean() - pool[na:].mean()) >= obs - 1e-12
    return float((cnt + 1) / (N_PERM + 1))


def _perm_paired(d, rng, null=0.0) -> float:
    d = np.asarray(d, float) - null
    n = len(d)
    obs = abs(d.mean())
    if n <= 15:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        m = np.abs((signs * d).mean(1))
        return float(np.sum(m >= obs - 1e-12) / len(m))
    cnt = 0
    for _ in range(N_PERM):
        cnt += abs((rng.choice([-1, 1], n) * d).mean()) >= obs - 1e-12
    return float((cnt + 1) / (N_PERM + 1))


def _hedges(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((b.mean() - a.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))) if sp > 0 else np.nan


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(fn(*a, **k)[1])
        except Exception:
            return np.nan


def compare(mt: pd.DataFrame, group_order: list, null=None, seed: int = 0, min_n: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    meta = {"metric", "mouse", "mouse_group", "label", "value", "n_obs"}
    keys = [c for c in mt.columns if c not in meta]
    desc, tests = [], []
    combos = [((), mt)] if not keys else list(mt.groupby(keys, sort=False))
    for kv, sub in combos:
        kd = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
        labels = _ordered(sub["label"])
        groups = [g for g in group_order if g in set(sub["mouse_group"])]

        def vals(g, l):
            s = sub[(sub["mouse_group"] == g) & (sub["label"] == l)]
            return s.set_index("mouse")["value"]
        for g in groups:
            for l in labels:
                x = vals(g, l)
                if len(x):
                    desc.append(dict(metric=mt["metric"].iloc[0], **kd, mouse_group=g, label=l, n_mice=len(x), mean=x.mean(),
                                     sem=_sem(x), sd=x.std(ddof=1) if len(x) > 1 else np.nan, median=x.median(),
                                     min=x.min(), max=x.max()))
                if null is not None and len(x) >= min_n:
                    tests.append(dict(metric=mt["metric"].iloc[0], **kd, test="vs_reference_value", mouse_group_a=g, mouse_group_b="",
                                      label_a=l, label_b="", n_a=len(x), n_b=0, mean_a=x.mean(), mean_b=null, diff=x.mean() - null,
                                      effect=(x.mean() - null) / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan, effect_name="dz",
                                      p=_perm_paired(x.values, rng, null), p_param=_quiet(st.ttest_1samp, x, null),
                                      p_rank=_quiet(st.wilcoxon, x - null)))

        for l in labels:
            for ga, gb in itertools.combinations(groups, 2):
                a, b = vals(ga, l), vals(gb, l)
                if len(a) >= 2 and len(b) >= 2:
                    tests.append(dict(metric=mt["metric"].iloc[0], **kd, test="between_groups", mouse_group_a=ga, mouse_group_b=gb,
                                      label_a=l, label_b=l, n_a=len(a), n_b=len(b), mean_a=a.mean(), mean_b=b.mean(),
                                      diff=b.mean() - a.mean(), effect=_hedges(a, b), effect_name="hedges_g",
                                      p=_perm_between(a, b, rng), p_param=_quiet(st.ttest_ind, a, b, equal_var=False),
                                      p_rank=_quiet(st.mannwhitneyu, a, b)))

        for g in groups:
            for la, lb in itertools.combinations(labels, 2):
                a, b = vals(g, la), vals(g, lb)
                both = a.index.intersection(b.index)
                if len(both) >= min_n:
                    d = (b[both] - a[both]).values
                    tests.append(dict(metric=mt["metric"].iloc[0], **kd, test="between_labels", mouse_group_a=g, mouse_group_b=g,
                                      label_a=la, label_b=lb, n_a=len(both), n_b=len(both), mean_a=a[both].mean(),
                                      mean_b=b[both].mean(), diff=d.mean(), effect=d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
                                      effect_name="dz", p=_perm_paired(d, rng), p_param=_quiet(st.ttest_rel, b[both], a[both]),
                                      p_rank=_quiet(st.wilcoxon, d)))

        for la, lb in itertools.combinations(labels, 2):
            dd = {}
            for g in groups:
                a, b = vals(g, la), vals(g, lb)
                both = a.index.intersection(b.index)
                if len(both) >= 2:
                    dd[g] = (b[both] - a[both])
            for ga, gb in itertools.combinations(list(dd), 2):
                x, y = dd[ga], dd[gb]
                tests.append(dict(metric=mt["metric"].iloc[0], **kd, test="group_x_label", mouse_group_a=ga, mouse_group_b=gb,
                                  label_a=la, label_b=lb, n_a=len(x), n_b=len(y), mean_a=x.mean(), mean_b=y.mean(),
                                  diff=y.mean() - x.mean(), effect=_hedges(x, y), effect_name="hedges_g",
                                  p=_perm_between(x, y, rng), p_param=_quiet(st.ttest_ind, x, y, equal_var=False),
                                  p_rank=_quiet(st.mannwhitneyu, x, y)))
    d = pd.DataFrame(desc)
    t = pd.DataFrame(tests)
    if len(t):
        t["q_fdr"] = np.nan
        for _, ix in t.groupby("test").groups.items():
            t.loc[ix, "q_fdr"] = core.benjamini_hochberg(t.loc[ix, "p"].values)
        t["significant"] = t["q_fdr"] < 0.05
    return d, t


def _epoch_windows(col: Collection, mouse: str) -> pd.DataFrame:
    for (an, stem), df in col.tables.items():
        if df is None or "mouse" not in df.columns:
            continue
        d = df[df["mouse"] == mouse]
        if d.empty or "label" not in d.columns:
            continue
        if stem in ("epochs", "epochs_used") and {"start_s", "end_s"} <= set(d.columns):
            return d[["label", "start_s", "end_s"]].drop_duplicates().astype({"label": str})
    for (an, stem), df in col.tables.items():
        if stem == "windows" and {"start_s_since_led", "end_s_since_led"} <= set(df.columns):
            d = df[df["mouse"] == mouse]
            if len(d):
                return d.rename(columns={"start_s_since_led": "start_s", "end_s_since_led": "end_s"})[
                    ["label", "start_s", "end_s"]].drop_duplicates().astype({"label": str})
    return pd.DataFrame(columns=["label", "start_s", "end_s"])


def behaviour_table(col: Collection, log=print) -> pd.DataFrame:
    tf = col.tables.get(("tracking", "tracking_per_frame"))
    if tf is None:
        return pd.DataFrame()
    rows = []
    for m, d in tf.groupby("mouse", sort=False):
        d = d.sort_values("t_s")
        t = d["t_s"].values
        x, y = d["x_cm"].values, d["y_cm"].values
        sp = d["speed_cm_s"].values
        hd = d["head_direction_deg"].values if "head_direction_deg" in d else np.full(len(d), np.nan)
        dt = np.r_[np.diff(t), np.nan]
        dt = np.where((dt > 0) & (dt < 0.5), dt, np.nan)
        xlo, xhi = np.nanpercentile(x, [1, 99])
        ylo, yhi = np.nanpercentile(y, [1, 99])
        cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
        center = (np.abs(x - cx) <= (xhi - xlo) / 4) & (np.abs(y - cy) <= (yhi - ylo) / 4)
        ew = _epoch_windows(col, m)
        wins = [(str(r.label), r.start_s, r.end_s) for r in ew.itertuples()] or [("whole", -np.inf, np.inf)]
        if ew.empty:
            col.warnings.append(f"{m}: epochs not found in the exports, behaviour computed on the whole tracked period.")
        dd = np.degrees(np.abs(np.angle(np.exp(1j * np.radians(np.r_[np.diff(hd), np.nan])))))
        for lab in dict.fromkeys(w[0] for w in wins):
            mask = np.zeros(len(t), bool)
            for l, a, b in wins:
                if l == lab:
                    mask |= (t >= a) & (t < b)
            dur = np.nansum(dt[mask])
            if dur < 1:
                continue
            ok = mask & np.isfinite(sp)
            dist = np.nansum(sp[ok] * dt[ok])
            gx = np.floor((x[mask] - xlo) / 5).astype(int)
            gy = np.floor((y[mask] - ylo) / 5).astype(int)
            nx, ny = max(1, int(np.ceil((xhi - xlo) / 5))), max(1, int(np.ceil((yhi - ylo) / 5)))
            cover = len({(a, b) for a, b in zip(gx, gy) if 0 <= a < nx and 0 <= b < ny}) / (nx * ny) * 100
            rows.append(dict(mouse=m, mouse_group=col.groups.get(m, "all"), label=lab, time_s=dur,
                             distance_cm_per_min=dist / dur * 60, mean_speed_cm_s=np.nanmean(sp[ok]),
                             pct_time_moving=100 * np.nansum(dt[ok & (sp > BEHAV_SPEED_MOVING)]) / np.nansum(dt[ok]),
                             pct_time_center=100 * np.nansum(dt[mask & center]) / dur, pct_arena_visited=cover,
                             mean_abs_turn_deg_s=np.nanmean(dd[mask] / dt[mask]) if np.isfinite(dt[mask]).any() else np.nan))
    return pd.DataFrame(rows)


BEHAV_METRICS = {"distance_cm_per_min": "Distance travelled (cm/min)", "mean_speed_cm_s": "Mean speed (cm/s)",
                 "pct_time_moving": f"Time moving (> {BEHAV_SPEED_MOVING:g} cm/s, %)",
                 "pct_time_center": "Time in the central 25% of the arena (%)", "pct_arena_visited": "Arena visited (% of 5 cm bins)",
                 "mean_abs_turn_deg_s": "Head turning rate (deg/s)"}


def decoder_table(col: Collection) -> pd.DataFrame:
    rows = []
    for (m, a), s in col.settings.items():
        d = s.get("decoder") if a == "population_decoder" else None
        if d and "balanced_accuracy" in d:
            rows.append(dict(mouse=m, mouse_group=col.groups.get(m, "all"), label="all", value=d["balanced_accuracy"],
                             n_obs=d.get("n_samples", 1), chance=d.get("chance_balanced", np.nan), p_perm_mouse=d.get("p_perm", np.nan)))
    return pd.DataFrame(rows)


@dataclass
class GroupResult:
    col: Collection
    mouse_tables: dict = field(default_factory=dict)
    titles: dict = field(default_factory=dict)
    desc: pd.DataFrame = None
    tests: pd.DataFrame = None
    behaviour: pd.DataFrame = None
    correlations: pd.DataFrame = None
    group_order: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def analyse(col: Collection, seed: int = 0, log=print) -> GroupResult:
    res = GroupResult(col=col, group_order=_group_order(col), warnings=list(col.warnings))
    nulls = {}
    for sp in SPECS:
        mt = mouse_table(col, sp)
        if len(mt):
            res.mouse_tables[sp["id"]] = mt
            res.titles[sp["id"]] = sp["title"]
            nulls[sp["id"]] = sp.get("null")
    bt = behaviour_table(col, log)
    res.behaviour = bt
    if len(bt):
        for k, title in BEHAV_METRICS.items():
            mt = bt[["mouse", "mouse_group", "label", k]].rename(columns={k: "value"}).dropna()
            mt.insert(0, "metric", f"behaviour_{k}")
            mt["n_obs"] = 1
            res.mouse_tables[f"behaviour_{k}"] = mt
            res.titles[f"behaviour_{k}"] = "Behaviour: " + title
            nulls[f"behaviour_{k}"] = None
    dt = decoder_table(col)
    if len(dt):
        mt = dt.drop(columns=["chance", "p_perm_mouse"]).assign(metric="decoder_balanced_accuracy")
        res.mouse_tables["decoder_balanced_accuracy"] = mt
        res.titles["decoder_balanced_accuracy"] = "Population decoder: balanced accuracy (label decoded from the population)"
        nulls["decoder_balanced_accuracy"] = float(np.nanmean(dt["chance"])) if dt["chance"].notna().any() else 0.5
    descs, tests = [], []
    for mid, mt in res.mouse_tables.items():
        d, t = compare(mt, res.group_order, nulls.get(mid), seed)
        descs.append(d)
        tests.append(t)
    res.desc = pd.concat([d for d in descs if len(d)], ignore_index=True, sort=False) if any(len(d) for d in descs) else pd.DataFrame()
    res.tests = pd.concat([t for t in tests if len(t)], ignore_index=True, sort=False) if any(len(t) for t in tests) else pd.DataFrame()
    res.correlations = behaviour_ephys_correlations(res)
    n_mice = len(col.mice)
    if n_mice < 5:
        res.warnings.append(f"Only {n_mice} mice: a paired permutation test cannot give p below {2 / 2 ** n_mice:.3g} and a 3 vs 3 group test "
                            "not below 0.1, so nothing can survive FDR. Read effect sizes and the individual mice, not only the stars.")
    log(f"Group analysis: {len(res.mouse_tables)} metrics, {0 if res.tests.empty else len(res.tests)} tests.")
    return res


def behaviour_ephys_correlations(res: GroupResult, min_mice: int = 5) -> pd.DataFrame:
    bt = res.behaviour
    if bt is None or bt.empty or len(res.col.mice) < min_mice:
        return pd.DataFrame()
    rows = []
    for mid, mt in res.mouse_tables.items():
        if mid.startswith("behaviour_") or mid == "decoder_balanced_accuracy":
            continue
        keys = [c for c in mt.columns if c not in ("metric", "mouse", "mouse_group", "label", "value", "n_obs")]
        for kv, sub in (mt.groupby(keys, sort=False) if keys else [((), mt)]):
            kd = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
            for lab, s2 in sub.groupby("label"):
                for bk in ("mean_speed_cm_s", "pct_time_moving"):
                    j = s2.merge(bt[bt["label"] == lab][["mouse", bk]], on="mouse").dropna(subset=["value", bk])
                    if len(j) >= min_mice and j["value"].nunique() > 1 and j[bk].nunique() > 1:
                        r, p = st.spearmanr(j["value"], j[bk])
                        rows.append(dict(metric=mid, **kd, label=lab, behaviour=bk, n_mice=len(j), spearman_r=r, p=p))
    d = pd.DataFrame(rows)
    if len(d):
        d["q_fdr"] = core.benjamini_hochberg(d["p"].values)
    return d


def _stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def plot_metric(fig, res: GroupResult, mid: str, max_panels: int = 12):
    mt = res.mouse_tables[mid]
    keys = [c for c in mt.columns if c not in ("metric", "mouse", "mouse_group", "label", "value", "n_obs")]
    combos = list(mt.groupby(keys, sort=False)) if keys else [((), mt)]
    combos = combos[:max_panels]
    n = len(combos)
    nc = min(n, 4)
    nr = int(np.ceil(n / nc))
    fig.set_size_inches(3.4 * nc + 0.6, 3.2 * nr + 0.8)
    axs = fig.subplots(nr, nc, squeeze=False)
    groups = res.group_order
    cols = {g: f"C{i}" for i, g in enumerate(groups)}
    tests = res.tests if res.tests is not None and len(res.tests) else pd.DataFrame()
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, (kv, sub) in zip(axs.ravel(), combos):
        kd = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
        labels = _ordered(sub["label"])
        gs = [g for g in groups if g in set(sub["mouse_group"])]
        w = 0.7 / max(len(gs), 1)
        pos = {}
        for gi, g in enumerate(gs):
            for li, lab in enumerate(labels):
                pos[(g, lab)] = li + (gi - (len(gs) - 1) / 2) * w
        rng = np.random.default_rng(1)
        for g in gs:
            s = sub[sub["mouse_group"] == g]
            for m, sm in s.groupby("mouse"):
                xs = [pos[(g, l)] for l in sm["label"] if (g, l) in pos]
                if len(xs) > 1:
                    ax.plot(xs, sm.set_index("label").loc[[l for l in labels if l in set(sm["label"])], "value"], color=cols[g],
                            lw=0.6, alpha=0.35, zorder=1)
            for lab in labels:
                v = s[s["label"] == lab]["value"].values
                if not len(v):
                    continue
                x0 = pos[(g, lab)]
                ax.scatter(x0 + rng.uniform(-w / 5, w / 5, len(v)), v, s=26, color=cols[g], alpha=.8, edgecolor="white", lw=.5, zorder=3)
                ax.errorbar([x0], [v.mean()], yerr=[_sem(v)] if len(v) > 1 else None, color="black", marker="_", ms=16, mew=2,
                            capsize=4, lw=1.4, zorder=4)

        if len(tests):
            q = tests[(tests["metric"] == mid) & (tests["test"] == "between_groups")]
            for k, v in kd.items():
                q = q[q[k].astype(str) == str(v)] if k in q else q
            top = sub["value"].max()
            rng_y = (sub["value"].max() - sub["value"].min()) or abs(top) or 1
            for r in q.itertuples():
                s = _stars(r.q_fdr)
                if s and (r.mouse_group_a, r.label_a) in pos and (r.mouse_group_b, r.label_a) in pos:
                    xa, xb = pos[(r.mouse_group_a, r.label_a)], pos[(r.mouse_group_b, r.label_a)]
                    yy = top + 0.06 * rng_y
                    ax.plot([xa, xb], [yy, yy], color="black", lw=.8)
                    ax.text((xa + xb) / 2, yy, s, ha="center", va="bottom", fontsize=10)
            if len(labels) > 1:
                ql = tests[(tests["metric"] == mid) & (tests["test"] == "between_labels")]
                for k, v in kd.items():
                    ql = ql[ql[k].astype(str) == str(v)] if k in ql else ql
                txt = [f"{r.mouse_group_a}: {r.label_a} vs {r.label_b} {_stars(r.q_fdr)}" for r in ql.itertuples() if _stars(r.q_fdr)]
                if txt:
                    ax.text(0.02, 0.98, "\n".join(txt[:4]), transform=ax.transAxes, va="top", fontsize=7, color="#444")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center", fontsize=8)
        ax.set_title(" | ".join(map(str, kd.values())) or res.titles.get(mid, mid), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        nulls = {"rate_fold": 1.0, "ppc": 0.0, "mi_z": 0.0, "band_change_db": 0.0, "speed_score": 0.0}
        if mid in nulls:
            ax.axhline(nulls[mid], color="#999", lw=.7, ls=":")
    axs[0, 0].set_ylabel(res.titles.get(mid, mid), fontsize=8)
    if len(groups) > 1:
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], marker="o", ls="", color=cols[g]) for g in groups], groups, loc="upper right", fontsize=8,
                   title="group", frameon=False)
    fig.suptitle(f"{res.titles.get(mid, mid)}  -  dots = mice (lines join the same mouse), black = mean ± SEM of mice", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def plot_overview(fig, res: GroupResult):
    t = res.tests
    if t is None or t.empty:
        ax = fig.subplots()
        ax.text(.5, .5, "No tests available (need >= 3 mice per label comparison)", ha="center")
        ax.axis("off")
        return
    kind = "between_groups" if (t["test"] == "between_groups").any() else "between_labels"
    q = t[t["test"] == kind].copy()
    keycols = [c for c in q.columns if c not in {"metric", "test", "mouse_group_a", "mouse_group_b", "label_a", "label_b", "n_a", "n_b",
                                                   "mean_a", "mean_b", "diff", "effect", "effect_name", "p", "p_param", "p_rank",
                                                   "q_fdr", "significant"}]
    q["row"] = (q["metric"] + " " + q[keycols].fillna("").astype(str).agg(" ".join, axis=1)).str.strip() if keycols else q["metric"]
    q["col"] = (q["mouse_group_a"] + " vs " + q["mouse_group_b"]) + (" | " + q["label_a"] + (" vs " + q["label_b"] if kind == "between_labels" else ""))
    piv = q.pivot_table(index="row", columns="col", values="effect", aggfunc="first")
    qq = q.pivot_table(index="row", columns="col", values="q_fdr", aggfunc="first")
    piv = piv.iloc[:60]
    fig.set_size_inches(1.6 + 1.5 * piv.shape[1], 1.2 + 0.28 * len(piv))
    ax = fig.subplots()
    lim = np.nanmax(np.abs(piv.values)) or 1
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=6)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = qq.values[i, j] if i < qq.shape[0] else np.nan
            if np.isfinite(v):
                ax.text(j, i, _stars(v), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="effect size (g / dz); stars q<.05/.01/.001", shrink=.8)
    ax.set_title("Effect sizes of all metrics (" + ("group difference, second minus first group" if kind == "between_groups"
                                                     else "label difference, second minus first label") + ")", fontsize=9)
    fig.tight_layout()


def mean_place_maps(col: Collection, scale: str = "norm") -> dict:
    pm = col.tables.get(("spatial_firing", "place_maps"))
    if pm is None or pm.empty:
        return {}
    out = {}
    for (mg, lab), d in pm.groupby(["mouse_group", "label"], sort=False):
        per_mouse = {}
        for m, dm in d.groupby("mouse"):
            units = []
            for _, du in dm.groupby("unit_group" if "unit_group" in dm else "mouse"):
                z = du.pivot_table(index="y_cm", columns="x_cm", values="rate_hz", aggfunc="first")
                a = z.to_numpy(float)
                if scale == "norm":
                    pk = np.nanmax(a) if np.isfinite(a).any() else np.nan
                    a = a / pk if np.isfinite(pk) and pk > 0 else a * np.nan
                units.append(pd.DataFrame(a, index=z.index, columns=z.columns))
            if units:
                stack = np.stack([u.to_numpy() for u in units])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mm = np.nanmean(stack, axis=0)
                per_mouse[m] = pd.DataFrame(mm, index=units[0].index, columns=units[0].columns)
        if per_mouse:
            idx = sorted(set().union(*[set(v.index) for v in per_mouse.values()]))
            cols = sorted(set().union(*[set(v.columns) for v in per_mouse.values()]))
            arr = np.stack([v.reindex(index=idx, columns=cols).to_numpy() for v in per_mouse.values()])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean = np.nanmean(arr, axis=0)
            out[(str(mg), str(lab))] = (np.array(cols), np.array(idx), mean, len(per_mouse), per_mouse)
    return out


def group_spectra(res) -> pd.DataFrame:
    df = res.col.tables.get(("lfp_power", "spectra_mean"))
    if df is None or df.empty:
        return pd.DataFrame()
    key = ["mouse_group", "label", "region", "frequency_hz"]
    per_mouse = df.groupby(["mouse", *key], sort=False)["psd_mean_uV2_per_hz"].mean().reset_index()
    out = per_mouse.groupby(key, sort=False)["psd_mean_uV2_per_hz"].agg(mean="mean", sem=_sem, n_mice="count").reset_index()
    return out.rename(columns={"mean": "psd_mean_uV2_per_hz", "sem": "psd_sem_uV2_per_hz"})


def plot_group_spectra(fig, res: GroupResult, log_y: bool = True):
    sp = group_spectra(res)
    if sp.empty:
        ax = fig.subplots()
        ax.text(.5, .5, "no LFP spectra in the exports", ha="center")
        ax.axis("off")
        return
    labels, regions = _ordered(sp["label"]), _ordered(sp["region"])
    groups = [g for g in res.group_order if g in set(sp["mouse_group"])]
    fig.set_size_inches(4.2 * len(regions) + 1, 3.2 * len(labels) + 0.8)
    axs = fig.subplots(len(labels), len(regions), squeeze=False)
    colors = matplotlib.colormaps["tab10"].colors
    for i, lab in enumerate(labels):
        for j, reg in enumerate(regions):
            ax = axs[i, j]
            for k, g in enumerate(groups):
                q = sp[(sp["label"] == lab) & (sp["region"] == reg) & (sp["mouse_group"] == g)]
                if q.empty:
                    continue
                f, m, s = q["frequency_hz"].to_numpy(), q["psd_mean_uV2_per_hz"].to_numpy(), q["psd_sem_uV2_per_hz"].fillna(0).to_numpy()
                ax.plot(f, m, color=colors[k % 10], label=f"{g} (n = {int(q['n_mice'].iloc[0])})")
                ax.fill_between(f, np.maximum(m - s, 1e-12), m + s, color=colors[k % 10], alpha=0.25, lw=0)
            if log_y:
                ax.set_yscale("log")
            ax.set_xlim(0, 100)
            ax.set_title(f"{reg} · {lab}", fontsize=8)
            ax.set_xlabel("Hz", fontsize=7)
            ax.set_ylabel("uV2/Hz", fontsize=7)
            ax.tick_params(labelsize=6)
            if i == 0 and j == 0:
                ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()


def plot_group_place_maps(fig, res: GroupResult, scale: str = "norm"):
    mp = mean_place_maps(res.col, scale)
    if not mp:
        ax = fig.subplots()
        ax.text(.5, .5, "no place maps in the exports", ha="center")
        ax.axis("off")
        return
    groups = [g for g in res.group_order if any(k[0] == g for k in mp)]
    labels = _ordered(pd.Series([k[1] for k in mp]))
    fig.set_size_inches(2.8 * len(labels) + 1.2, 2.7 * len(groups) + 0.8)
    axs = fig.subplots(len(groups), len(labels), squeeze=False)
    vmax = max(np.nanmax(v[2]) for v in mp.values() if np.isfinite(v[2]).any()) if scale == "raw" else 1.0
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad(cm(0.0))
    im = None
    for i, g in enumerate(groups):
        for j, lab in enumerate(labels):
            ax = axs[i, j]
            if (g, lab) not in mp:
                ax.axis("off")
                continue
            x, y, m, n, _ = mp[(g, lab)]
            dx = (x[1] - x[0]) / 2 if len(x) > 1 else 1
            dy = (y[1] - y[0]) / 2 if len(y) > 1 else 1
            im = ax.imshow(m, cmap=cm, vmin=0, vmax=vmax, extent=(x[0] - dx, x[-1] + dx, y[-1] + dy, y[0] - dy), interpolation="nearest")
            ax.set_title(f"{g} · {lab} (n = {n} mice)", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))
    if im is not None:
        cax = fig.add_axes([0.93, 0.3, 0.015, 0.4])
        fig.colorbar(im, cax=cax).set_label("fraction of peak" if scale == "norm" else "Hz", fontsize=7)
    fig.suptitle("Mean place map over mice (" + ("each unit normalised to its peak" if scale == "norm" else "raw rate") + ")", fontsize=9)

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import core, spikes as sa
from .core import SEGMENT

SORTING_DIRNAME = "sorting"
UNITS_FILE = "units.npz"
REC_DIRNAME = "rec_4ch"

DEFAULT_N_CHANNELS = 4
DEFAULT_POSITIONS = [(0, 0), (20, 0), (0, 20), (20, 20)]
DEFAULT_CONTACT_RADIUS = 5

DEFAULT_MS5 = {
    "scheme": "2", "detect_threshold": 4.6, "detect_sign": -1, "detect_time_radius_msec": 1.5,
    "snippet_T1": 20, "snippet_T2": 20, "npca_per_channel": 8, "npca_per_subdivision": 15,
    "snippet_mask_radius": 20, "scheme1_detect_channel_radius": 50,
    "scheme2_phase1_detect_channel_radius": 50, "scheme2_detect_channel_radius": 30,
    "scheme2_max_num_snippets_per_training_batch": 1000, "whiten": False, "filter": False,
    "delete_temporary_recording": True, "pool_engine": "process", "n_jobs": 1, "chunk_duration": "1s",
    "progress_bar": False, "mp_context": None, "max_threads_per_worker": 1,
}
DEFAULT_THRESHOLDS = {"snr_min": 3.0, "isi_viol_max": 0.01, "presence_min": 0.9, "amp_cutoff_max": 0.2}
DEFAULT_FS_WIDTH_MS = 0.3
DEFAULT_FS_RATE_HZ = 10.0
ISI_THRESHOLD_MS = 1.5
WAVE_PRE_MS, WAVE_POST_MS = 1.0, 2.0
N_SNIPPETS = 100
MAX_CCG_SPIKES = 100_000


def sorting_root(mouse_dir) -> Path:
    return core.resolve_mouse_dir(mouse_dir) / "processed" / SORTING_DIRNAME


def sorting_dir(mouse_dir, region) -> Path:
    return sorting_root(mouse_dir) / region


def find_saved_sorting(mouse_dir) -> list[Path]:
    root = sorting_root(mouse_dir)
    return sorted(p.parent for p in root.glob(f"*/{UNITS_FILE}")) if root.is_dir() else []


def _spike_recording(mouse_dir):
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    spike_dir = core.find_processed_spike(mouse_dir)
    if spike_dir is None:
        raise FileNotFoundError(f"No spike recording found: expected {mouse_dir / 'processed' / 'spike'}")
    rec = core.load_recording(spike_dir)
    chans = [str(c) for c in rec.channel_ids]
    meta, _ = core.load_metadata(spike_dir)
    return rec, chans, core.channel_regions(chans, meta)


def load_region_recording(mouse_dir, region):
    rec, chans, regions = _spike_recording(mouse_dir)
    sel = [c for c in chans if regions.get(c, "other") == region]
    if not sel:
        raise ValueError(f"No channel is assigned to '{region}'. Regions found: "
                         f"{sorted(set(regions.get(c, 'other') for c in chans))}")
    ids = {str(c): c for c in rec.channel_ids}
    return rec.select_channels([ids[c] for c in sel]), sel


def parse_positions(text: str) -> np.ndarray:
    pts = []
    for part in text.replace("\n", ";").split(";"):
        part = part.strip()
        if part:
            xy = [float(v) for v in part.replace(" ", ",").split(",") if v.strip()]
            if len(xy) != 2:
                raise ValueError(f"Position '{part}': use x,y")
            pts.append(xy)
    if not pts:
        raise ValueError("No channel position given.")
    return np.array(pts, dtype=float)


def add_probe_geometry(recording, positions, contact_radius=DEFAULT_CONTACT_RADIUS):
    from probeinterface import Probe
    positions = np.asarray(positions, dtype=float)
    n_channels = recording.get_num_channels()
    if len(positions) < n_channels:
        raise ValueError(f"{len(positions)} positions given for {n_channels} channels.")
    probe = Probe(ndim=2, si_units="um")
    probe.set_contacts(positions=positions[:n_channels], shapes="circle",
                       shape_params={"radius": contact_radius})
    probe.set_device_channel_indices(np.arange(n_channels))
    return recording.set_probe(probe)


def select_top_channels(recording, n_channels=DEFAULT_N_CHANNELS, duration_s=60.0, n_chunks=12,
                        percentile=99.95):
    fs = float(recording.get_sampling_frequency())
    n = recording.get_num_frames(segment_index=SEGMENT)
    chunk = int(min(n, max(1, round(duration_s / n_chunks * fs))))
    starts = np.unique(np.linspace(0, n - chunk, n_chunks).astype(int))
    x = np.concatenate([recording.get_traces(start_frame=int(s), end_frame=int(s + chunk),
                                             segment_index=SEGMENT) for s in starts])
    score = np.percentile(np.abs(x), percentile, axis=0)
    k = min(n_channels, recording.get_num_channels())
    keep = np.sort(np.argsort(score)[::-1][:k])
    ids = [recording.channel_ids[i] for i in keep]
    return recording.select_channels(ids), [str(i) for i in ids], score


def _save_binary(rec, folder: Path, log=print):
    if folder.exists():
        shutil.rmtree(folder)
    kw = dict(folder=folder, dtype="float32", n_jobs=1, chunk_duration="1s", progress_bar=False)
    try:
        return rec.save(format="binary_folder", **kw)
    except (ValueError, TypeError) as e:
        log(f"  (binary_folder not accepted: {e}; trying 'binary')")
        if folder.exists():
            shutil.rmtree(folder)
        return rec.save(format="binary", **kw)


def prepare_recording(mouse_dir, region, *, n_channels=DEFAULT_N_CHANNELS, channels=None, whiten=True,
                      positions=None, log=print):
    import spikeinterface.preprocessing as spre
    out = sorting_dir(mouse_dir, region)
    out.mkdir(parents=True, exist_ok=True)
    rec, region_chans = load_region_recording(mouse_dir, region)
    fs = float(rec.get_sampling_frequency())
    log(f"[{region}] {len(region_chans)} channels: {region_chans} | {fs:.1f} Hz | "
        f"{rec.get_num_frames(segment_index=SEGMENT) / fs / 60:.2f} min")
    if whiten:
        log("Whitening the recording ...")
        rec = spre.whiten(rec, dtype="float32")
    scores = None
    if channels:
        missing = [c for c in channels if c not in region_chans]
        if missing:
            raise ValueError(f"Channels {missing} are not in {region}: {region_chans}")
        ids = {str(c): c for c in rec.channel_ids}
        sel = [c for c in region_chans if c in channels]
        rec4 = rec.select_channels([ids[c] for c in sel])
    else:
        rec4, sel, scores = select_top_channels(rec, n_channels)
        log("Channel scores (99.95th |amplitude|): "
            + ", ".join(f"{c}={s:.2f}" for c, s in zip(region_chans, scores)))
    log(f"Channels sorted: {sel}")
    pos = np.asarray(positions if positions is not None else DEFAULT_POSITIONS, dtype=float)
    rec4 = add_probe_geometry(rec4, pos)
    log("Writing the selected recording (float32) ...")
    rec4 = _save_binary(rec4, out / REC_DIRNAME, log)
    return rec4, sel, scores


def run_mountainsort(rec4, out_dir, params=None, log=print):
    import spikeinterface.sorters as sorters

    p = dict(DEFAULT_MS5)
    p.update(params or {})
    log("Running MountainSort5 (this can take several minutes) ...")
    log("  " + ", ".join(f"{k}={v}" for k, v in p.items() if k in
                         ("scheme", "detect_threshold", "detect_sign", "npca_per_channel")))
    return sorters.run_sorter("mountainsort5", rec4, remove_existing_folder=True,
                              folder=Path(out_dir), **p)


def _compute_core(an):
    an.compute("random_spikes", method="uniform", max_spikes_per_unit=500)
    an.compute("waveforms", ms_before=WAVE_PRE_MS, ms_after=WAVE_POST_MS)
    an.compute("templates")
    an.compute("noise_levels")
    an.compute("correlograms", window_ms=100.0, bin_ms=1.0)
    an.compute("template_similarity")


def find_and_merge(sorting, rec4, log=print):
    from spikeinterface import create_sorting_analyzer
    if sorting.get_num_units() < 2:
        return sorting, []
    try:
        an = create_sorting_analyzer(sorting, rec4, format="memory")
        _compute_core(an)
        try:
            from spikeinterface.curation import compute_merge_unit_groups
            groups = compute_merge_unit_groups(an, preset="similarity_correlograms", resolve_graph=True)
        except ImportError:
            from spikeinterface.curation import get_potential_auto_merge
            groups = get_potential_auto_merge(an, preset="similarity_correlograms", resolve_graph=True)
        if not groups:
            log("No merge groups identified.")
            return sorting, []
        log(f"Merging {len(groups)} group(s) of likely duplicates: {[list(map(str, g)) for g in groups]}")
        merged = an.merge_units(groups)
        return merged.sorting, [[str(u) for u in g] for g in groups]
    except Exception as e:
        log(f"WARNING: automatic merge skipped ({type(e).__name__}: {e}). "
            "Most likely numba is missing (pip install numba). Continuing WITHOUT merging: "
            "check the 'Template similarity' view and merge by hand in Phy if needed.")
        return sorting, []


@dataclass
class UnitSet:
    mouse: str
    fs: float
    n_samples: int
    names: list
    regions: dict
    times: dict
    amps: dict
    templates: dict
    template_std: dict
    snippets: dict
    t_ms: np.ndarray
    unit_channels: dict
    table: pd.DataFrame
    params: dict = field(default_factory=dict)
    amp_unit: str = "σ"

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def channels(self) -> list:
        return sorted({c for v in self.unit_channels.values() for c in v})

    @property
    def unit_table(self) -> pd.DataFrame:
        return self.table

    def group_times(self, groups: dict) -> dict:
        out = {}
        for g, spec in groups.items():
            arrs = [self.times[self.names[i]] for i in spec["idx"]]
            if not arrs:
                out[g] = np.zeros(0, np.int64)
            else:
                out[g] = arrs[0] if len(arrs) == 1 else np.sort(np.concatenate(arrs))
        return out

    @property
    def passed_names(self) -> list:
        ok = set(self.table.loc[self.table["passed"], "unit"])
        return [n for n in self.names if n in ok]

    def subset(self, names) -> "UnitSet":
        names = [n for n in self.names if n in set(names)]
        return UnitSet(
            mouse=self.mouse, fs=self.fs, n_samples=self.n_samples, names=names,
            regions={n: self.regions[n] for n in names}, times={n: self.times[n] for n in names},
            amps={n: self.amps[n] for n in names}, templates={n: self.templates[n] for n in names},
            template_std={n: self.template_std[n] for n in names}, snippets={n: self.snippets[n] for n in names},
            t_ms=self.t_ms, unit_channels={n: self.unit_channels[n] for n in names},
            table=self.table[self.table["unit"].isin(names)].reset_index(drop=True),
            params=dict(self.params), amp_unit=self.amp_unit)

    def curated(self) -> "UnitSet":
        return self.subset(self.passed_names)

    def apply_curation(self, thresholds=None, fs_width_ms=DEFAULT_FS_WIDTH_MS, fs_rate_hz=DEFAULT_FS_RATE_HZ):
        if self.params.get("manual"):
            raise ValueError("This set was curated by hand in Phy: thresholds are not applied to it. "
                             "Re-run the sorting to start again from the automatic result.")
        thr = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.table = apply_thresholds(self.table, thr, fs_width_ms, fs_rate_hz)
        self.params.update({"thresholds": thr, "fs_width_ms": fs_width_ms, "fs_rate_hz": fs_rate_hz})

    def save(self, out_dir) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrs = {"t_ms": np.asarray(self.t_ms, np.float32)}
        for i, n in enumerate(self.names):
            arrs[f"times_{i}"] = np.asarray(self.times[n], np.int64)
            arrs[f"amps_{i}"] = np.asarray(self.amps[n], np.float32)
            arrs[f"tpl_{i}"] = np.asarray(self.templates[n], np.float32)
            arrs[f"std_{i}"] = np.asarray(self.template_std[n], np.float32)
            arrs[f"snip_{i}"] = np.asarray(self.snippets[n], np.float32)
        info = {"mouse": self.mouse, "fs": self.fs, "n_samples": self.n_samples, "names": self.names,
                "regions": self.regions, "unit_channels": self.unit_channels, "amp_unit": self.amp_unit,
                "params": self.params, "table": json.loads(self.table.to_json(orient="records"))}
        arrs["info"] = np.array(json.dumps(info, default=str))
        np.savez_compressed(out_dir / UNITS_FILE, **arrs)
        region = self.params.get("region", "units")
        self.table.to_csv(out_dir / f"{self.mouse}_{region}_units_types.csv", index=False)
        return out_dir

    @staticmethod
    def load(path) -> "UnitSet":
        path = Path(path)
        if path.is_dir():
            path = path / UNITS_FILE
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        names = [str(n) for n in info["names"]]
        table = pd.DataFrame(info["table"])
        if len(table):
            table["unit"] = table["unit"].astype(str)
            table["passed"] = table["passed"].astype(bool)
        return UnitSet(
            mouse=info["mouse"], fs=info["fs"], n_samples=info["n_samples"], names=names,
            regions=info["regions"], times={n: z[f"times_{i}"] for i, n in enumerate(names)},
            amps={n: z[f"amps_{i}"] for i, n in enumerate(names)},
            templates={n: z[f"tpl_{i}"] for i, n in enumerate(names)},
            template_std={n: z[f"std_{i}"] for i, n in enumerate(names)},
            snippets={n: z[f"snip_{i}"] for i, n in enumerate(names)},
            t_ms=z["t_ms"], unit_channels=info["unit_channels"], table=table, params=info["params"],
            amp_unit=info.get("amp_unit", "σ"))

    @staticmethod
    def combine(sets) -> "UnitSet":
        sets = list(sets)
        if not sets:
            raise ValueError("Nothing to combine.")
        first = sets[0]
        names = [n for s in sets for n in s.names]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate unit names: two sets of the same region?")
        merged = lambda attr: {k: v for s in sets for k, v in getattr(s, attr).items()}
        tables = [s.table for s in sets if len(s.table)]
        return UnitSet(
            mouse=first.mouse, fs=first.fs, n_samples=first.n_samples, names=names,
            regions=merged("regions"), times=merged("times"), amps=merged("amps"),
            templates=merged("templates"), template_std=merged("template_std"), snippets=merged("snippets"),
            t_ms=first.t_ms, unit_channels=merged("unit_channels"),
            table=pd.concat(tables, ignore_index=True) if tables else first.table.iloc[0:0],
            params={"regions": sorted({s.params.get("region", "?") for s in sets})}, amp_unit=first.amp_unit)


def classify_cell_types(width_ms, rate_hz, fs_width_ms=DEFAULT_FS_WIDTH_MS, fs_rate_hz=DEFAULT_FS_RATE_HZ):
    width, rate = np.asarray(width_ms, float), np.asarray(rate_hz, float)
    out = np.where((width < fs_width_ms) & (rate > fs_rate_hz), "FS", "RS")
    return np.where(np.isnan(width), "NA", out)


def apply_thresholds(table: pd.DataFrame, thr: dict, fs_width_ms=DEFAULT_FS_WIDTH_MS,
                     fs_rate_hz=DEFAULT_FS_RATE_HZ) -> pd.DataFrame:
    t = table.copy()
    if len(t) == 0:
        for c, v in (("passed", False), ("fail_reasons", ""), ("neuron_type", "")):
            t[c] = pd.Series(dtype=type(v))
        return t
    ok = pd.DataFrame({
        "snr": t["snr"] > thr["snr_min"],
        "isi": t["isi_viol_frac"] < thr["isi_viol_max"],
        "presence": t["presence_ratio"] > thr["presence_min"],
        "amp_cutoff": t["amplitude_cutoff"] < thr["amp_cutoff_max"],
    }).fillna(False).astype(bool)
    t["passed"] = ok.all(axis=1).to_numpy()
    t["fail_reasons"] = ok.apply(lambda r: "; ".join(k for k in ok.columns if not r[k]), axis=1).to_numpy()
    t["neuron_type"] = classify_cell_types(t["width_ms"], t["rate_hz"], fs_width_ms, fs_rate_hz)
    return t


def _empty_unit_set(mouse, fs, n, region, params, amp_unit) -> UnitSet:
    cols = ["unit", "unit_id", "region", "best_channel", "n_spikes", "rate_hz", "snr", "isi_viol_frac",
            "isi_hill", "presence_ratio", "amplitude_cutoff", "width_ms", "half_width_ms", "neuron_type",
            "passed", "fail_reasons"]
    return UnitSet(mouse=mouse, fs=fs, n_samples=n, names=[], regions={}, times={}, amps={}, templates={},
                   template_std={}, snippets={}, t_ms=np.zeros(0), unit_channels={},
                   table=pd.DataFrame(columns=cols), params=params, amp_unit=amp_unit)


def build_unit_set(sorting, rec4, *, mouse, region, channel_names, thresholds=None,
                   fs_width_ms=DEFAULT_FS_WIDTH_MS, fs_rate_hz=DEFAULT_FS_RATE_HZ, amp_unit="σ",
                   params=None, apply_curation_thresholds=True, log=print) -> UnitSet:
    from spikeinterface import create_sorting_analyzer
    fs = float(rec4.get_sampling_frequency())
    n_samples = rec4.get_num_frames(segment_index=SEGMENT)
    thr = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    params = {**(params or {}), "region": region, "thresholds": thr, "fs_width_ms": fs_width_ms,
              "fs_rate_hz": fs_rate_hz}
    if sorting.get_num_units() == 0:
        log("No unit found.")
        return _empty_unit_set(mouse, fs, n_samples, region, params, amp_unit)

    log("Computing waveforms, templates, amplitudes and quality metrics ...")
    an = create_sorting_analyzer(sorting, rec4, format="memory")
    _compute_core(an)
    an.compute("spike_amplitudes")

    qm = an.compute("quality_metrics", metric_names=["snr", "presence_ratio", "amplitude_cutoff"]).get_data()
    try:
        tm = an.compute("template_metrics").get_data()
    except Exception as e:
        log(f"WARNING: template metrics failed ({e}); spike width unavailable, all units become 'NA'.")
        tm = pd.DataFrame(index=qm.index)

    unit_ids = list(an.sorting.unit_ids)
    sv = an.sorting.to_spike_vector()
    try:
        amps_all = np.asarray(an.get_extension("spike_amplitudes").get_data(), dtype=np.float32)
        if len(amps_all) != len(sv):
            raise ValueError("amplitude / spike count mismatch")
    except Exception as e:
        log(f"WARNING: spike amplitudes unavailable ({e}).")
        amps_all = None

    ext_t = an.get_extension("templates")
    T = np.asarray(ext_t.get_data(operator="average"), dtype=np.float32)
    try:
        S = np.asarray(ext_t.get_data(operator="std"), dtype=np.float32)
    except Exception:
        S = np.zeros_like(T)
    ms_before = float(ext_t.params.get("ms_before", WAVE_PRE_MS) or WAVE_PRE_MS)
    t_ms = (np.arange(T.shape[1]) - int(round(ms_before * fs / 1000.0))) / fs * 1e3
    wf_ext = an.get_extension("waveforms")

    isi_thr = ISI_THRESHOLD_MS * 1e-3 * fs
    qm, tm = qm.reindex(unit_ids), tm.reindex(unit_ids)
    names = [f"{region}-{u}" for u in unit_ids]
    times, amps, tpl, std, snip, uch, rows = {}, {}, {}, {}, {}, {}, []
    for k, u in enumerate(unit_ids):
        name = names[k]
        m = sv["unit_index"] == k
        t = sv["sample_index"][m].astype(np.int64)
        times[name] = t
        amps[name] = amps_all[m] if amps_all is not None else np.zeros(0, np.float32)
        tpl[name], std[name] = T[k], S[k]
        uch[name] = list(channel_names)
        try:
            W = np.asarray(wf_ext.get_waveforms_one_unit(u, force_dense=True), dtype=np.float32)
            snip[name] = W[np.linspace(0, len(W) - 1, min(N_SNIPPETS, len(W))).astype(int)] if len(W) else W
        except Exception:
            snip[name] = np.zeros((0, T.shape[1], T.shape[2]), np.float32)
        best = int(np.argmax(np.max(np.abs(T[k]), axis=0)))
        n = len(t)
        row = {
            "unit": name, "unit_id": str(u), "region": region, "best_channel": channel_names[best],
            "n_spikes": n, "rate_hz": n / (n_samples / fs),
            "snr": qm["snr"].iloc[k] if "snr" in qm else np.nan,
            "isi_viol_frac": float(np.sum(np.diff(t) < isi_thr)) / max(n, 1),
            "isi_hill": qm["isi_violations_ratio"].iloc[k] if "isi_violations_ratio" in qm else np.nan,
            "presence_ratio": qm["presence_ratio"].iloc[k] if "presence_ratio" in qm else np.nan,
            "amplitude_cutoff": qm["amplitude_cutoff"].iloc[k] if "amplitude_cutoff" in qm else np.nan,
            "width_ms": tm["peak_to_valley"].iloc[k] * 1000 if "peak_to_valley" in tm else np.nan,
            "half_width_ms": tm["half_width"].iloc[k] * 1000 if "half_width" in tm else np.nan,
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    for c in tm.columns:
        if c not in table.columns:
            table[c] = tm[c].to_numpy()
    table = apply_thresholds(table, thr, fs_width_ms, fs_rate_hz)
    if not apply_curation_thresholds:
        table["passed"], table["fail_reasons"] = True, ""
        params["manual"] = True
    uset = UnitSet(mouse=mouse, fs=fs, n_samples=n_samples, names=names, regions={n: region for n in names},
                   times=times, amps=amps, templates=tpl, template_std=std, snippets=snip, t_ms=t_ms,
                   unit_channels=uch, table=table, params=params, amp_unit=amp_unit)
    log(f"{len(names)} units; {int(table['passed'].sum())} pass the criteria"
        + ("" if apply_curation_thresholds else " (manual curation: all kept)"))
    return uset


def _numpy_sorting(uset: UnitSet, fs: float):
    from spikeinterface.core import NumpySorting
    ids = [int(uset.table.loc[uset.table["unit"] == n, "unit_id"].iloc[0]) for n in uset.names]
    d = {i: uset.times[n] for i, n in zip(ids, uset.names)}
    make = getattr(NumpySorting, "from_unit_dict", None) or NumpySorting.from_dict
    return make(d, sampling_frequency=fs)


def save_region(mouse_dir, uset: UnitSet, log=print) -> Path:
    out = sorting_dir(mouse_dir, uset.params["region"])
    uset.save(out)
    try:
        cur = uset.curated()
        if cur.names:
            folder = out / "curated_sorting" / "sorting"
            if folder.exists():
                shutil.rmtree(folder)
            folder.parent.mkdir(parents=True, exist_ok=True)
            _numpy_sorting(cur, uset.fs).save(folder=folder)
    except Exception as e:
        log(f"(SpikeInterface copy of the curated sorting not written: {e})")
    log(f"Saved to {out}")
    return out


def run_sorting(mouse_dir, region, *, n_channels=DEFAULT_N_CHANNELS, channels=None, whiten=True,
                positions=None, ms5=None, auto_merge=True, thresholds=None,
                fs_width_ms=DEFAULT_FS_WIDTH_MS, fs_rate_hz=DEFAULT_FS_RATE_HZ, log=print) -> UnitSet:
    mouse_dir = core.resolve_mouse_dir(mouse_dir)
    out = sorting_dir(mouse_dir, region)
    rec4, sel, _ = prepare_recording(mouse_dir, region, n_channels=n_channels, channels=channels,
                                     whiten=whiten, positions=positions, log=log)
    sorting = run_mountainsort(rec4, out / "ms5_output", ms5, log)
    log(f"Detected {sorting.get_num_units()} units: "
        + ", ".join(f"{u}={len(sorting.get_unit_spike_train(u)):,}" for u in sorting.unit_ids))
    groups = []
    if auto_merge:
        sorting, groups = find_and_merge(sorting, rec4, log)
    params = {"selected_channels": sel, "whiten": whiten, "n_channels": n_channels,
              "positions": np.asarray(positions if positions is not None else DEFAULT_POSITIONS).tolist(),
              "ms5": {**DEFAULT_MS5, **(ms5 or {})}, "auto_merge": auto_merge, "merge_groups": groups,
              "manual": False}
    uset = build_unit_set(sorting, rec4, mouse=mouse_dir.name, region=region, channel_names=sel,
                          thresholds=thresholds, fs_width_ms=fs_width_ms, fs_rate_hz=fs_rate_hz,
                          amp_unit="σ" if whiten else "µV", params=params, log=log)
    save_region(mouse_dir, uset, log)
    return uset


def load_unit_sets(mouse_dir) -> dict[str, UnitSet]:
    return {p.name: UnitSet.load(p) for p in find_saved_sorting(mouse_dir)}


def phy_dir(mouse_dir, region) -> Path:
    return sorting_dir(mouse_dir, region) / "phy"


def export_phy(mouse_dir, uset: UnitSet, log=print) -> Path:
    from spikeinterface import create_sorting_analyzer
    from spikeinterface.exporters import export_to_phy
    region = uset.params["region"]
    cur = uset.curated()
    if not cur.names:
        raise ValueError("No unit passed the criteria: nothing to export.")
    rec4 = core.load_recording(sorting_dir(mouse_dir, region) / REC_DIRNAME)
    an = create_sorting_analyzer(_numpy_sorting(cur, uset.fs), rec4, format="memory")
    an.compute("random_spikes", method="uniform", max_spikes_per_unit=500)
    an.compute("waveforms", ms_before=WAVE_PRE_MS, ms_after=WAVE_POST_MS)
    an.compute("templates")
    an.compute("noise_levels")
    an.compute("spike_amplitudes")
    an.compute("principal_components", n_components=5, mode="by_channel_local")
    out = phy_dir(mouse_dir, region)
    export_to_phy(an, output_folder=out, remove_if_exists=True, add_quality_metrics=False, add_template_metrics=False)
    log(f"Phy export written to {out}\nOpen it with:  phy template-gui {out / 'params.py'}\n"
        "Curate (split / merge / label 'noise'), SAVE in Phy, then click 'Import from Phy'.")
    return out


def import_phy(mouse_dir, region, exclude_groups=("noise",), thresholds=None,
               fs_width_ms=DEFAULT_FS_WIDTH_MS, fs_rate_hz=DEFAULT_FS_RATE_HZ, log=print) -> UnitSet:
    from spikeinterface.extractors import PhySortingExtractor
    out = sorting_dir(mouse_dir, region)
    if not (phy_dir(mouse_dir, region) / "params.py").exists():
        raise FileNotFoundError(f"No Phy export in {phy_dir(mouse_dir, region)}: export first.")
    prev = UnitSet.load(out) if (out / UNITS_FILE).exists() else None
    rec4 = core.load_recording(out / REC_DIRNAME)
    sorting = PhySortingExtractor(phy_dir(mouse_dir, region), exclude_cluster_groups=list(exclude_groups) or None)
    log(f"Phy curation: {sorting.get_num_units()} units kept (excluded groups: {list(exclude_groups)})")
    sel = (prev.params.get("selected_channels") if prev else None) or [str(c) for c in rec4.channel_ids]
    params = {k: v for k, v in (prev.params if prev else {}).items()
              if k in ("selected_channels", "whiten", "n_channels", "positions", "ms5", "auto_merge")}
    params["merge_groups"] = (prev.params.get("merge_groups", []) if prev else [])
    uset = build_unit_set(sorting, rec4, mouse=core.resolve_mouse_dir(mouse_dir).name, region=region,
                          channel_names=sel, thresholds=thresholds, fs_width_ms=fs_width_ms,
                          fs_rate_hz=fs_rate_hz, amp_unit=prev.amp_unit if prev else "σ", params=params,
                          apply_curation_thresholds=False, log=log)
    save_region(mouse_dir, uset, log)
    return uset


def isi_histogram(times, fs, max_ms=50.0, bin_ms=0.5):
    isi = np.diff(times) / fs * 1e3
    edges = np.arange(0, max_ms + bin_ms, bin_ms)
    h, _ = np.histogram(isi, bins=edges)
    frac = float(np.mean(isi < ISI_THRESHOLD_MS)) if len(isi) else np.nan
    return (edges[:-1] + edges[1:]) / 2, h, frac


def correlogram(t1, t2, fs, window_ms=50.0, bin_ms=1.0, auto=False, max_spikes=MAX_CCG_SPIKES, seed=0):
    w = int(round(window_ms * 1e-3 * fs))
    edges = np.linspace(-window_ms, window_ms, int(round(2 * window_ms / bin_ms)) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    if len(t1) == 0 or len(t2) == 0:
        return centers, np.zeros(len(centers))
    ref = t1
    if len(ref) > max_spikes:
        ref = ref[np.sort(np.random.default_rng(seed).choice(len(ref), max_spikes, replace=False))]
    lo = np.searchsorted(t2, ref - w, side="left")
    hi = np.searchsorted(t2, ref + w, side="right")
    n = hi - lo
    total = int(n.sum())
    if total == 0:
        return centers, np.zeros(len(centers))
    i1 = np.repeat(np.arange(len(ref)), n)
    offs = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    d = t2[lo[i1] + offs] - ref[i1]
    if auto:
        d = d[d != 0]
    h, _ = np.histogram(d / fs * 1e3, bins=edges)
    return centers, h / (len(ref) * bin_ms * 1e-3)


def template_similarity(units: UnitSet):
    names = units.names
    if not names:
        return names, np.zeros((0, 0))
    X = np.stack([units.templates[n].ravel() for n in names]).astype(float)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = X @ X.T
    reg = np.array([units.regions[n] for n in names])
    S[reg[:, None] != reg[None, :]] = np.nan
    return names, S


def build_unit_groups(units: UnitSet, exclude=(), celltype_groups: bool = True) -> dict:
    exclude = set(exclude)
    unknown = exclude - set(units.names)
    if unknown:
        raise ValueError(f"Excluded units not found: {sorted(unknown)}. Available: {units.names}")
    keep = [i for i, n in enumerate(units.names) if n not in exclude]
    if not keep:
        raise ValueError("No unit left after the exclusions.")
    groups = {units.names[i]: {"kind": "unit", "idx": [i], "region": units.regions[units.names[i]]}
              for i in keep}
    typ = dict(zip(units.table["unit"], units.table["neuron_type"]))
    for r in sorted({units.regions[units.names[i]] for i in keep}):
        idx = [i for i in keep if units.regions[units.names[i]] == r]
        if len(idx) > 1:
            groups[r] = {"kind": "region", "idx": idx, "region": r}
        if celltype_groups:
            for t in ("FS", "RS"):
                sub = [i for i in idx if typ.get(units.names[i]) == t]
                if sub:
                    groups[f"{r} {t}"] = {"kind": "celltype", "idx": sub, "region": r}
    return groups


def analyze_units(mouse_dir, units: UnitSet, *, mode: str = "whole", interval=(None, None),
                  time_ref: str = "led", scorer_path=None, labels=None, epoch_type: str = core.DEFAULT_EPOCH_TYPE,
                  window_s: float = core.DEFAULT_WINDOW_S, fps: float = core.DEFAULT_BEHAVIOR_FPS,
                  led_frame: int | None = None, exclude_units=(), celltype_groups: bool = True,
                  min_window_s: float = core.DEFAULT_MIN_WINDOW_S, log=print) -> sa.SpikeResult:
    groups = build_unit_groups(units, exclude_units, celltype_groups)
    if exclude_units:
        log(f"Units excluded: {sorted(exclude_units)}")
    res = sa.analyze_mua(mouse_dir, units, mode=mode, interval=interval, time_ref=time_ref,
                         scorer_path=scorer_path, labels=labels, epoch_type=epoch_type, window_s=window_s,
                         fps=fps, led_frame=led_frame, groups=groups, min_window_s=min_window_s, log=log)
    res.params.update({"method": "single units", "excluded_units": sorted(exclude_units),
                       "celltype_groups": celltype_groups, "units": units.names,
                       "sorting": units.params})
    return res

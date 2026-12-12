from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import core, extra as ea, group as grp, lfp as la, phase as pl, plots_spikes as sp, spatial as spa, spikes as sa
from . import trajectory as tj

XLSX_MAX_ROWS = 150_000
CSV_CHUNK = 1_000_000
FIGURE_LEVELS = {"No images": "none", "Overview images only": "summary",
                 "Overview + one image per unit / group (recommended)": "groups",
                 "Everything, incl. one image per epoch (many files)": "all"}


_BASE_COLUMNS = {
    "recording": ("Recording", "Name of the mouse / recording folder."),
    "label": ("Behaviour label", "Label of the behaviour epochs (from the scorer file), or whole_recording / interval."),
    "group": ("Spike group / unit", "A multiunit group (a region, a channel, a custom group) or one sorted single unit."),
    "kind": ("Group type", "region, channel, custom (multiunit groups) or unit (sorted single unit)."),
    "region": ("Region", "Brain region of the group / channel / unit."),
    "spike_region": ("Spike region", "Region the spikes come from."),
    "lfp_source": ("LFP source", "LFP trace the phase was taken from: <region>_avg = average of the channels of that "
                                 "region, or a single channel name."),
    "lfp_region": ("LFP region", "Region of the LFP trace."),
    "relation": ("Spike region vs LFP region", "same = spikes and LFP from the same region (gamma coupling can be inflated "
                                               "by spike leakage), cross = different regions (safer), n/a = not applicable."),
    "band": ("Frequency band", "Band of the LFP the phase was computed in."),
    "band_lo": ("Band low edge (Hz)", ""), "band_hi": ("Band high edge (Hz)", ""),
    "n_windows": ("Number of epochs", "How many epochs / windows contributed."),
    "window_time_s": ("Total time analysed (s)", "Summed duration of the epochs."),
    "n_spikes": ("Number of spikes", "Spikes (or multiunit events) used."),
    "rate_hz": ("Firing rate (Hz)", "Spikes per second. For a pooled group (region, cell type) this is the SUM over its members: see 'Units / channels in the group'."),
    "mvl": ("MVL (mean vector length)", "0 = spikes spread evenly over the cycle, 1 = all spikes at one phase. Larger by "
                                        "chance when there are few spikes: use PPC to compare conditions."),
    "ppc": ("PPC (phase-locking strength)", "Pairwise phase consistency: 0 = no locking, larger = stronger locking. NOT biased "
                                            "by the number of spikes, so it can be compared between conditions and units."),
    "mean_phase_deg": ("Mean phase (deg)", "CIRCULAR MEAN of all the spike phases. 0 = peak of the filtered LFP, 180 = trough. "
                                           "Only meaningful when the spikes have ONE preferred phase (shape = unimodal): for two-peaked or "
                                           "weakly locked units use 'Preferred phase' instead."),
    "rayleigh_z": ("Rayleigh z", ""), "rayleigh_p": ("p (Rayleigh test)", "Classical test of non-uniform phase. Spikes in "
                                                                          "bursts make it too optimistic: prefer the shuffle test."),
    "ppc_null_mean": ("Shuffled PPC: mean", "PPC expected when the spike train is shifted in time against the LFP."),
    "ppc_null_sd": ("Shuffled PPC: SD", ""),
    "ppc_z": ("PPC z-score vs shuffled", "(PPC - shuffled mean) / shuffled SD. Above ~2 = locking beyond chance."),
    "ppc_p_surr": ("p (shuffle test)", "Share of shuffles with PPC at least as large as the real one. When the real PPC beats every "
                   "shuffle, p is extrapolated from a 2-D Gaussian fitted to the shuffled phase sums (source ends in '_tail')."),
    "low_n": ("Too few spikes", "TRUE = fewer spikes than the minimum, statistics left empty."),
    "n_replicates": ("Epochs used for the epoch-level test", "Epochs (or 30-s blocks of a long window) with enough spikes. The epoch-level p-value / interval need at least 8."),
    "ppc_rep_mean": ("PPC per epoch: mean", "Mean of the PPC computed in each epoch separately."),
    "ppc_rep_sem": ("PPC per epoch: SEM", ""),
    "ppc_ci_lo": ("PPC 95% interval: low", "Bootstrap over EPOCHS of the pooled PPC. If the interval includes 0 the locking is not reliable across epochs."),
    "ppc_ci_hi": ("PPC 95% interval: high", ""),
    "p_rep": ("p (epochs, 1 peak)", "Bootstrap over epochs: share of resamples with PPC <= 0. Epochs, not spikes, are the unit, so a high spike count does not make it significant by itself."),
    "p_rep2": ("p (epochs, 2 peaks)", "Same for the second harmonic (two preferred phases 180 deg apart)."),
    "p_phase_rep": ("p (same phase in every epoch)", "Rayleigh test on the preferred phases of the epochs. Information only."),
    "mvl2": ("MVL, 2nd harmonic", "Vector length after doubling the angles: large when the spikes have TWO preferred phases."),
    "ppc2": ("PPC, 2nd harmonic", "PPC after doubling the angles: > 0 when the spikes have two preferred phases (bimodal locking cancels in the ordinary PPC)."),
    "ppc2_z": ("PPC 2nd harmonic z-score vs shuffled", ""),
    "ppc2_p_surr": ("p (shuffle test, 2 peaks)", ""),
    "q_fdr": ("q (FDR-corrected p)", "p_used corrected for ALL the tests of the run (Benjamini-Hochberg false discovery rate). Use this, not p_used, to call a unit locked."),
    "p_bonf": ("p, Bonferroni", "p_used x number of tests (stricter than FDR)."),
    "significant": ("Significant (q < level)", "True if q is below the FDR level."),
    "locked": ("Locked", "True if significant AND PPC at least the minimum effect size (see settings). Stars in the figures."),
    "min_ppc": ("Minimum PPC", "Effect-size floor used for 'locked'."),
    "p_used": ("p used for the stars", "Smaller of the 1-peak and 2-peak p-values x 2 (two shapes tested). Source in 'Source of p'."),
    "p_source": ("Source of p", "epochs = bootstrap over epochs (preferred, needs >= 8 epochs with spikes); shuffle = shifted spike train; '_tail' = beyond all shuffles, p from the Gaussian tail of the shuffles; rayleigh = classical test (last resort, counts spikes)."),
    "shape": ("Shape of the phase distribution", "unimodal = one preferred phase; bimodal = two preferred phases; none = no significant locking; weak = significant but PPC below the minimum effect size; low_n = too few spikes."),
    "mode_phase_deg": ("Peak phase (deg)", "Phase of the highest peak of the smoothed phase histogram (0 = LFP peak)."),
    "second_peak_deg": ("Second peak phase (deg)", "Phase of a second clear peak (>= 60 deg away, >= 60% as high), if any."),
    "lock_phase_deg": ("Preferred phase (deg)", "Circular mean if unimodal, highest peak if bimodal, EMPTY if there is no significant locking (a mean of a flat distribution means nothing)."),
    "ppc_best": ("PPC (best harmonic)", "PPC, or the 2nd-harmonic PPC when the unit has two preferred phases."),
    "frac_near_mode": ("Fraction of spikes within 45 deg of the peak", "Chance = 0.25. How much of the unit's firing really falls at the preferred phase."),
    "epoch": ("Epoch number", "Epochs of one label, numbered in time order from 1."),
    "segment_index": ("Segment index (scorer row)", "Row of the behaviour scorer file."),
    "start_s": ("Start (s since LED)", ""), "end_s": ("End (s since LED)", ""), "duration_s": ("Duration (s)", ""),
    "phase_bin_deg": ("Phase bin centre (deg)", "0 = peak of the filtered LFP, 180 = trough."),
    "count": ("Spikes in the bin", ""), "percent": ("% of spikes in the bin", "Percent of all spikes of the row's label."),
    "percent_mean_over_epochs": ("% of spikes: mean over epochs", "Average of the per-epoch percentages (each epoch counts "
                                                                  "equally). This is the line of the average figure."),
    "percent_sem_over_epochs": ("% of spikes: SEM over epochs", "Shaded band of the average figure."),
    "n_epochs_used": ("Epochs used for mean / SEM", "Epochs with enough spikes."),
    "percent_uniform": ("% expected if no locking", "100 / number of bins."),
    "window_id": ("Window / segment id", ""), "n_events": ("Number of spikes / events", ""),
    "rate_fold": ("Rate / whole-recording rate", "1 = same as the average over the entire recording."),
    "rate_z": ("Rate z-score", "How unusual the rate is compared with windows of the same length elsewhere in the recording."),
    "rate_mean": ("Mean rate (Hz)", "Mean over epochs."), "rate_sem": ("Rate SEM (Hz)", ""),
    "fold_mean": ("Mean fold change", ""), "fold_sem": ("Fold change SEM", ""),
    "z_mean": ("Mean z-score", ""), "z_sem": ("z-score SEM", ""),
    "sample_start": ("Start (sample)", ""), "sample_end": ("End (sample)", ""),
    "unit": ("Unit", ""), "unit_id": ("Unit id", ""), "best_channel": ("Best channel", "Channel with the largest waveform."),
    "snr": ("SNR", "Signal-to-noise ratio of the waveform."), "isi_viol_frac": ("ISI violations (fraction)", "Share of spikes "
                                                                                 "closer than the refractory period; low = clean unit."),
    "neuron_type": ("Cell type", "FS = fast-spiking, RS = regular-spiking (from waveform width and rate)."),
    "width_ms": ("Waveform width (ms)", ""), "sigma_uV": ("Noise SD (µV)", ""), "threshold_uV": ("Threshold (µV)", ""),
    "n_artifact": ("Artifact events", ""), "artifact_frac": ("Artifact fraction", ""), "channel": ("Channel", ""),
    "time_s": ("Time (s since LED)", ""), "amp_uV": ("Amplitude (µV)", ""), "t_ms": ("Time (ms)", ""),
    "mean": ("Mean", ""), "sd": ("SD", ""), "status": ("Window status", "ok = used; other values say why a window was left out."),
    "item": ("Item", ""), "value": ("Value", ""), "parameter": ("Setting", ""),
}


_EXTRA_COLUMNS = {
    "phase_band": ("Slow band (phase)", "Band whose PHASE is used (e.g. theta)."),
    "amp_band": ("Fast band (amplitude)", "Band whose AMPLITUDE (Hilbert envelope) is tested against the slow phase (e.g. gamma)."),
    "phase_lo": ("Slow band low edge (Hz)", ""), "phase_hi": ("Slow band high edge (Hz)", ""),
    "amp_lo": ("Fast band low edge (Hz)", ""), "amp_hi": ("Fast band high edge (Hz)", ""),
    "n_samples": ("LFP samples used", ""),
    "mi": ("Modulation index (MI)", "Tort et al. 2010. 0 = fast amplitude identical at all slow phases, larger = stronger "
                                    "coupling. Values are small (0.001 is already visible): compare with the shuffle columns."),
    "mvl_norm": ("Normalised coupling (0-1)", "Ozkurt & Schnitzler 2011 direct estimator: length of the amplitude-weighted "
                                              "mean phase vector, normalised. A second, independent estimate of coupling."),
    "pref_phase_deg": ("Phase of largest amplitude (deg)", "Slow-wave phase at which the fast amplitude is largest "
                                                            "(0 = peak, 180 = trough)."),
    "mi_null_mean": ("Shifted-amplitude MI: mean", "MI when the fast amplitude is shifted in time against the slow phase."),
    "mi_null_sd": ("Shifted-amplitude MI: SD", ""),
    "mi_z": ("MI z-score vs shifted", "(MI - mean of shifts) / SD of shifts. Above ~2 = coupling beyond chance."),
    "mi_p_surr": ("p (shift test)", "Share of shifts with MI at least as large as the real one."),
    "n_epochs_valid": ("Epochs with a valid MI", "Epochs long enough and visiting every phase bin."),
    "mi_epoch_mean": ("MI: mean over epochs", ""), "mi_epoch_sem": ("MI: SEM over epochs", ""),
    "lfp_source_": ("", ""),
    "baseline_power": ("Power in baseline (uV^2/Hz)", ""), "response_power": ("Power in response window (uV^2/Hz)", ""),
    "change_db_mean": ("Change vs baseline: mean (dB)", "10 x log10(response / baseline) per epoch, then averaged. "
                                                         "+3 dB = power doubled."),
    "change_db_sem": ("Change vs baseline: SEM (dB)", ""),
    "change_pct_mean": ("Change vs baseline: mean (%)", ""),
    "p_ttest": ("p (paired t-test over epochs)", "Is the dB change different from 0 across epochs?"),
    "p_wilcoxon": ("p (Wilcoxon over epochs)", "Same question without assuming a normal distribution (needs > 5 epochs)."),
    "power": ("Power (uV^2/Hz)", ""), "power_db_vs_baseline": ("Power (dB vs baseline)", "Relative to the same epoch's baseline."),
    "power_pct_vs_baseline": ("Power (% change vs baseline)", ""),
    "frequency_hz": ("Frequency (Hz)", ""),
    "burst_frac": ("Spikes in bursts (fraction)", "Share of spikes with a neighbour closer than the burst limit (ISI)."),
    "burst_rate_hz": ("Bursts per second", ""), "spikes_per_burst": ("Spikes per burst", ""),
    "royer_bi": ("Burst index (Royer)", "Mean ACG at 3-5 ms / mean ACG at 200-300 ms. About 1 = no excess of short intervals; "
                                        "bursty cells are clearly above 1."),
    "refr_viol": ("Intervals below refractory limit", "Fraction of ISIs shorter than the refractory limit (contamination for a "
                                                      "single unit, normal for multiunit)."),
    "isi_cv": ("ISI CV", "SD / mean of the inter-spike intervals (1 = Poisson-like, > 1 irregular / bursty)."),
    "isi_cv2": ("ISI CV2", "Local irregularity of neighbouring intervals (1 = Poisson-like, < 1 regular)."),
    "isi_median_ms": ("Median ISI (ms)", ""),
    "theta_index": ("Theta index of the ACG", "(ACG at the theta period - ACG at half the period) / their sum: > 0 = spikes "
                                              "repeat rhythmically at theta."),
    "theta_psd_ratio": ("ACG theta peak / mean", "Peak of the ACG power spectrum in the theta band / its mean from 1 to 40 Hz."),
    "theta_peak_hz": ("ACG theta peak frequency (Hz)", ""),
    "lag_ms": ("Lag (ms)", ""), "range": ("ACG range", "fine = +-50 ms (bursts, refractory), wide = +-500 ms (rhythm)."),
    "epoch_uid": ("Epoch id (all labels)", "Unique number of the epoch."), "predicted": ("Predicted label", ""),
    "score": ("Decision score", "Signed distance from the decision boundary (2 labels)."),
    "weight": ("Decoder weight", "Standardised-rate weight. For 2 labels positive = higher rate in the second label."),
    "abs_weight": ("|Weight|", "Importance of the unit for the decoder."),
    "mean_rate_hz": ("Mean rate (Hz)", ""),
    "balanced_accuracy": ("Balanced accuracy", "Mean of the per-label accuracies (chance = 1 / number of labels)."),
    "null_mean": ("Shuffled: mean", ""), "null_95": ("Shuffled: 95th percentile", ""),
    "p_perm": ("p (permutation test)", "Share of shuffled-label runs at least as good as the real one."),
}
_SPATIAL_COLUMNS = {
    "n_spikes_place": ("Spikes (place analysis)", "Spikes inside the time analysed for the place map (selected windows, valid position, speed above the minimum)."),
    "n_spikes_hd": ("Spikes (head direction)", "Spikes inside the time analysed for head direction (valid head direction, speed above the minimum)."),
    "time_place_s": ("Time analysed, place (s)", "Seconds of behaviour used for the place map."),
    "time_hd_s": ("Time analysed, direction (s)", "Seconds of behaviour used for the head-direction curve."),
    "mean_rate_hz": ("Mean rate (Hz)", "Spikes per second in the time analysed."),
    "mean_rate_hd_hz": ("Mean rate, direction (Hz)", "Spikes per second in the time used for head direction."),
    "peak_rate_hz": ("Peak rate (Hz)", "Highest firing rate of the smoothed place map."),
    "peak_x_cm": ("Peak x (cm)", "x position of the map peak (0 = left wall of the arena)."),
    "peak_y_cm": ("Peak y (cm)", "y position of the map peak (0 = top wall in the video)."),
    "info_bits_spike": ("Spatial information (bits/spike)", "Skaggs information: how much one spike tells about the position. Higher = more place-specific."),
    "info_bits_s": ("Spatial information (bits/s)", "Same, per second."),
    "sparsity": ("Sparsity", "Fraction of the arena in which the cell is active. Small = a small place field; near 1 = fires everywhere."),
    "n_fields": ("Number of fields", "Contiguous areas above 20% of the peak rate (at least 9 bins)."),
    "field_area_cm2": ("Largest field (cm2)", "Area of the largest field."),
    "coherence": ("Coherence", "Smoothness of the map (correlation of every bin with its neighbours). Place fields are coherent."),
    "stability": ("Split-half stability (r)", "Correlation of the map of the first and second half of the time analysed. A real place field is stable."),
    "info_null_mean": ("Spatial information, shuffles mean", "Mean of the spatial information after shifting the spikes in time."),
    "info_null_95": ("Spatial information, shuffles 95th", "95th percentile of the shuffles."),
    "info_z": ("Spatial information, z vs shuffles", "Distance of the real value from the shuffles, in standard deviations."),
    "info_p_surr": ("p spatial information (shuffle)", "Share of time-shifted shuffles with at least this information. Smallest possible value = 1/(shuffles+1)."),
    "pref_dir_deg": ("Preferred direction (deg)", "Direction of the resultant vector of the tuning curve. 0 = right in the video, 90 = up."),
    "mvl": ("MVL (mean vector length)", "0 = no preference, 1 = all in one direction. Phase locking: of the spike phases. Head direction: of the tuning curve."),
    "hd_peak_rate_hz": ("Peak rate, direction (Hz)", "Highest rate of the tuning curve."),
    "hd_info_bits_spike": ("Directional information (bits/spike)", "Information of the tuning curve about head direction."),
    "hd_width_deg": ("Tuning width (deg)", "Width of the arc above half way between the minimum and the peak."),
    "hd_stability": ("Tuning stability (r)", "Correlation of the tuning curve of the first and second half."),
    "mvl_null_95": ("MVL shuffles 95th", "95th percentile of the MVL of the time-shifted shuffles."),
    "mvl_null_99": ("MVL shuffles 99th", "99th percentile: a head-direction cell is usually defined by an MVL above this."),
    "mvl_z": ("MVL z vs shuffles", "Distance of the real MVL from the shuffles, in standard deviations."),
    "mvl_p_surr": ("p MVL (shuffle)", "Share of shuffles with at least this MVL."),
    "hd_info_p_surr": ("p directional information (shuffle)", "Share of shuffles with at least this information."),
    "low_n_place": ("Too few spikes (place)", "True = the place map was not computed (too few spikes or no valid time)."),
    "low_n_hd": ("Too few spikes (direction)", "True = the head-direction curve was not computed."),
    "x_cm": ("x (cm)", "Position, 0 = left of the arena."), "y_cm": ("y (cm)", "Position, 0 = top of the arena in the video."),
    "rate_hz": ("Rate (Hz)", "Firing rate."), "spikes_in_bin": ("Spikes in bin", "Spike count."), "occupancy_s": ("Time spent (s)", "Seconds the animal stayed in the bin."),
    "direction_deg": ("Head direction (deg)", "Centre of the bin; 0 = right, 90 = up in the video."),
    "t_s": ("Time since LED (s)", "0 = LED onset."), "speed_cm_s": ("Speed (cm/s)", "Speed of the followed body part."),
    "head_direction_deg": ("Head direction (deg)", "0 = right, 90 = up in the video; empty if undefined."),
    "head_length_cm": ("Head vector length (cm)", "Distance between the head-vector body parts."),
}
COLUMNS = {**_BASE_COLUMNS, **_EXTRA_COLUMNS, **_SPATIAL_COLUMNS}
P_COLUMNS = {"info_p_surr", "mvl_p_surr", "hd_info_p_surr", "rayleigh_p", "ppc_p_surr", "p_used", "q_fdr", "p_bonf", "p_rep", "p_rep2", "p_phase_rep", "ppc2_p_surr"}


_SPATIAL_COLUMNS.update({
    "arena_coverage_pct": ("Arena visited (%)", "Share of the arena bins where the mouse stayed at least the minimum time."),
    "stab_p_surr": ("p stability (shuffle)", "Share of time-shifted shuffles whose split-half map correlation is at least the observed one."),
    "stability_blocks": ("Stability, odd / even blocks (r)", "Map correlation between interleaved blocks (robust to slow drift)."),
    "info_q": ("q spatial information (FDR)", "Shuffle p corrected over the units of the same label (Benjamini-Hochberg)."),
    "mvl_q": ("q MVL (FDR)", "Shuffle p of the MVL corrected over the units of the same label."),
    "hd_stab_p_surr": ("p tuning stability (shuffle)", "Share of shuffles with a split-half tuning-curve correlation at least the observed one."),
    "hd_pref_shift_halves_deg": ("Preferred direction shift between halves (deg)", "Small = the preferred direction is stable."),
    "speed_score": ("Speed score (r)", "Correlation of the firing rate with running speed (0.4 s smoothing, all frames of the windows)."),
    "hd_explained_by_place_r": ("Direction curve vs expected from position (r)", "Correlation between the real tuning curve and the one predicted from the place map and where the mouse faced which way. High = the direction tuning may be a position effect."),
    "place_explained_by_hd_r": ("Place map vs expected from direction (r)", "Correlation between the real map and the one predicted from the direction tuning and the directions sampled in each place. High = the place field may be a direction effect."),
    "mvl_expected_from_place": ("MVL expected from position", "MVL of the direction curve predicted from the place map alone."),
    "info_expected_from_hd": ("Spatial information expected from direction", "Information of the map predicted from the direction tuning alone."),
    "place_cell": ("Place cell", "info q below the FDR level AND stability p < 0.05 AND peak rate at least the minimum."),
    "hd_cell": ("Head direction cell", "MVL q below the FDR level AND tuning stability p < 0.05."),
    "cell_type": ("Cell type", "place / head direction / conjunctive (both) by the criteria above; empty = neither."),
    "field": ("Field", "Field number."), "centroid_x_cm": ("Field centre x (cm)", "Rate-weighted centre of the field."),
    "centroid_y_cm": ("Field centre y (cm)", "Rate-weighted centre of the field."), "area_cm2": ("Field area (cm2)", "Area above the field threshold."),
    "mean_rate_outside_hz": ("Mean rate outside fields (Hz)", "Mean smoothed rate of the bins that are not in any field."),
    "spatial_corr": ("Map correlation between labels", "Correlation of the unit's maps in the two labels (bins valid in both)."),
    "peak_shift_cm": ("Peak shift (cm)", "Distance between the peak positions in the two labels."),
    "mean_rate_index": ("Mean rate index (b-a)/(a+b)", "Change of the mean rate from label a to label b."),
    "hd_curve_corr": ("Direction curve correlation", "Correlation of the tuning curves in the two labels."),
    "pref_dir_shift_deg": ("Preferred direction shift (deg)", "Absolute change of the preferred direction between labels."),
})
COLUMNS.update(_SPATIAL_COLUMNS)
P_COLUMNS |= {"stab_p_surr", "hd_stab_p_surr", "info_q", "mvl_q"}


def pretty(col: str) -> str:
    if col in COLUMNS:
        return COLUMNS[col][0]
    if "|" in col:
        a, b = (s.strip() for s in col.split("|", 1))
        return f"{pretty(a)} | {b}"
    return col.replace("_", " ").strip().capitalize()


def explain(col: str) -> str:
    return COLUMNS.get(col, ("", ""))[1] or COLUMNS.get(col.split("|")[0].strip(), ("", ""))[1]


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    what: str
    always_csv: bool = False


def _sheet_name(name: str, used: set) -> str:
    s = re.sub(r"[\[\]\*\?/\\:]", "-", name)[:31]
    base, k = s, 2
    while s.lower() in used:
        s = f"{base[:28]}~{k}"
        k += 1
    used.add(s.lower())
    return s


def flatten(d, prefix="") -> list[tuple[str, str]]:
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += flatten(v, f"{prefix}{k}." if isinstance(v, dict) and v else f"{prefix}{k}")
    elif isinstance(d, (list, tuple, np.ndarray)):
        out.append((prefix.rstrip("."), ", ".join(str(x) for x in d)))
    else:
        out.append((prefix.rstrip("."), "" if d is None else str(d)))
    return out


def settings_table(params: dict) -> pd.DataFrame:
    rows = flatten(params)
    return pd.DataFrame(rows, columns=["parameter", "value"])


def item_value_table(d: dict) -> pd.DataFrame:
    return pd.DataFrame([(k, "" if v is None else str(v)) for k, v in d.items()], columns=["item", "value"])


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def _num_format(col: str, s: pd.Series) -> str | None:
    if not pd.api.types.is_float_dtype(s):
        return None
    base = col.split("|")[0].strip()
    if base in P_COLUMNS:
        return "0.0000"
    if "deg" in base or base in ("start_s", "end_s", "duration_s", "time_s", "window_time_s"):
        return "0.00"
    if "rate" in base:
        return "0.000"
    m = np.nanmax(np.abs(s.to_numpy(float))) if s.notna().any() else 0
    return "#,##0.0" if m >= 1000 else "0.0000"


def chunks_to_csv(df: pd.DataFrame, folder: Path, stem: str) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    df = _clean(df)
    df = df.rename(columns={c: pretty(c) for c in df.columns})
    paths = []
    n = max(1, int(np.ceil(len(df) / CSV_CHUNK)))
    for i in range(n):
        p = folder / (f"{stem}.csv" if n == 1 else f"{stem}_part{i + 1}of{n}.csv")
        df.iloc[i * CSV_CHUNK:(i + 1) * CSV_CHUNK].to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(p)
    return paths


def write_workbook(path: Path, title: str, tables: list[Table], settings: pd.DataFrame, big_files: dict,
                   figure_count: int, notes: list[str]) -> None:
    used: set = set()
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        wb = xw.book
        f_title = wb.add_format({"bold": True, "font_size": 14})
        f_head = wb.add_format({"bold": True, "text_wrap": True, "valign": "top", "bg_color": "#DCE6F1", "border": 1})
        f_wrap = wb.add_format({"text_wrap": True, "valign": "top"})
        f_bold = wb.add_format({"bold": True})
        f_sig = wb.add_format({"bg_color": "#C6EFCE"})
        readme = wb.add_worksheet(_sheet_name("READ ME", used))
        xw.sheets["READ ME"] = readme
        sheet_names = {}
        for t in tables:
            if t.always_csv or len(t.df) > XLSX_MAX_ROWS:
                big_files.setdefault(t.name, (t, None))
                continue
            sn = _sheet_name(t.name, used)
            sheet_names[t.name] = sn
            df = _clean(t.df)
            df.to_excel(xw, sheet_name=sn, index=False, header=False, startrow=1)
            ws = xw.sheets[sn]
            heads = [pretty(c) for c in df.columns]
            ws.write_row(0, 0, heads, f_head)
            ws.set_row(0, 48)
            ws.freeze_panes(1, 0)
            if len(df):
                ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            sample = df.head(500)
            for j, c in enumerate(df.columns):
                s = sample[c].astype(str)
                mx = s.str.len().max() if len(s) else 6
                mx = mx if np.isfinite(mx) else 6
                w = min(max(mx, min(len(heads[j]), 16)) + 2, 30)
                fmt = _num_format(c, df[c])
                ws.set_column(j, j, w, wb.add_format({"num_format": fmt}) if fmt else None)
                if c.split("|")[0].strip() in P_COLUMNS and len(df):
                    ws.conditional_format(1, j, len(df), j, {"type": "cell", "criteria": "between",
                                                             "minimum": 0, "maximum": 0.0499999, "format": f_sig})

        sn = _sheet_name("Settings", used)
        settings.to_excel(xw, sheet_name=sn, index=False, header=False, startrow=1)
        ws = xw.sheets[sn]
        ws.write_row(0, 0, ["Setting", "Value"], f_head)
        ws.set_column(0, 0, 34)
        ws.set_column(1, 1, 90)
        ws.freeze_panes(1, 0)

        seen, rows = set(), []
        for t in tables:
            for c in t.df.columns:
                base = c.split("|")[0].strip()
                if base in seen:
                    continue
                seen.add(base)
                if explain(c):
                    rows.append((pretty(base), explain(c), t.name))
        sn = _sheet_name("Column guide", used)
        pd.DataFrame(rows, columns=["Column", "Meaning", "First seen in sheet"]).to_excel(
            xw, sheet_name=sn, index=False, header=False, startrow=1)
        ws = xw.sheets[sn]
        ws.write_row(0, 0, ["Column", "Meaning", "First seen in sheet"], f_head)
        ws.set_column(0, 0, 34)
        ws.set_column(1, 1, 100, f_wrap)
        ws.set_column(2, 2, 26)
        ws.freeze_panes(1, 0)

        readme.set_column(0, 0, 30)
        readme.set_column(1, 1, 110, f_wrap)
        readme.set_column(2, 2, 12)
        r = 0
        readme.write(r, 0, title, f_title)
        r += 1
        readme.write(r, 0, f"Created {datetime.now():%Y-%m-%d %H:%M}")
        r += 2
        for line in notes:
            readme.write(r, 0, line)
            r += 1
        r += 1
        readme.write_row(r, 0, ["Sheet", "What it contains", "Rows"], f_head)
        r += 1
        for t in tables:
            if t.name in sheet_names:
                readme.write_url(r, 0, f"internal:'{sheet_names[t.name]}'!A1", string=sheet_names[t.name])
                readme.write(r, 1, t.what)
                readme.write(r, 2, len(t.df))
            else:
                readme.write(r, 0, t.name + "  (CSV)")
                readme.write(r, 1, t.what + "  Too long for a sheet: see the folder 'large_tables'.")
                readme.write(r, 2, len(t.df))
            r += 1
        for nm, what in (("Settings", "Every setting used for this analysis (so the analysis can be repeated)."),
                         ("Column guide", "Plain-language meaning of the columns.")):
            readme.write_url(r, 0, f"internal:'{nm}'!A1", string=nm)
            readme.write(r, 1, what)
            r += 1
        r += 1
        readme.write(r, 0, "Images", f_bold)
        readme.write(r, 1, f"{figure_count} image file(s) in the folder 'figures'." if figure_count else "No images exported.")
        r += 1
        readme.write(r, 0, "Tips", f_bold)
        readme.write(r, 1, "Every sheet has filters on the header row (Data > Filter). To compare conditions use Insert > "
                           "PivotTable on a 'long' sheet, or copy a 'wide' sheet (one column per label) straight into "
                           "Prism / JASP / SPSS. Green cells = p < 0.05.")
        readme.activate()


def run_figure_jobs(jobs: list, out_dir: Path, pdf: bool, log=print) -> int:
    n = 0
    for i, (rel, fn, size) in enumerate(jobs):
        p = out_dir / "figures" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig = Figure(figsize=size)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn(fig)
                core.ensure_readable_size(fig)
                fig.savefig(p.with_suffix(".png"), dpi=200, **core.SAVE_KW)
                if pdf:
                    fig.savefig(p.with_suffix(".pdf"), **core.SAVE_KW)
            n += 1
        except Exception as e:
            log(f"  image skipped ({rel}): {e}")
        if (i + 1) % 25 == 0:
            log(f"  images: {i + 1}/{len(jobs)}")
    return n


def _safe(s) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", str(s)).strip("_")[:60] or "x"


def _make_folder(out_dir, recording, analysis) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    root = Path(out_dir) / f"{_safe(recording)}_{analysis}_{stamp}"
    k = 2
    while root.exists():
        root = Path(out_dir) / f"{_safe(recording)}_{analysis}_{stamp}_{k}"
        k += 1
    root.mkdir(parents=True)
    return root


def _finish(root: Path, recording: str, analysis_title: str, analysis: str, tables: list[Table], settings: pd.DataFrame,
            jobs: list, pdf: bool, warnings_list: list, notes: list[str], log) -> Path:
    n_fig = run_figure_jobs(jobs, root, pdf, log) if jobs else 0
    big = {}
    for t in tables:
        if t.always_csv or len(t.df) > XLSX_MAX_ROWS:
            chunks_to_csv(t.df, root / "large_tables", _safe(t.name))
            big[t.name] = t
    xlsx = root / f"{_safe(recording)}_{analysis}_results.xlsx"
    notes = list(notes) + [f"Warnings: {len(warnings_list)}" + (" (see sheet 'Warnings')" if warnings_list else "")]
    if warnings_list:
        tables = tables + [Table("Warnings", pd.DataFrame({"item": range(1, len(warnings_list) + 1),
                                                           "value": warnings_list}), "Things to check before trusting the numbers.")]
    write_workbook(xlsx, f"{analysis_title} - {recording}", tables, settings, big, n_fig, notes)
    (root / "READ_ME.txt").write_text(
        f"{analysis_title} - {recording}\n\n"
        f"1. Open  {xlsx.name}  (Excel / LibreOffice). Start with the sheet 'READ ME'.\n"
        f"2. 'figures'      the images (PNG{' + PDF' if pdf else ''}).\n"
        f"3. 'large_tables' very long tables as CSV files (Excel opens them directly).\n"
        f"4. 'for_coding'   the same results as raw CSV / JSON files, for Python or R (the very long spike tables are only "
        f"in 'large_tables').\n", encoding="utf-8")
    log(f"Exported to {root}  ({len(tables)} tables, {n_fig} images)")
    return root


def _order_groups(df: pd.DataFrame, groups: dict, extra=("lfp_source", "band", "label")) -> pd.DataFrame:
    if df.empty or "group" not in df:
        return df
    key = df["group"].map({g: i for i, g in enumerate(groups)})
    return df.assign(_k=key).sort_values(["_k", *[c for c in extra if c in df]], kind="stable").drop(columns="_k")


def phase_locking_tables(result: pl.PhaseLockResult, include_spikes: bool = True) -> list[Table]:
    st = result.stats.copy()
    first = ["recording", "label", "group", "kind", "spike_region", "lfp_source", "lfp_region", "relation", "band", "band_lo",
             "band_hi", "n_windows", "window_time_s", "n_spikes", "rate_hz", "ppc", "ppc_ci_lo", "ppc_ci_hi", "ppc2", "shape",
             "p_used", "q_fdr", "p_bonf", "significant", "locked", "p_source", "lock_phase_deg", "frac_near_mode", "mode_phase_deg", "second_peak_deg", "mean_phase_deg",
             "mvl", "mvl2", "ppc_best", "n_replicates", "p_rep", "p_rep2", "p_phase_rep", "ppc_rep_mean", "ppc_rep_sem", "ppc_z",
             "ppc_p_surr", "ppc2_z", "ppc2_p_surr", "rayleigh_p", "rayleigh_z", "ppc_null_mean", "ppc_null_sd", "low_n"]
    st = _order_groups(st[[c for c in first if c in st]], result.groups)
    for c in ("mean_phase_deg", "mode_phase_deg", "second_peak_deg", "lock_phase_deg"):
        if c in st:
            st[c] = st[c] % 360
    if "p_used" not in st:
        st["p_used"] = np.where(np.isfinite(st["ppc_p_surr"]), st["ppc_p_surr"], st["rayleigh_p"])
    if "locked" in st:
        sig = st[st["locked"].astype(bool)].sort_values(["q_fdr", "ppc"], ascending=[True, False])
    else:
        sig = st[(st["p_used"] < 0.05) & (~st["low_n"].astype(bool))].sort_values(["p_used", "ppc"], ascending=[True, False])
    sig = sig[[c for c in ["recording", "label", "group", "kind", "lfp_source", "relation", "band", "n_spikes", "ppc_best",
                           "ppc_ci_lo", "ppc_ci_hi", "shape", "p_used", "q_fdr", "p_source", "lock_phase_deg", "frac_near_mode"] if c in sig]]
    idx = ["group", "kind", "spike_region", "lfp_source", "relation", "band"]
    vals = [c for c in ("n_spikes", "ppc_best", "ppc", "ppc_ci_lo", "ppc_ci_hi", "mvl", "lock_phase_deg", "shape", "p_used", "q_fdr", "locked",
                        "ppc_z", "ppc_p_surr") if c in st]
    wide = st.pivot_table(index=idx, columns="label", values=vals, aggfunc="first", sort=False, dropna=False)
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    order = [f"{v}|{lab}" for v in vals for lab in st["label"].unique() if f"{v}|{lab}" in wide.columns]
    wide = _order_groups(wide[order].reset_index(), result.groups, extra=("lfp_source", "band"))

    edges, nb = result.hist_edges, len(result.hist_edges) - 1
    centers = np.degrees((edges[:-1] + edges[1:]) / 2) % 360
    o = np.argsort(centers)
    hrows, erows = [], []
    for (lab, g, s, b), counts in result.hist.items():
        wd = pl.wave_distribution(result, g, s, b, lab)
        tot = counts.sum()
        hrows.append(pd.DataFrame({
            "label": lab, "group": g, "lfp_source": s, "band": b, "phase_bin_deg": centers[o], "count": counts[o],
            "percent": 100 * counts[o] / tot if tot else np.nan, "percent_uniform": 100.0 / nb,
            "percent_mean_over_epochs": 100 * wd["mean"] if wd else np.nan,
            "percent_sem_over_epochs": 100 * wd["sem"] if wd else np.nan,
            "n_epochs_used": wd["n_epochs_valid"] if wd else 0}))
        eh = result.epoch_hist.get((lab, g, s, b))
        if eh is not None and eh.sum() > 0:
            ne = eh.shape[0]
            tot_e = eh.sum(axis=1)
            erows.append(pd.DataFrame({
                "label": lab, "group": g, "lfp_source": s, "band": b, "epoch": np.repeat(np.arange(1, ne + 1), nb),
                "phase_bin_deg": np.tile(centers[o], ne), "count": eh[:, o].ravel(),
                "percent": (100 * eh[:, o] / np.where(tot_e > 0, tot_e, 1)[:, None]).ravel()}))
    hist = _order_groups(pd.concat(hrows, ignore_index=True), result.groups) if hrows else pd.DataFrame()
    hist_e = _order_groups(pd.concat(erows, ignore_index=True), result.groups, extra=("lfp_source", "band", "label", "epoch")) \
        if erows else pd.DataFrame()
    ep = result.epoch_stats
    if len(ep):
        cols = ["recording", "label", "epoch", "start_s", "end_s", "duration_s", "group", "kind", "spike_region", "lfp_source",
                "lfp_region", "relation", "band", "n_spikes", "rate_hz", "ppc", "mvl", "mean_phase_deg"]
        ep = _order_groups(ep[[c for c in cols if c in ep]], result.groups, extra=("lfp_source", "band", "label", "epoch"))
        ep["mean_phase_deg"] = ep["mean_phase_deg"] % 360
    tables = [
        Table("Phase locking", st, "MAIN RESULT. One row per behaviour label x spike group / unit x LFP source x band, with all "
                                   "spikes of the label pooled. PPC (best harmonic) = locking strength with its 95% interval over epochs; "
                                   "'p used' = significance (epochs as unit when possible); 'Shape' says whether the spikes have one or two "
                                   "preferred phases or none; 'Preferred phase' is only given when there is significant locking."),
        Table("Significant only", sig, "The rows of 'Phase locking' with p (used) < 0.05, strongest first. p is computed across "
                                       "EPOCHS when at least 8 have spikes (column 'Source of p'). Significance says the locking exists, not "
                                       "that it is large: read the PPC and its 95% interval. A shortcut, not a substitute for "
                                       "correcting for many tests."),
        Table("Compare labels (wide)", wide, "Same numbers with one column per behaviour label, ready to compare conditions "
                                             "or paste into statistics software."),
        Table("Per epoch", ep, "The same measures for EACH epoch separately (blank when the epoch has too few spikes). Use "
                               "it for statistics across epochs."),
        Table("Spikes over cycle", hist, "DATA OF THE 'spikes on the oscillation' IMAGES. Percent of spikes in each phase bin "
                                         "(0 = LFP peak), pooled, plus mean and SEM over epochs."),
        Table("Spikes over cycle per epoch", hist_e, "Same, one block per epoch (data of the per-epoch heat-maps)."),
        Table("Epochs used", result.epoch_info, "Every epoch used: label, number, start / end time since the LED."),
        Table("Windows", result.windows, "All windows built from the settings, including the ones left out (column 'status')."),
        Table("Sync QC", item_value_table(result.sync), "Checks of the LED / video / ephys synchronisation."),
    ]
    if include_spikes and result.spike_data:
        parts = []
        for (lab, g), sd in result.spike_data.items():
            d = pd.DataFrame({"label": lab, "group": g, "epoch": sd["epoch"], "time_s": sd["t_s"]})
            for (s, b), ph in sd["phase"].items():
                d[f"phase_deg | {s} | {b}"] = np.round(ph.astype(float) % 360, 2)
            parts.append(d)
        spk = pd.concat(parts, ignore_index=True)
        tables.append(Table("Every spike with its phase", spk, "One row per spike: its time, epoch and phase (deg, 0 = LFP peak) "
                                                               "in every LFP source and band (blank = spike outside the LFP or "
                                                               "below the amplitude threshold).", always_csv=True))
    return [t for t in tables if t.df is not None and len(t.df)]


def phase_locking_figure_jobs(result: pl.PhaseLockResult, level: str) -> list:
    if level == "none":
        return []
    jobs = []
    sources, bands = list(result.lfp_sources), list(result.bands)
    labels = sorted(result.stats["label"].unique())
    surr = result.params.get("n_surrogates", 0) > 0
    for s in sources:
        for m in (["ppc", "ppc_z"] if surr else ["ppc"]):
            jobs.append((f"overview/coupling_bars_{_safe(s)}_{m}", lambda f, s=s, m=m: pl.plot_coupling_bars(f, result, s, m),
                         (11, 7)))
            jobs.append((f"overview/coupling_heatmap_{_safe(s)}_{m}",
                         lambda f, s=s, m=m: pl.plot_coupling_heatmap(f, result, s, m), (11, 6)))
        for b in bands:
            jobs.append((f"overview/preferred_phase_{_safe(s)}_{_safe(b)}",
                         lambda f, s=s, b=b: pl.plot_preferred_phase(f, result, s, b, "ppc", kinds=("unit", "region", "custom")),
                         (7, 7)))
    if level in ("groups", "all"):
        for g in result.groups:
            for s in sources:
                jobs.append((f"per_group_spikes_on_cycle/{_safe(g)}__{_safe(s)}",
                             lambda f, g=g, s=s: pl.plot_wave_distribution(f, result, g, s), (11, 3.2 * len(bands) + 1)))
                jobs.append((f"per_group_polar_histograms/{_safe(g)}__{_safe(s)}",
                             lambda f, g=g, s=s: pl.plot_phase_histograms(f, result, g, s), (3.4 * len(labels) + 1, 3.6 * len(bands))))
    if level == "all":
        for g in result.groups:
            for s in sources:
                for b in bands:
                    for lab in labels:
                        if result.epoch_hist.get((lab, g, s, b)) is not None and result.epoch_hist[(lab, g, s, b)].sum() > 0:
                            jobs.append((f"per_epoch_spikes_on_cycle/{_safe(g)}__{_safe(s)}__{_safe(b)}__{_safe(lab)}",
                                         lambda f, g=g, s=s, b=b, lab=lab: pl.plot_wave_epochs(f, result, g, s, b, lab), (10, 7)))
    return jobs


def export_phase_locking(result: pl.PhaseLockResult, out_dir, figures: str = "groups", pdf: bool = False,
                         include_spikes: bool = True, log=print) -> Path:
    root = _make_folder(out_dir, result.recording, "phase_locking")
    log("Writing tables ...")
    tables = phase_locking_tables(result, include_spikes)
    pl.export_results(result, root / "for_coding")
    ep = result.epoch_stats
    if len(ep):
        ep.to_csv(root / "for_coding" / "epoch_stats.csv", index=False)
    result.epoch_info.to_csv(root / "for_coding" / "epochs_used.csv", index=False)
    notes = ["Spike-LFP phase locking. 0 deg = peak of the band-passed LFP, 180 deg = trough.",
             "Compare conditions with PPC (not biased by spike count). Gamma coupling of a region to its OWN LFP can be "
             "inflated by spike leakage: look at rows with 'cross' in 'Spike region vs LFP region'."]
    if figures != "none":
        log("Drawing images ...")
    return _finish(root, result.recording, "Spike-LFP phase locking", "phase_locking", tables,
                   settings_table(result.params), phase_locking_figure_jobs(result, figures), pdf, result.warnings, notes, log)


def export_lfp(results: list, out_dir, figures: str = "groups", pdf: bool = False, psd_scale: str = "linear",
               log=print) -> Path:
    recording = results[0].recording
    root = _make_folder(out_dir, recording, "lfp_power")
    la.export_results(results, root / "for_coding")
    summ = la.summarize(results)
    bands_long = pd.concat([r.bands for r in results], ignore_index=True)
    tables = [
        Table("Band power summary", summ, "MAIN RESULT. Mean (and SEM over epochs) of absolute and relative band power per "
                                          "behaviour label x region / channel x band."),
        Table("Band power per epoch", bands_long, "One row per epoch x channel x band (use it for statistics across epochs)."),
        Table("Spectra mean", la.spectra_mean_table(results), "Full power spectrum (uV2/Hz) of every label x region: mean and SEM over windows.",
              always_csv=True),
        Table("Spectra per window", la.spectra_window_table(results), "Full power spectrum of every window and channel, one column per frequency.",
              always_csv=True),
        Table("Windows", pd.concat([r.windows for r in results], ignore_index=True), "All windows, incl. the ones left out."),
        Table("Sync QC", pd.DataFrame([{"recording": r.recording, **r.sync} for r in results]).T.reset_index().rename(
            columns={"index": "item", 0: "value"}), "Synchronisation checks."),
    ]
    jobs = []
    if figures != "none":
        for rel in (True, False):
            jobs.append((f"lfp_power_{'relative' if rel else 'absolute'}",
                         lambda f, rel=rel: la.plot_results(f, results, rel, psd_scale), (11, 5)))
    warns = [w for r in results for w in r.warnings]
    return _finish(root, recording, "LFP band power", "lfp_power", [t for t in tables if len(t.df)],
                   settings_table(results[0].params), jobs, pdf, warns,
                   ["LFP power on the same windows as the spike analysis."], log)


def export_spikes(result: sa.SpikeResult, out_dir, peth=None, figures: str = "groups", pdf: bool = False,
                  include_spikes: bool = True, segments=None, log=print) -> Path:
    det = result.det
    single = hasattr(det, "unit_table")
    root = _make_folder(out_dir, result.recording, "single_units" if single else "multiunit")
    sa.export_results(result, root / "for_coding", peth, include_spikes)
    spike_file = None
    for nm in ("spike_times.csv", "mua_events.csv"):
        p = root / "for_coding" / nm
        if p.exists():
            spike_file = p
    summ = sa.summarize(result)
    wide = summ.pivot_table(index=["group", "kind", "region"], columns="label", sort=False,
                            values=["n_windows", "rate_mean", "fold_mean", "z_mean"])
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    tables = [
        Table("Rates summary", summ, "MAIN RESULT. Mean and SEM over epochs of firing rate, fold change and z-score per "
                                     "behaviour label x group / unit."),
        Table("Compare labels (wide)", wide.reset_index(), "Same with one column per label, ready for statistics software."),
        Table("Rates per epoch", result.rates, "One row per epoch x group / unit (use it for statistics across epochs)."),
        Table("Windows", result.windows, "All windows, incl. the ones left out (column 'status')."),
        Table("Sync QC", item_value_table(result.sync), "Synchronisation checks."),
    ]
    if single:
        tables.insert(1, Table("Units", det.unit_table, "One row per sorted unit: quality metrics, rate, cell type."))
    else:
        tables.insert(1, Table("Channels", sa.channel_table(det), "One row per channel: noise, threshold, events, rate, flags."))
    if peth is not None:
        tables.append(Table("PETH", sa.peth_dataframe(peth), "Peri-event histogram: rate around behaviour onsets.", False))
    if spike_file is not None:
        big = pd.read_csv(spike_file)
        tables.append(Table("Every spike" if single else "Every multiunit event", big,
                            "One row per spike / event with its time (s since LED).", always_csv=True))
        spike_file.unlink()
    jobs = []
    if figures != "none":
        kinds = tuple(sorted({v["kind"] for v in result.groups.values()}))
        for metric in ("rate_hz", "rate_fold", "rate_z"):
            jobs.append((f"overview/rate_bars_{metric}", lambda f, m=metric: sp.plot_rate_bars(f, result, m, kinds), (11, 6)))
        if result.params.get("mode") == "epochs":
            for metric in ("rate_hz", "rate_z"):
                for k in kinds:
                    jobs.append((f"overview/epoch_heatmap_{metric}_{k}",
                                 lambda f, m=metric, k=k: sp.plot_epoch_heatmap(f, result, m, k), (11, 7)))
        if single:
            jobs.append(("overview/unit_metrics", lambda f: sp.plot_unit_metrics(f, det), (11, 8)))
            jobs.append(("overview/unit_templates", lambda f: sp.plot_unit_templates(f, det), (11, 9)))
            jobs.append(("overview/population_rates", lambda f: sp.plot_population_rates(f, det, segments), (11, 6)))
        if peth is not None:
            ug = [k for k, v in result.groups.items() if v["kind"] == "unit"] or list(result.groups)[:12]
            jobs.append(("overview/peth_population", lambda f: sp.plot_peth_population(f, peth, ug), (10, 7)))
        if single and figures in ("groups", "all"):
            for name in det.names:
                jobs.append((f"per_unit_summary/{_safe(name)}", lambda f, n=name: sp.plot_unit_summary(f, det, n, segments),
                             (11, 8.5)))
    return _finish(root, result.recording, "Spike rates" + (" (single units)" if single else " (multiunit)"),
                   "single_units" if single else "multiunit", [t for t in tables if len(t.df)],
                   settings_table(result.params), jobs, pdf, result.warnings,
                   ["Firing rates on the epochs chosen in the analysis page."], log)


def _write_coding(root, tables: dict, extra_json: dict | None = None):
    d = root / "for_coding"
    d.mkdir(exist_ok=True)
    for k, df in tables.items():
        if df is not None and len(df):
            df.to_csv(d / f"{k}.csv", index=False)
    if extra_json:
        (d / "settings.json").write_text(json.dumps(extra_json, indent=2, default=str), encoding="utf-8")


def cfc_tables(res: ea.CFCResult) -> list[Table]:
    st = res.stats
    first = ["recording", "label", "lfp_source", "lfp_region", "phase_band", "phase_lo", "phase_hi", "amp_band", "amp_lo", "amp_hi",
             "n_windows", "window_time_s", "n_samples", "mi", "mi_z", "mi_p_surr", "mvl_norm", "pref_phase_deg", "mi_null_mean",
             "mi_null_sd", "n_epochs_valid", "mi_epoch_mean", "mi_epoch_sem"]
    st = st[[c for c in first if c in st]]
    wide = st.pivot_table(index=["lfp_source", "phase_band", "amp_band"], columns="label",
                          values=[c for c in ("mi", "mi_z", "mi_p_surr", "mvl_norm") if c in st], aggfunc="first", sort=False)
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    prof = []
    for (lab, s, pb, ab), p in res.profile.items():
        prof.append(pd.DataFrame({"label": lab, "lfp_source": s, "phase_band": pb, "amp_band": ab,
                                  "phase_bin_deg": res.bin_centers_deg, "amp_share_pooled": p["pooled"],
                                  "mean_amplitude_uV": p["mean_amp_uV"]}))
    prof_e = []
    for (lab, s, pb, ab), p in res.profile.items():
        pe = p["per_epoch"]
        ne, nb = pe.shape
        prof_e.append(pd.DataFrame({"label": lab, "lfp_source": s, "phase_band": pb, "amp_band": ab,
                                    "epoch": np.repeat(np.arange(1, ne + 1), nb), "phase_bin_deg": np.tile(res.bin_centers_deg, ne),
                                    "amp_share": pe.ravel()}))
    como = []
    for (lab, s), c in res.como.items():
        P, A = np.meshgrid(c["phase_hz"], c["amp_hz"], indexing="ij")
        como.append(pd.DataFrame({"label": lab, "lfp_source": s, "phase_frequency_hz": P.ravel(),
                                  "amplitude_frequency_hz": A.ravel(), "mi": c["mi"].ravel()}))
    cat = lambda l: pd.concat(l, ignore_index=True) if l else pd.DataFrame()
    pf = []
    for (lab, s, pb), d in res.phasefreq.items():
        A, P = np.meshgrid(d["amp_hz"], d["phase_deg"], indexing="ij")
        pf.append(pd.DataFrame({"label": lab, "lfp_source": s, "phase_band": pb, "amplitude_frequency_hz": A.ravel(),
                                "phase_bin_deg": P.ravel(), "amplitude_vs_mean_pct": d["map"].ravel()}))
    tc = []
    for (lab, s, pb), d in res.trig.items():
        for an, M in d["named"].items():
            if M is None:
                continue
            ok = np.isfinite(M).all(axis=1)
            if ok.any():
                tc.append(pd.DataFrame({"label": lab, "lfp_source": s, "phase_band": pb, "amp_band": an, "time_from_slow_peak_s": d["lags_s"],
                                        "amplitude_vs_mean_pct": M[ok].mean(axis=0),
                                        "sem_over_epochs": M[ok].std(axis=0, ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan,
                                        "n_epochs": int(ok.sum())}))
    tables = [
        Table("Cross-frequency coupling", st, "MAIN RESULT. One row per label x LFP source x slow band x fast band: modulation "
                                              "index (MI), its z-score and p-value against a time-shifted amplitude, and the phase of largest amplitude."),
        Table("Compare labels (wide)", wide.reset_index(), "Same numbers with one column per behaviour label."),
        Table("Per epoch", res.epoch_stats, "MI of each epoch separately (use it for statistics across epochs; blank = epoch too short or "
                                            "not every phase visited)."),
        Table("Amplitude over phase", cat(prof), "DATA OF THE PHASE-AMPLITUDE FIGURE: share of the fast amplitude in each phase bin of the slow band."),
        Table("Amplitude over phase per epoch", cat(prof_e), "Same, one block per epoch."),
        Table("Comodulogram", cat(como), "MI for a grid of slow-band x fast-band frequencies (no shuffle test)."),
        Table("Triggered depth", res.trig_stats, "ALTERNATIVE TO MI. Fast amplitude around the peaks of the slow wave: lag and size of the largest and "
                                                 "smallest value of the pooled curve (% vs mean amplitude) and the depth (largest minus smallest, mean and SEM over epochs)."),
        Table("Triggered depth per epoch", res.trig_epoch, "Depth of each epoch separately (use for statistics across epochs)."),
        Table("Triggered curves", cat(tc), "DATA OF THE 'AMPLITUDE AROUND SLOW-WAVE PEAKS' FIGURE: mean and SEM over epochs of the fast amplitude (%) at every lag."),
        Table("Phase-frequency map", cat(pf), "DATA OF THE 'AMPLITUDE BY PHASE AND FREQUENCY' FIGURE: amplitude in each slow-phase bin for every fast frequency, % vs its mean."),
        Table("Epochs used", res.epoch_info, "Every epoch used."),
        Table("Windows", res.windows, "All windows, incl. the ones left out."),
        Table("Sync QC", item_value_table(res.sync), "Synchronisation checks."),
    ]
    return [t for t in tables if t.df is not None and len(t.df)]


def cfc_jobs(res, level):
    if level == "none":
        return []
    jobs = []
    for s in res.sources:
        jobs.append((f"overview/cfc_mi_{_safe(s)}", lambda f, s=s: ea.plot_cfc_mi(f, res, s), (6, 5)))
        if res.como:
            jobs.append((f"overview/comodulogram_{_safe(s)}", lambda f, s=s: ea.plot_comodulogram(f, res, s), (9, 4)))
        if res.phasefreq:
            jobs.append((f"overview/phase_frequency_{_safe(s)}", lambda f, s=s: ea.plot_cfc_phasefreq(f, res, s), (9, 4)))
        for pb in (res.phase_bands if res.trig else []):
            jobs.append((f"overview/slow_peak_triggered_{_safe(s)}__{_safe(pb)}", lambda f, s=s, pb=pb: ea.plot_cfc_triggered(f, res, s, pb), (10, 7)))
        for pb in res.phase_bands:
            for ab in res.amp_bands:
                jobs.append((f"phase_amplitude/{_safe(s)}__{_safe(pb)}__{_safe(ab)}",
                             lambda f, s=s, pb=pb, ab=ab: ea.plot_cfc_profile(f, res, s, pb, ab), (6.2, 4.4)))
    return jobs


def export_cfc(res: ea.CFCResult, out_dir, figures="groups", pdf=False, log=print):
    root = _make_folder(out_dir, res.recording, "cross_frequency_coupling")
    tables = cfc_tables(res)
    _write_coding(root, {"cfc_stats": res.stats, "cfc_per_epoch": res.epoch_stats, "epochs_used": res.epoch_info,
                         "cfc_triggered_stats": res.trig_stats, "cfc_triggered_per_epoch": res.trig_epoch}, res.params)
    notes = ["Phase-amplitude coupling: phase of the slow band vs amplitude of the fast band (0 deg = peak of the slow wave).",
             "MI is small by nature; judge it with the z-score / p of the shifted-amplitude test. A sharp, non-sinusoidal "
             "slow wave or a broad fast band close to the slow band can create spurious coupling."]
    return _finish(root, res.recording, "Cross-frequency coupling", "cross_frequency_coupling", tables, settings_table(res.params),
                   cfc_jobs(res, figures), pdf, res.warnings, notes, log)


def spectro_tables(res: ea.SpectroResult) -> list[Table]:
    long_ = ea.spectro_epoch_table(res)
    mean_rows = []
    for (lab, s), S in res.spec.items():
        for mode in ("db", "pct", "abs"):
            M = ea.normalize_spec(S, res.t, res.baseline, mode).mean(axis=0)
            F, T = np.meshgrid(res.freqs, res.t, indexing="ij")
            mean_rows.append(pd.DataFrame({"label": lab, "lfp_source": s, "scale": mode, "frequency_hz": F.ravel(),
                                           "time_s": T.ravel(), "value": M.ravel()}))
    mean = pd.concat(mean_rows, ignore_index=True)
    tc = long_.groupby(["label", "lfp_source", "band", "time_s"], sort=False).agg(
        n_epochs=("epoch", "nunique"), power_mean=("power", "mean"), power_sem=("power", ea._sem),
        db_mean=("power_db_vs_baseline", "mean"), db_sem=("power_db_vs_baseline", ea._sem)).reset_index()
    tables = [
        Table("Band change summary", res.summary, "MAIN RESULT. Power of each band in the response window vs the baseline window "
                                                  "(per epoch, in dB), averaged over epochs, with paired tests."),
        Table("Band power over time", tc, "Mean and SEM over epochs of band power at each time point (data of the time-course figure)."),
        Table("Band power per epoch", long_, "Band power of EVERY epoch at every time point (for your own statistics).", always_csv=True),
        Table("Mean spectrogram", mean, "Mean spectrogram over epochs (frequency x time) as dB, % and absolute power.", always_csv=True),
        Table("Epochs used", res.epochs, "Every segment used and the alignment point (s since LED)."),
        Table("Windows", res.windows, "All windows, incl. the ones left out."),
        Table("Sync QC", item_value_table(res.sync), "Synchronisation checks."),
    ]
    return [t for t in tables if t.df is not None and len(t.df)]


def spectro_jobs(res, level):
    if level == "none":
        return []
    jobs = []
    nl = len({k[0] for k in res.spec})
    for s in res.sources:
        for mode in ("db", "abs"):
            jobs.append((f"overview/spectrogram_{_safe(s)}_{mode}", lambda f, s=s, mode=mode: ea.plot_spectrogram(f, res, s, mode),
                         (3.8 * nl + 1.3, 3.6)))
        jobs.append((f"overview/band_time_course_{_safe(s)}", lambda f, s=s: ea.plot_band_timecourse(f, res, s), (6.4, 2.2 * len(res.bands) + 1)))
        jobs.append((f"overview/band_change_{_safe(s)}", lambda f, s=s: ea.plot_band_change(f, res, s), (6, 4.2)))
    return jobs


def export_spectrogram(res: ea.SpectroResult, out_dir, figures="groups", pdf=False, log=print):
    root = _make_folder(out_dir, res.recording, "spectrogram")
    tables = spectro_tables(res)
    _write_coding(root, {"band_change_summary": res.summary, "epochs_used": res.epochs}, res.params)
    np.savez_compressed(root / "for_coding" / "spectrogram_arrays.npz", freqs=res.freqs, t=res.t,
                        **{f"{l}__{s}": a for (l, s), a in res.spec.items()})
    notes = ["Spectrogram aligned to the behaviour segments (0 s = alignment point). dB = 10 x log10(power / mean power of the "
             "epoch's own baseline window). Power is in uV^2/Hz.",
             "for_coding/spectrogram_arrays.npz holds every epoch's spectrogram (epochs x frequencies x times) per label and source."]
    return _finish(root, res.recording, "Time-resolved spectrogram", "spectrogram", tables, settings_table(res.params),
                   spectro_jobs(res, figures), pdf, res.warnings, notes, log)


def acg_tables(res: ea.ACGResult) -> list[Table]:
    first = ["recording", "label", "group", "kind", "region", "n_windows", "window_time_s", "n_spikes", "rate_hz", "burst_frac",
             "burst_rate_hz", "spikes_per_burst", "royer_bi", "isi_cv", "isi_cv2", "isi_median_ms", "refr_viol", "theta_index",
             "theta_psd_ratio", "theta_peak_hz", "low_n"]
    st = res.stats[[c for c in first if c in res.stats]]
    order = {g: i for i, g in enumerate(res.groups)}
    st = st.assign(_k=st["group"].map(order)).sort_values(["_k", "label"], kind="stable").drop(columns="_k")
    vals = [c for c in ("n_spikes", "rate_hz", "burst_frac", "royer_bi", "isi_cv2", "theta_index") if c in st]
    wide = st.pivot_table(index=["group", "kind", "region"], columns="label", values=vals, aggfunc="first", sort=False)
    wide.columns = [f"{a}|{b}" for a, b in wide.columns]
    ac = ea.acg_table(res)
    tables = [
        Table("Bursting and rhythm", st, "MAIN RESULT. One row per label x unit / group: burst fraction, Royer burst index, ISI CV / CV2, "
                                         "refractory violations and theta rhythmicity of the spikes."),
        Table("Compare labels (wide)", wide.reset_index(), "Same numbers with one column per behaviour label."),
        Table("Per epoch", res.epoch_stats, "Rate, burst fraction and CV2 of each epoch (epochs with too few spikes left out)."),
        Table("Autocorrelograms", ac, "DATA OF THE ACG FIGURES: rate of other spikes (Hz) at each lag, fine and wide.", always_csv=len(ac) > 150_000),
        Table("Windows", res.windows, "All windows, incl. the ones left out."),
        Table("Sync QC", item_value_table(res.sync), "Synchronisation checks."),
    ]
    return [t for t in tables if t.df is not None and len(t.df)]


def acg_jobs(res, level):
    if level == "none":
        return []
    jobs = [("overview/burst_metrics", lambda f: ea.plot_burst_metrics(f, res), (8, 8)),
            ("overview/burst_metrics_rate_ratio", lambda f: ea.plot_burst_metrics(f, res, ("rate_hz", "burst_rate_hz", "refr_viol", "theta_psd_ratio")), (8, 8)),
            ("overview/acg_fine_all", lambda f: ea.plot_acg(f, res, rng="fine", max_groups=40), (9, 8)),
            ("overview/acg_wide_all", lambda f: ea.plot_acg(f, res, rng="wide", max_groups=40), (9, 8))]
    if level in ("groups", "all"):
        for g in res.groups:
            for r_ in ("fine", "wide"):
                jobs.append((f"per_group_acg/{_safe(g)}__{r_}", lambda f, g=g, r_=r_: ea.plot_acg(f, res, [g], r_), (5, 3.2)))
    return jobs


def export_acg(res: ea.ACGResult, out_dir, figures="groups", pdf=False, log=print):
    root = _make_folder(out_dir, res.recording, "autocorrelogram_bursting")
    tables = acg_tables(res)
    _write_coding(root, {"bursting_stats": res.stats, "per_epoch": res.epoch_stats, "autocorrelograms": ea.acg_table(res)}, res.params)
    notes = ["ACG = autocorrelogram. Pairs of spikes are only counted inside the same epoch. Rate = other spikes per second at "
             "that lag, given a spike at 0.",
             "Burst: ISI shorter than the burst limit in the settings. A single unit with many ISIs < 2 ms is contaminated, a multiunit "
             "group always has them."]
    return _finish(root, res.recording, "Autocorrelogram and bursting", "autocorrelogram_bursting", tables, settings_table(res.params),
                   acg_jobs(res, figures), pdf, res.warnings, notes, log)


def population_tables(res: ea.PopulationResult) -> list[Table]:
    d = res.decoder
    dec = pd.DataFrame([{"model": d["model"], "units": d["n_units"], "epochs": d["n_epochs"], "samples": d["n_samples"],
                         "folds": d["n_folds"], "accuracy": d["accuracy"], "balanced_accuracy": d["balanced_accuracy"],
                         "auc": d["auc"], "chance": d["chance_balanced"], "null_mean": d["null_balanced_mean"],
                         "null_sd": d["null_balanced_sd"], "null_95": d["null_balanced_95"], "p_perm": d["p_perm"],
                         "permutations": d["n_perm"]}])
    conf = d["confusion"].rename_axis("true label").reset_index()
    pv = pd.DataFrame([res.pv_stats])
    corr = pd.DataFrame(res.pv_epoch_corr, columns=[f"{l} #{e}" for l, e in zip(res.epochs["label"], res.epochs["epoch"])])
    corr.insert(0, "epoch", [f"{l} #{e}" for l, e in zip(res.epochs["label"], res.epochs["epoch"])])
    pred = d["predictions"]
    tables = [
        Table("Decoder", dec, "MAIN RESULT. Cross-validated decoding of the behaviour label from the population rates: balanced accuracy "
                              "(chance = 1 / labels), AUC (2 labels) and permutation p."),
        Table("Confusion matrix", conf, "Share of each true label (rows) predicted as each label (columns)."),
        Table("Unit weights", res.weights, "Weight of every unit in the decoder fitted on all data (standardised rates)."),
        Table("Population vector similarity", pv, "Mean correlation between population vectors of epochs with the same label vs "
                                                  "different labels, and the permutation test."),
        Table("Epoch x epoch correlation", corr, "Correlation matrix of the population vectors of all epochs."),
        Table("Label x label correlation", res.pv_label.rename_axis("label").reset_index(),
              "Correlation of the mean population vectors (z-scored over all epochs: with 2 labels the between-label value is -1 "
              "by construction; the diagonal is the split-half reliability)."),
    ]
    if getattr(res, "pca", None):
        pca = res.pca
        tables += [
            Table("PCA per component", pca["per_pc"].assign(centroid_distance=pca["centroid_dist"], centroid_p_perm=pca["p_perm"]),
                  "PCA of the epoch population vectors: variance of each component, whether the labels differ on it "
                  "(uncorrected) and the permutation test of the distance between label centroids."),
            Table("PCA scores", pca["scores"], "Coordinates of every epoch on the first components."),
            Table("PCA loadings", pca["loadings"].rename_axis("unit").reset_index(), "Weight of every unit in each component."),
        ]
    tables += [
        Table("Epoch rates", res.epoch_rates, "Mean rate (Hz) of every unit in every epoch: the input of the analysis."),
        Table("Decoding over time", res.time_decoding, "Balanced accuracy in each time bin around the alignment point, with the shuffled-label null."),
        Table("Predictions", pred, "True and predicted label of every sample, from the cross-validation.", always_csv=len(pred) > 150_000),
        Table("Samples", res.samples, "Rate of every unit in every sample (epoch or time bin).", always_csv=len(res.samples) > 150_000),
        Table("Windows", res.windows, "All windows, incl. the ones left out."),
        Table("Sync QC", item_value_table(res.sync), "Synchronisation checks."),
    ]
    return [t for t in tables if t.df is not None and len(t.df)]


def population_jobs(res, level):
    if level == "none":
        return []
    return [("overview/population_vectors", lambda f: ea.plot_pv_matrix(f, res), (9, 4.2)),
            ("overview/decoder", lambda f: ea.plot_decoder(f, res), (12, 4)),
            ("overview/pca", lambda f: ea.plot_pca(f, res), (10, 8)),
            ("overview/decoding_over_time", lambda f: ea.plot_time_decoding(f, res), (6.6, 3.8))]


def export_population(res: ea.PopulationResult, out_dir, figures="groups", pdf=False, log=print):
    root = _make_folder(out_dir, res.recording, "population_decoder")
    tables = population_tables(res)
    d = res.decoder
    _write_coding(root, {"epoch_rates": res.epoch_rates, "samples": res.samples, "unit_weights": res.weights,
                         "decoder_predictions": d["predictions"], "decoding_over_time": res.time_decoding},
                  {**res.params, "decoder": {k: v for k, v in d.items() if k not in ("null", "confusion", "predictions")},
                   "pv_stats": res.pv_stats})
    np.save(root / "for_coding" / "pv_epoch_correlation.npy", res.pv_epoch_corr)
    np.save(root / "for_coding" / "decoder_null_balanced_accuracy.npy", d["null"])
    notes = ["Decoder: standardisation + linear classifier, cross-validation that never splits an epoch between training and test. "
             "p = share of label-shuffled runs that decode at least as well.",
             "Population-vector similarity between neighbouring epochs can be high just because the state drifts over time: "
             "do not read a label difference as a code without the decoder."]
    return _finish(root, res.recording, "Population vectors and decoder", "population_decoder", tables, settings_table(res.params),
                   population_jobs(res, figures), pdf, res.warnings, notes, log)


def tracking_tables(tr: spa.Tracking) -> list[Table]:
    a = tr.arena
    t0, t1 = tr.t_range
    interval = f"{0 if t0 is None else t0:g} - {'end' if t1 is None else format(t1, 'g')}"
    summ = {"recording": tr.mouse, "video frames used": tr.n_range, "interval (s since LED)": interval,
            "duration (min)": round(tr.duration_s / 60, 2), "fps": tr.fps,
            "LED frame": tr.led_frame, "followed body part": tr.params["position_part"],
            "head vector from": ", ".join(tr.params["head_from"]), "head vector to": ", ".join(tr.params["head_to"]),
            "arena width (cm)": round(a["width_cm"], 2), "arena height (cm)": round(a["height_cm"], 2),
            "pixels per cm": round(a["px_per_cm"], 3), "arena bounds source": a["bounds"],
            "% frames with position": round(100 * float(np.isfinite(tr.x_cm).mean()), 2),
            "% frames with head direction": round(100 * float(np.isfinite(tr.hd_deg).mean()), 2),
            "median speed (cm/s)": round(float(np.nanmedian(tr.speed_cm_s)), 2),
            "distance travelled (m)": round(float(np.nansum(tr.speed_cm_s) / tr.fps / 100), 2)}
    tab = spa.tracking_table(tr)
    return [Table("Summary", item_value_table(summ), "Calibration and quality of the tracking."),
            Table("Body part quality", tr.qc, "For every body part: likelihood, tracking jumps removed and gaps."),
            Table("Tracking per frame", tab, "Position, speed and head direction of every video frame, t = 0 at the LED (same clock as the ephys).",
                  always_csv=True)]


def tracking_jobs(tr, level):
    if level == "none":
        return []
    return [("overview/trajectory", lambda f: spa.plot_trajectory(f, tr), (9, 6)),
            ("overview/head_direction", lambda f: spa.plot_head_direction(f, tr), (9, 4.5)),
            ("overview/kinematics_first_2min", lambda f: spa.plot_kinematics(f, tr, 0.0, 120.0), (9, 6))]


def export_tracking(tr: spa.Tracking, out_dir, figures="summary", pdf=False, log=print):
    root = _make_folder(out_dir, tr.mouse, "tracking")
    tables = tracking_tables(tr)
    _write_coding(root, {"tracking_per_frame": spa.tracking_table(tr), "body_part_quality": tr.qc}, tr.params)
    notes = ["Position in cm from the top-left corner of the arena as seen in the video (y points DOWN). Head direction: 0 = right, "
             "90 = up, counter-clockwise. t = 0 is the LED frame, the same clock as the ephys."]
    return _finish(root, tr.mouse, "Behaviour tracking", "tracking", tables, settings_table(tr.params), tracking_jobs(tr, figures), pdf,
                   tr.warnings, notes, log)


def spatial_tables(res: spa.SpatialResult) -> list[Table]:
    first = ["recording", "label", "group", "kind", "region", "cell_type", "place_cell", "hd_cell", "n_windows", "time_place_s", "arena_coverage_pct",
             "n_spikes_place", "mean_rate_hz", "peak_rate_hz", "peak_x_cm", "peak_y_cm", "info_bits_spike", "info_p_surr", "info_q", "info_z",
             "info_null_95", "info_bits_s", "sparsity", "n_fields", "field_area_cm2", "coherence", "stability", "stab_p_surr", "stability_blocks",
             "place_explained_by_hd_r", "info_expected_from_hd", "speed_score", "low_n_place"]
    hd_first = ["recording", "label", "group", "kind", "region", "cell_type", "hd_cell", "place_cell", "time_hd_s", "n_spikes_hd", "mean_rate_hd_hz",
                "hd_peak_rate_hz", "pref_dir_deg", "mvl", "mvl_p_surr", "mvl_q", "mvl_z", "mvl_null_95", "mvl_null_99", "hd_info_bits_spike", "hd_info_p_surr",
                "hd_width_deg", "hd_stability", "hd_stab_p_surr", "hd_pref_shift_halves_deg", "hd_explained_by_place_r", "mvl_expected_from_place",
                "speed_score", "low_n_hd"]
    st = res.stats
    order = {g: i for i, g in enumerate(res.groups)}
    st = st.assign(_k=st["group"].map(order)).sort_values(["_k", "label"], kind="stable").drop(columns="_k")
    out = []
    if res.maps:
        out.append(Table("Place cells", st[[c for c in first if c in st]], "MAIN RESULT (place). One row per label x unit / group: spatial information, "
                         "its shuffle p-value, sparsity, fields and split-half stability."))
    if res.hd:
        out.append(Table("Head direction cells", st[[c for c in hd_first if c in st]], "MAIN RESULT (direction). One row per label x unit / group: "
                         "preferred direction, MVL of the tuning curve, shuffle p-value and the 99th-percentile threshold."))
    mt, ht = spa.maps_table(res), spa.hd_table(res)
    if len(res.class_summary):
        out.append(Table("Cell type counts", res.class_summary, "How many units pass the place / head-direction criteria per label and region, and how many "
                         "would pass the shuffle test alone by chance (5%)."))
    if len(res.fields):
        out.append(Table("Place fields", res.fields, "One row per place field: centre, area, peak and mean rate inside, mean rate outside the fields."))
    if len(res.remap):
        out.append(Table("Remapping", res.remap, "Same unit in two labels: map correlation (compare with the stability within each label), peak shift, rate index, "
                         "direction curve correlation."))
    if res.decode:
        out.append(Table("Decoding", pd.DataFrame([{"label": k, "units": v["n_units"], "time bin (s)": v["bin_s"], "bins": v["n_bins"],
                         "median position error (cm)": v["median_err_cm"], "shuffled median (cm)": v["null_median_cm"], "p position": v["p_pos"],
                         "median direction error (deg)": v["median_err_hd_deg"], "shuffled median (deg)": v["null_median_hd_deg"], "p direction": v["p_hd"]}
                         for k, v in res.decode.items()]), "Cross-validated Bayesian decoding of position and head direction from the population "
                         "(error vs the same error after shifting the decoded sequence in time)."))
    out += [Table("Place maps (data)", mt, "DATA OF THE MAP FIGURES: rate, spike count and time spent in every bin.", always_csv=len(mt) > 100_000),
            Table("Head direction curves (data)", ht, "DATA OF THE TUNING-CURVE FIGURES."),
            Table("Time spent per bin", spa.occupancy_table(res), "Seconds spent in every bin of the arena, per label.", always_csv=True),
            Table("Windows", res.windows, "All windows, incl. the ones left out."),
            Table("Sync QC", item_value_table(res.sync), "Synchronisation checks.")]
    return [t for t in out if t.df is not None and len(t.df)]


def spatial_jobs(res, level, rate_scale="raw"):
    if level == "none":
        return []
    labs = sorted(res.stats["label"].unique())
    jobs = []
    for lab in labs:
        if res.maps:
            jobs.append((f"overview/place_maps__{_safe(lab)}", lambda f, lab=lab: spa.plot_rate_maps(f, res, lab, scale=rate_scale), (12, 9)))
        if res.hd:
            jobs.append((f"overview/hd_tuning__{_safe(lab)}", lambda f, lab=lab: spa.plot_hd_tuning(f, res, lab), (12, 9)))
    if res.maps:
        jobs.append(("overview/place_metrics", lambda f: spa.plot_spatial_metrics(f, res, "place"), (8, 9)))
        jobs.append(("overview/place_metrics_by_region", lambda f: spa.plot_spatial_metrics(f, res, "place", by="region"), (6, 9)))
    if res.hd:
        jobs.append(("overview/hd_metrics", lambda f: spa.plot_spatial_metrics(f, res, "hd"), (8, 9)))
        jobs.append(("overview/hd_metrics_by_region", lambda f: spa.plot_spatial_metrics(f, res, "hd", by="region"), (6, 9)))
    if len(res.remap):
        jobs.append(("overview/remapping", lambda f: spa.plot_remapping(f, res), (11, 7)))
    for lab in res.decode:
        jobs.append((f"overview/decoding__{_safe(lab)}", lambda f, lab=lab: spa.plot_decoding(f, res, lab), (13, 6.5)))
    if level in ("groups", "all"):
        for lab in labs:
            for g in res.groups:
                if (lab, g) in res.maps:
                    jobs.append((f"per_group_place/{_safe(g)}__{_safe(lab)}", lambda f, g=g, lab=lab: spa.plot_place_unit(f, res, g, lab, scale=rate_scale), (9, 6)))
                if (lab, g) in res.hd:
                    jobs.append((f"per_group_hd/{_safe(g)}__{_safe(lab)}", lambda f, g=g, lab=lab: spa.plot_hd_unit(f, res, g, lab), (8, 6)))
    return jobs


def export_spatial(res: spa.SpatialResult, out_dir, figures="groups", pdf=False, log=print, rate_scale="raw"):
    root = _make_folder(out_dir, res.recording, "spatial_firing")
    tables = spatial_tables(res)
    _write_coding(root, {"spatial_stats": res.stats, "place_maps": spa.maps_table(res), "head_direction_curves": spa.hd_table(res),
                         "occupancy": spa.occupancy_table(res), "epochs": res.epoch_info, "place_fields": res.fields,
                         "remapping": res.remap, "cell_type_counts": res.class_summary}, res.params)
    notes = ["Only frames inside the chosen windows, with a valid position and speed above the minimum, and the spikes in those frames, are used.",
             "Significance: the spike train is shifted in time against the behaviour (spike count and bursting are kept). A place cell usually "
             "needs spatial information above the shuffles AND a stable map; a head direction cell an MVL above the 99th percentile.",
             "Check that the shuffle count is high enough for the p-value you need: the smallest p-value is 1/(shuffles+1)."]
    return _finish(root, res.recording, "Spatial firing (place and head direction)", "spatial_firing", tables, settings_table(res.params),
                   spatial_jobs(res, figures, rate_scale), pdf, res.warnings, notes, log)


def trajectory_tables(res: tj.TrajResult) -> list[Table]:
    tables = [
        Table("Dimensionality", res.dimensionality, "Participation ratio (effective number of dimensions) and components for 80% of the "
                                                    "variance, for all analysed bins and for each label."),
        Table("Geometry per epoch", res.geometry, "MAIN RESULT. One row per epoch: neural speed, path length per second, dispersion, "
                                                  "distance to the label centroid, tangling, running speed."),
        Table("Label separation", res.separation, "Distance between the label centroids in the latent space with the permutation p "
                                                  "(epoch labels shuffled), for all bins and for speed-matched bins."),
        Table("Subspace overlap", res.overlap, "Alignment index: share of the variance of one label captured by the k-dimensional "
                                               "subspace of the other, with the random-subspace null, and the principal angles."),
        Table("Behaviour decoding", res.decoding, "Cross-validated ridge decoding (contiguous blocks) of speed, x, y and head direction "
                                                  "from the latent components and from all units; p from behaviour shifted in time."),
        Table("Component vs behaviour", res.pc_behaviour, "Correlation of every component with speed, x, y, cos and sin of head direction."),
        Table("Neural vs running speed", res.xcorr, "Lagged correlation between the speed of the trajectory and the running speed, with "
                                                    "the 95th percentile of |r| when behaviour is shifted.", always_csv=True),
        Table("Aligned trajectories", tj.aligned_table(res), "Mean and SEM over epochs of each component around the epoch start / end.",
              always_csv=True),
        Table("Explained variance", pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(res.explained))],
                                                  "variance_ratio": res.explained}), "Variance explained by each component."),
        Table("Loadings", res.loadings, "Weight of every unit on every component."),
        Table("Latent bins", tj.bins_table(res), "Position of the trajectory (components) and behaviour in every analysed bin.", always_csv=True),
        Table("Held-out predictions", res.decoding_pred, "Prediction of behaviour for every analysed bin from a model that did not see it.",
              always_csv=True),
        Table("Epochs used", res.epochs, "Every epoch used (s since LED)."),
        Table("Windows", res.windows, "All windows, incl. the ones left out."),
        Table("Sync QC", item_value_table(res.sync), "Synchronisation checks."),
    ]
    c = res.cycle
    if c is not None:
        ct = tj.cycle_tables(c)
        tables = [
            Table("Cycle stage metrics", ct["cycle_stage_metrics"], "MAIN RESULT of the cycle-locked analysis. Per label and stage: tangling Q, divergence D, "
                  "loop radius, shift of the loop centroid from stage 1 (with the odd/even noise floor) and translation index."),
            Table("Cycle distance between stages", ct["cycle_distance"], "Response distance between stages (RMS difference of the denoised cycles / RMS "
                  "deviation within a cycle). distance_half_data is comparable with noise_floor_odd_even (same amount of data)."),
            Table("Cycle subspace overlap", ct["cycle_overlap"], "Variance of the compared stage captured by the first k PCs of the reference stage / own k PCs "
                  "(1 = same subspace; same_stage_odd_even_overlap = ceiling given noise)."),
            Table("Cycle distance between labels", ct["cycle_label_distance"], "Response distance between labels at the same stage, with the noise floor."),
            Table("Cycle counts", ct["cycle_counts"], "Cycles, duration and mean running speed of every label and stage."),
            Table("Cycle projections", ct["cycle_projections"], "Loops in the shared PCs and the cycle-specific PCs (phase 0 deg = LFP peak).", always_csv=True),
            Table("Cycle rates", ct["cycle_rates"], "Firing rate of every unit by phase bin for every label and stage (Hz).", always_csv=True),
            Table("Cycle settings", item_value_table(c.params), "Settings of the cycle-locked analysis."),
        ] + tables
    return [t for t in tables if t.df is not None and len(t.df)]


def trajectory_jobs(res, level):
    if level == "none":
        return []
    jobs = []
    if res.cycle is not None:
        jobs += [("overview/cycle_loops", lambda f: tj.plot_cycles(f, res), (5.6 * len(res.cycle.labels), 7)),
                 ("overview/cycle_geometry", lambda f: tj.plot_cycle_metrics(f, res), (14, 8))]
    jobs += [("overview/space_by_label", lambda f: tj.plot_space(f, res), (13, 4.6)),
            ("overview/geometry", lambda f: tj.plot_geometry(f, res), (13, 7))]
    if res.aligned["t"] is not None:
        jobs.append(("overview/aligned", lambda f: tj.plot_aligned(f, res), (13, 7)))
    if res.behaviour:
        for b in ("speed", "x", "y", "hd"):
            jobs.append((f"overview/space_by_{b}", lambda f, b=b: tj.plot_space(f, res, b), (13, 4.6)))
        jobs.append(("overview/behaviour", lambda f: tj.plot_behaviour(f, res), (14, 8)))
    return jobs


def export_trajectories(res: tj.TrajResult, out_dir, figures="groups", pdf=False, log=print):
    root = _make_folder(out_dir, res.recording, "neural_trajectories")
    tables = trajectory_tables(res)
    _write_coding(root, {"trajectory_geometry": res.geometry, "trajectory_dimensionality": res.dimensionality,
                         "trajectory_separation": res.separation, "trajectory_overlap": res.overlap,
                         "trajectory_decoding": res.decoding, "trajectory_xcorr": res.xcorr, "trajectory_bins": tj.bins_table(res),
                         "epochs_used": res.epochs, **(tj.cycle_tables(res.cycle) if res.cycle is not None else {})}, res.params)
    notes = ["Cycle-locked loops (if enabled): Rate of every unit by LFP phase bin, averaged over the cycles of a stage, "
             "soft-normalised r/(range+c), PCA on all label x stage x phase together. Noise floors = odd vs even cycles of the same stage.",
             "Rates: counts in short bins, Gaussian smoothing, square root, z-score per unit; PCA on the analysed bins of all labels (one shared space).",
             "Decoding uses contiguous blocks for cross-validation and a time-shifted behaviour as null; a high R2 means the population "
             "carries the behaviour, not that it is caused by it.",
             "With few epochs per label the permutation p cannot go below 1/(number of distinct label assignments)."]
    return _finish(root, res.recording, "Neural trajectories", "neural_trajectories", tables, settings_table(res.params),
                   trajectory_jobs(res, figures), pdf, res.warnings, notes, log)


_GROUP_COLUMNS = {
    "mouse": ("Mouse", "Name of the mouse folder inside the master folder."),
    "mouse_group": ("Group", "Experimental group of the mouse (groups.csv or the table in the GUI)."),
    "unit_group": ("Unit group", "The 'group' column of the original export (channel group, region, unit...)."),
    "n_obs": ("Averaged observations", "Units / channels / windows averaged inside the mouse to get the mouse value."),
    "n_mice": ("Mice", "Number of mice (the real n)."), "mean": ("Mean over mice", "Mean of the mouse values."),
    "sem": ("SEM over mice", "Standard error of the mean over mice."),
    "test": ("Test", "between_groups: group A vs B at the same label (permutation test on mouse means). "
                     "between_labels: label A vs B inside a group, paired by mouse (sign-flip permutation). "
                     "group_x_label: is the label A->B change different between groups. vs_reference_value: against chance / 0 / 1."),
    "mouse_group_a": ("Group A", ""), "mouse_group_b": ("Group B", ""), "label_a": ("Label A", ""), "label_b": ("Label B", ""),
    "n_a": ("n mice A", ""), "n_b": ("n mice B", ""), "mean_a": ("Mean A", ""), "mean_b": ("Mean B", ""),
    "diff": ("Difference (B - A)", ""), "effect": ("Effect size", "Hedges g (between groups) or dz (paired / vs value)."),
    "effect_name": ("Effect size type", ""), "p": ("p (permutation)", "Permutation p on mouse means; smallest possible value depends on n."),
    "p_param": ("p (t-test)", "Welch / paired / one-sample t-test, for reference."),
    "p_rank": ("p (rank test)", "Mann-Whitney / Wilcoxon, for reference."),
    "q_fdr": ("q (FDR)", "Benjamini-Hochberg across all tests of the same metric and test type."),
    "significant": ("q < 0.05", ""), "metric": ("Metric", "Metric id (see the 'Metrics' sheet)."),
    "spearman_r": ("Spearman r", "Rank correlation across mice."), "behaviour": ("Behaviour measure", ""),
}
COLUMNS.update(_GROUP_COLUMNS)


def group_tables(res) -> list[Table]:
    col = res.col
    mice = pd.DataFrame({"mouse": col.mice, "group": [col.groups[m] for m in col.mice]})
    mice["analyses_used"] = [", ".join(sorted(col.index[(col.index["mouse"] == m) & col.index["used"]]["analysis"])) for m in col.mice]
    idx = col.index.drop(columns=["mtime"]).rename(columns={"path": "folder"})
    tabs = [Table("Mice", mice, "Mice found in the master folder, their group and which analyses were available."),
            Table("Exports", idx, "Every export folder found; 'used' says which ones entered the dataset.")]
    if col.settings_check is not None and len(col.settings_check):
        tabs.append(Table("Settings differ", col.settings_check,
                          "Settings that are NOT identical in all mice: results of those mice may not be comparable."))
    gs = grp.group_spectra(res)
    if len(gs):
        tabs.append(Table("LFP spectra by group", gs, "Mean and SEM over mice of the LFP power spectrum, per group, label and region.", always_csv=True))
    metrics = pd.DataFrame({"metric": list(res.titles), "description": list(res.titles.values()),
                            "n_mouse_rows": [len(res.mouse_tables[k]) for k in res.titles]})
    tabs.append(Table("Metrics", metrics, "All metrics analysed; each row of the mouse tables is one mouse x label x key."))
    if res.tests is not None and len(res.tests):
        t = res.tests
        tabs.append(Table("Significant", t[t["significant"] == True], "Tests with q < 0.05 (FDR)."))
        tabs.append(Table("All tests", t, "Every test: group comparisons, label comparisons (paired) and interactions."))
    if res.desc is not None and len(res.desc):
        tabs.append(Table("Descriptives", res.desc, "Mean and SEM over mice for every metric, group and label."))
    if res.behaviour is not None and len(res.behaviour):
        tabs.append(Table("Behaviour per mouse", res.behaviour, "Open-field measures from the tracking, per mouse and label."))
    if res.correlations is not None and len(res.correlations):
        tabs.append(Table("Behaviour vs ephys", res.correlations,
                          "Spearman correlation across mice between speed / time moving and each ephys metric, per label."))
    big = pd.concat(list(res.mouse_tables.values()), ignore_index=True, sort=False)
    tabs.append(Table("Mouse-level data", big, "THE data behind every test: one value per mouse, metric, label and key.", False))
    return tabs


def group_jobs(res, level):
    if level == "none":
        return []
    jobs = [("overview/effect_sizes", lambda f: grp.plot_overview(f, res), (8, 6))]
    if ("lfp_power", "spectra_mean") in res.col.tables:
        jobs.append(("overview/lfp_spectra", lambda f: grp.plot_group_spectra(f, res), (10, 6)))
    if ("spatial_firing", "place_maps") in res.col.tables:
        jobs += [("overview/place_maps_normalised", lambda f: grp.plot_group_place_maps(f, res, "norm"), (8, 6)),
                 ("overview/place_maps_raw", lambda f: grp.plot_group_place_maps(f, res, "raw"), (8, 6))]
    if level == "summary":
        return jobs
    for mid in res.mouse_tables:
        jobs.append((f"metrics/{_safe(mid)}", (lambda f, m=mid: grp.plot_metric(f, res, m)), (12, 4)))
    return jobs


def export_group(res, out_dir, figures="groups", pdf=False, log=print):
    col = res.col
    root = _make_folder(out_dir, "group", "analysis")
    merged = root / "merged_dataset"
    merged.mkdir()
    dic = []
    for (an, stem), df in col.tables.items():
        df.to_csv(merged / f"{an}__{stem}.csv", index=False)
        dic += [dict(file=f"{an}__{stem}.csv", column=c, meaning=explain(c) or pretty(c)) for c in df.columns]
    pd.DataFrame(dic).to_csv(merged / "data_dictionary.csv", index=False)
    (merged / "settings_per_mouse.json").write_text(json.dumps({f"{m}|{a}": s for (m, a), s in col.settings.items()},
                                                                 indent=2, default=str), encoding="utf-8")
    _write_coding(root, {"mouse_level_data": pd.concat(list(res.mouse_tables.values()), ignore_index=True, sort=False),
                         "tests": res.tests, "descriptives": res.desc, "behaviour_per_mouse": res.behaviour,
                         "behaviour_vs_ephys": res.correlations})
    tables = group_tables(res)
    notes = ["Unit of replication = mouse: units / channels / windows are averaged inside each mouse first.",
             "p-values are permutation tests on mouse means (exact when the number of permutations allows); q = Benjamini-Hochberg.",
             f"merged_dataset/ holds {len(col.tables)} merged tables (all mice stacked; 'mouse', 'mouse_group', 'label' columns added).",
             "Labels / epochs are kept exactly as exported: every comparison is made label by label, and paired across labels."]
    return _finish(root, "group", "Group analysis", "analysis", tables, item_value_table({"master_folder": str(col.master),
                   "mice": len(col.mice), "groups": dict(pd.Series(col.groups).value_counts())}), group_jobs(res, figures),
                   pdf, res.warnings, notes, log)

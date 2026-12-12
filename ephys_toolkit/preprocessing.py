from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import spikeinterface as si
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre


SEGMENT = 0
DEFAULT_BLOCK = 1
DEFAULT_LED_CHANNEL = "ADC1"
DEFAULT_LED_THRESHOLD_UV = 4000 * 1000
DEFAULT_LFP_FMIN, DEFAULT_LFP_FMAX, DEFAULT_LFP_RESAMPLE = 0.5, 150.0, 1000.0
DEFAULT_SPIKE_FMIN, DEFAULT_SPIKE_FMAX = 600.0, 6000.0
DEFAULT_CAR_ALPHA = 1.0
CAR_SCOPES = ("global", "region")
MIN_CAR_CHANNELS = 16
METADATA_FILE = "preprocessing_metadata.json"
RECORDING_FILE = "recording.json"
AUX_PREFIXES = ("ADC", "AUX")


def find_raw_dir(mouse_dir: Path) -> Path | None:
    mouse_dir = Path(mouse_dir)
    if not mouse_dir.is_dir():
        return None
    if (mouse_dir / RECORDING_FILE).is_file():
        return mouse_dir
    found = sorted(p for p in mouse_dir.iterdir()
                   if p.is_dir() and p.name.lower().startswith("record node"))
    return found[0] if found else None


def parse_channel_spec(text: str, available: list[str]) -> list[str]:
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\D*)(\d+)\s*-\s*(\D*)(\d+)", part)
        if m and m.group(1) == (m.group(3) or m.group(1)):
            out += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
        else:
            out.append(part)
    missing = [c for c in out if c not in available]
    if missing:
        raise ValueError(f"Channels not found: {missing}")
    return out


def list_mice(root: Path) -> dict[str, Path]:
    root = Path(root)
    if not root.is_dir():
        return {}
    if find_raw_dir(root) is not None:
        return {root.name: root}
    return {p.name: p for p in sorted(root.iterdir()) if find_raw_dir(p) is not None}


def segment_durations(rec) -> list[float]:
    fs = float(rec.get_sampling_frequency())
    return [rec.get_num_samples(segment_index=i) / fs for i in range(rec.get_num_segments())]


def read_binary_spec(path) -> dict:
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec.get("format", "binary") != "binary":
        raise ValueError(f"{path.name}: unsupported format '{spec['format']}' (only 'binary' is described by this file).")
    missing = [k for k in ("file", "sampling_frequency_hz", "n_channels") if k not in spec]
    if missing:
        raise ValueError(f"{path.name} is missing {missing}.")
    n = int(spec["n_channels"])
    names = [str(c) for c in spec.get("channel_names") or [f"CH{i + 1}" for i in range(n)]]
    if len(names) != n or len(set(names)) != n:
        raise ValueError(f"{path.name}: 'channel_names' must be {n} unique names.")
    aux = [str(c) for c in spec.get("aux_channels", [])]
    unknown = sorted(set(aux) - set(names))
    if unknown:
        raise ValueError(f"{path.name}: auxiliary channels {unknown} are not in 'channel_names'.")
    gain = spec.get("gain_to_uV", 1.0)
    gain = [float(g) for g in gain] if isinstance(gain, (list, tuple)) else [float(gain)] * n
    if len(gain) != n:
        raise ValueError(f"{path.name}: 'gain_to_uV' must be one number or {n} numbers.")
    data_file = Path(spec["file"])
    if not data_file.is_absolute():
        data_file = path.parent / data_file
    return {"file": data_file, "fs": float(spec["sampling_frequency_hz"]), "n_channels": n,
            "dtype": str(spec.get("dtype", "int16")), "gain_to_uV": gain,
            "offset_to_uV": float(spec.get("offset_to_uV", 0.0)),
            "file_offset_bytes": int(spec.get("file_offset_bytes", 0)), "channel_names": names, "aux_channels": aux}


def load_binary(raw_dir: Path, log=print):
    spec = read_binary_spec(Path(raw_dir) / RECORDING_FILE)
    if not spec["file"].is_file():
        raise FileNotFoundError(f"Data file not found: {spec['file']}")
    item = np.dtype(spec["dtype"]).itemsize
    payload = spec["file"].stat().st_size - spec["file_offset_bytes"]
    if payload % (item * spec["n_channels"]):
        raise ValueError(f"{spec['file'].name}: {payload} bytes is not a whole number of {spec['n_channels']}-channel "
                         f"{spec['dtype']} samples. Check n_channels, dtype and file_offset_bytes.")
    rec = se.BinaryRecordingExtractor(
        file_paths=[str(spec["file"])], sampling_frequency=spec["fs"], dtype=spec["dtype"],
        num_channels=spec["n_channels"], channel_ids=spec["channel_names"], file_offset=spec["file_offset_bytes"],
        gain_to_uV=spec["gain_to_uV"], offset_to_uV=[spec["offset_to_uV"]] * spec["n_channels"])
    rec.annotate(raw_format="binary", aux_channels=spec["aux_channels"])
    log(f"Flat binary: {spec['file'].name}, {spec['n_channels']} channels, {spec['dtype']}, {spec['fs']:g} Hz")
    return rec


def load_recording(raw_dir: Path, block_index: int = DEFAULT_BLOCK, stream_name: str | None = None,
                   segment_index: int | None = None, log=print):
    if (Path(raw_dir) / RECORDING_FILE).is_file():
        if segment_index not in (None, 0):
            raise ValueError("A flat binary file has a single segment.")
        return load_binary(raw_dir, log)
    kwargs = {"block_index": block_index}
    if stream_name:
        kwargs["stream_name"] = stream_name
    rec = se.OpenEphysBinaryRecordingExtractor(Path(raw_dir), **kwargs)
    n_seg = rec.get_num_segments()
    if n_seg > 1:
        durs = segment_durations(rec)
        listing = ", ".join(f"{i}: {d / 60:.2f} min" for i, d in enumerate(durs))
        if segment_index is None:
            segment_index = int(np.argmax(durs))
            log(f"This block has {n_seg} segments ({listing}). Using the longest (segment {segment_index}); "
                "set 'Segment' to choose another one.")
        elif not 0 <= segment_index < n_seg:
            raise ValueError(f"Segment {segment_index} does not exist ({n_seg} segments: {listing}).")
        rec = rec.select_segments([segment_index])
    elif segment_index not in (None, 0):
        raise ValueError(f"This block has a single segment; segment {segment_index} does not exist.")
    rec.annotate(raw_format="openephys")
    return rec


def channel_id_map(rec) -> dict[str, object]:
    return {str(c): c for c in rec.channel_ids}


def aux_channels(rec) -> list[str]:
    declared = rec.get_annotation("aux_channels") if "aux_channels" in rec.get_annotation_keys() else None
    if declared is not None:
        return [str(c) for c in declared]
    return [c for c in channel_id_map(rec) if c.upper().startswith(AUX_PREFIXES)]


def neural_channels(rec) -> list[str]:
    aux = set(aux_channels(rec))
    return [c for c in channel_id_map(rec) if c not in aux]


def recording_summary(rec) -> dict:
    fs = float(rec.get_sampling_frequency())
    n = rec.get_num_frames(segment_index=SEGMENT)
    return {
        "fs": fs,
        "n_samples": n,
        "duration_s": n / fs,
        "n_channels": rec.get_num_channels(),
        "neural_channels": neural_channels(rec),
        "aux_channels": aux_channels(rec),
        "all_channels": list(channel_id_map(rec)),
    }


def select_channels(rec, names: list[str]):
    ids = channel_id_map(rec)
    missing = [n for n in names if n not in ids]
    if missing:
        raise ValueError(f"Channels not found in recording: {missing}")
    return rec.channel_slice(channel_ids=[ids[n] for n in names])


def read_led_trace(rec, channel: str = DEFAULT_LED_CHANNEL, log=print) -> np.ndarray:
    ids = channel_id_map(rec)
    if channel not in ids:
        raise ValueError(f"Synchronisation channel '{channel}' not found. Available: {list(ids)}")
    try:
        trace = rec.get_traces(segment_index=SEGMENT, channel_ids=[ids[channel]], return_scaled=True)
    except Exception:
        log("LED channel has no gain information: using raw values (adjust the threshold).")
        trace = rec.get_traces(segment_index=SEGMENT, channel_ids=[ids[channel]], return_scaled=False)
    return np.asarray(trace, dtype=np.float32).squeeze()


def auto_led_threshold(trace: np.ndarray) -> float:
    lo, hi = np.percentile(trace, [1, 99])
    return float((lo + hi) / 2)


def find_led_onset(trace: np.ndarray, threshold: float, fs: float | None = None,
                   edge_fraction: float = 0.1) -> tuple[int, str]:
    above = trace > threshold
    if not above.any():
        raise RuntimeError(f"No sample above threshold ({threshold:.0f}). "
                           "Lower the threshold or use auto_led_threshold().")
    if above[0]:
        return 0, ("Signal already above threshold at sample 0: LED onset may precede the "
                   "recording, or the threshold is too low.")
    cross = int(np.flatnonzero(above[1:] & ~above[:-1])[0]) + 1
    return _refine_onset(trace, cross, fs, edge_fraction)


def _refine_onset(trace: np.ndarray, cross: int, fs: float | None, edge_fraction: float = 0.1) -> tuple[int, str]:
    span = int(0.5 * fs) if fs else 15000
    lo_seg = trace[max(0, cross - span):max(1, cross - span // 10)]
    hi_seg = trace[cross:cross + max(2, span // 2)]
    low, high = float(np.median(lo_seg)), float(np.percentile(hi_seg, 90))
    if high <= low:
        return cross, ""
    level = low + edge_fraction * (high - low)
    below = np.flatnonzero(trace[max(0, cross - span):cross] <= level)
    if below.size == 0:
        return cross, "Signal never returned to baseline before the crossing: check the onset manually."
    return int(max(0, cross - span) + below[-1] + 1), ""


def find_led_onsets(trace: np.ndarray, threshold: float, fs: float, min_interval_s: float = 1.0,
                    edge_fraction: float = 0.1) -> np.ndarray:
    """All LED onsets (rising edges at least min_interval_s apart), each placed like find_led_onset."""
    above = trace > threshold
    cross = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if above[0]:
        cross = np.r_[0, cross]
    keep, last = [], -np.inf
    for c in cross:
        if c - last >= min_interval_s * fs:
            keep.append(int(c))
        last = c
    out = [0 if c == 0 else _refine_onset(trace, c, fs, edge_fraction)[0] for c in keep]
    return np.asarray(out, np.int64)


def write_sync_events(processed_dir, events_s, log=print) -> list[Path]:
    """Add the LED event times (s since the first onset) to existing preprocessing metadata, without reprocessing."""
    processed_dir = Path(processed_dir)
    events = [float(v) for v in events_s]
    written = []
    for name in (METADATA_FILE, "lfp_metadata.json", "spike_metadata.json"):
        p = processed_dir / name
        if p.exists():
            meta = json.loads(p.read_text())
            meta.setdefault("synchronization", {})["events_s"] = events
            p.write_text(json.dumps(meta, indent=2, default=str))
            written.append(p)
    if not written:
        raise FileNotFoundError(f"No preprocessing metadata in {processed_dir}: run the preprocessing first.")
    log(f"{len(events)} LED events written to {len(written)} metadata files.")
    return written


def synchronize(rec, start_sample: int):
    n = rec.get_num_frames(segment_index=SEGMENT)
    return rec.frame_slice(start_frame=int(start_sample), end_frame=n)


def to_uV(rec):
    if hasattr(spre, "scale_to_uV") and rec.has_scaleable_traces():
        return spre.scale_to_uV(rec)
    return rec


def make_lfp(rec_uv, fmin=DEFAULT_LFP_FMIN, fmax=DEFAULT_LFP_FMAX,
             resample_hz=DEFAULT_LFP_RESAMPLE, log=print):
    fs = float(rec_uv.get_sampling_frequency())
    lfp = spre.bandpass_filter(rec_uv, freq_min=fmin, freq_max=fmax)
    factor = max(1, int(round(fs / resample_hz)))
    if factor == 1:
        return lfp
    if not hasattr(spre, "decimate"):
        return spre.resample(lfp, resample_rate=resample_hz)
    out = spre.decimate(lfp, decimation_factor=factor)
    eff = out.get_sampling_frequency()
    if abs(eff - resample_hz) > 1e-6 * resample_hz:
        log(f"LFP effective rate: {eff:.4f} Hz (requested {resample_hz:g} Hz; "
            f"recording rate {fs:.4f} Hz is not an exact multiple).")
    return out


def make_spike_filtered(rec_uv, fmin=DEFAULT_SPIKE_FMIN, fmax=DEFAULT_SPIKE_FMAX):
    return spre.bandpass_filter(rec_uv, freq_min=fmin, freq_max=fmax)


def car_groups(channels: list[str], regions: dict | None, scope: str = "global") -> list[list[str]]:
    if scope not in CAR_SCOPES:
        raise ValueError(f"CAR scope must be one of {CAR_SCOPES}.")
    if scope == "global":
        return [list(channels)]
    owner = {c: r for r, chs in (regions or {}).items() for c in chs}
    groups: dict[str, list[str]] = {}
    for c in channels:
        groups.setdefault(owner.get(c, "(no region)"), []).append(c)
    return list(groups.values())


def subtract_median(x: np.ndarray, groups_idx: list[list[int]], alpha: float) -> np.ndarray:
    out = np.array(x, dtype=np.float32, copy=True)
    for idx in groups_idx:
        out[:, idx] -= alpha * np.median(x[:, idx], axis=1, keepdims=True)
    return out


def make_spike(rec_uv, fmin=DEFAULT_SPIKE_FMIN, fmax=DEFAULT_SPIKE_FMAX,
               car_alpha=DEFAULT_CAR_ALPHA, groups: list[list[str]] | None = None, log=print):
    filt = make_spike_filtered(rec_uv, fmin, fmax)
    if car_alpha == 0:
        return filt
    ids = channel_id_map(filt)
    groups = groups or [list(ids)]
    if car_alpha == 1:
        if len(groups) == 1:
            return spre.common_reference(filt, reference="global", operator="median")
        return spre.common_reference(filt, reference="global", operator="median",
                                     groups=[[ids[c] for c in g] for g in groups])
    gb = filt.get_total_samples() * filt.get_num_channels() * 4 / 1e9
    log(f"CAR alpha={car_alpha} != 1 requires an in-memory copy (~{gb:.1f} GB).")
    names = list(ids)
    traces = subtract_median(filt.get_traces(), [[names.index(c) for c in g] for g in groups], car_alpha)
    return si.NumpyRecording(
        traces_list=[traces.astype(np.float32)],
        sampling_frequency=filt.get_sampling_frequency(),
        channel_ids=filt.channel_ids,
    )


def check_params(fs, lfp_fmin, lfp_fmax, lfp_resample, spike_fmin, spike_fmax, car_alpha, car_scope="global"):
    if not 0 < lfp_fmin < lfp_fmax:
        raise ValueError("LFP band: need 0 < min < max.")
    if lfp_resample > fs:
        raise ValueError(f"Resample rate cannot exceed the recording rate ({fs:.0f} Hz).")
    if lfp_fmax >= lfp_resample / 2:
        raise ValueError("LFP max frequency must be below half the resample rate (Nyquist).")
    if not 0 < spike_fmin < spike_fmax < fs / 2:
        raise ValueError(f"Spike band: need 0 < min < max < {fs / 2:.0f} Hz.")
    if not 0 <= car_alpha <= 1:
        raise ValueError("CAR alpha must be between 0 and 1.")
    if car_scope not in CAR_SCOPES:
        raise ValueError(f"CAR scope must be one of {CAR_SCOPES}.")


def get_qc_traces(rec, led_sample, channels, mode="raw", t0=30.0, dur=10.0,
                  lfp_fmin=DEFAULT_LFP_FMIN, lfp_fmax=DEFAULT_LFP_FMAX,
                  lfp_resample=DEFAULT_LFP_RESAMPLE,
                  spike_fmin=DEFAULT_SPIKE_FMIN, spike_fmax=DEFAULT_SPIKE_FMAX,
                  car_alpha=DEFAULT_CAR_ALPHA, car_scope="global", regions=None, log=print):
    sub = to_uV(select_channels(synchronize(rec, led_sample), channels))
    if mode == "lfp":
        view = make_lfp(sub, lfp_fmin, lfp_fmax, lfp_resample, log)
    elif mode == "spike":
        view = make_spike_filtered(sub, spike_fmin, spike_fmax)
    else:
        view = sub
    fs = float(view.get_sampling_frequency())
    n = view.get_num_frames(segment_index=SEGMENT)
    s0, s1 = int(t0 * fs), min(n, int((t0 + dur) * fs))
    if s0 >= s1:
        raise ValueError(f"Time window outside the recording (synchronised duration {n / fs:.1f} s).")
    x = np.asarray(view.get_traces(segment_index=SEGMENT, start_frame=s0, end_frame=s1), dtype=np.float32)
    if mode == "spike" and car_alpha > 0:
        groups = car_groups(list(channels), regions, car_scope)
        x = subtract_median(x, [[channels.index(c) for c in g] for g in groups], car_alpha)
    return x, fs


def minmax_decimate(y: np.ndarray, max_points: int = 20000):
    n = len(y)
    if n <= max_points:
        return np.arange(n), y
    k = int(np.ceil(n / (max_points / 2)))
    m = n // k * k
    blocks = y[:m].reshape(-1, k)
    out = np.empty(2 * blocks.shape[0], dtype=y.dtype)
    out[0::2], out[1::2] = blocks.min(1), blocks.max(1)
    return np.repeat(np.arange(0, m, k), 2), out


def build_metadata(*, fs, led_channel, led_threshold_uv, led_sample, bad_channels,
                   analysis_channels, regions, led_method="auto",
                   lfp_fmin, lfp_fmax, lfp_resample, spike_fmin, spike_fmax, car_alpha,
                   car_scope="global", raw_format=None, aux=(), led_events=None,
                   raw_dir=None, block_index=None, segment_index=None) -> dict:
    return {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "spikeinterface_version": si.__version__,
        "raw_data_dir": str(raw_dir),
        "raw_format": raw_format,
        "aux_channels": list(aux),
        "open_ephys_block_index": block_index,
        "open_ephys_segment_index": segment_index,
        "raw_sampling_frequency_hz": fs,
        "synchronization": {
            "channel": led_channel,
            "threshold": led_threshold_uv,
            "method": led_method,
            "start_sample": int(led_sample),
            "start_time_s": led_sample / fs,
            "events_s": [float((e - led_sample) / fs) for e in (led_events if led_events is not None else [led_sample])],
        },
        "quality_control": {"excluded_channels": list(bad_channels)},
        "analysis_channels": list(analysis_channels),
        "anatomical_assignment": {"regions": {k: list(v) for k, v in regions.items()}},
        "lfp_processing": {
            "filter": "bandpass", "fmin_hz": lfp_fmin, "fmax_hz": lfp_fmax,
            "resample_hz_requested": lfp_resample,
        },
        "spike_processing": {
            "filter": "bandpass", "fmin_hz": spike_fmin, "fmax_hz": spike_fmax,
            "reference": "median", "reference_coefficient": car_alpha, "reference_scope": car_scope,
        },
    }


def save_recording(rec, out_dir: Path, name: str, metadata: dict, log=print):
    folder = Path(out_dir) / name
    rec.save(folder=folder, format="binary", overwrite=True)
    (Path(out_dir) / f"{name}_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    return folder


def run_pipeline(rec, led_sample, out_dir, *, bad_channels=(), regions=None,
                 lfp_fmin=DEFAULT_LFP_FMIN, lfp_fmax=DEFAULT_LFP_FMAX, lfp_resample=DEFAULT_LFP_RESAMPLE,
                 spike_fmin=DEFAULT_SPIKE_FMIN, spike_fmax=DEFAULT_SPIKE_FMAX, car_alpha=DEFAULT_CAR_ALPHA,
                 car_scope="global", save_lfp=True, save_spike=True,
                 led_channel=DEFAULT_LED_CHANNEL, led_threshold_uv=None, led_method="auto", led_events=None,
                 raw_dir=None, block_index=None, segment_index=None, log=print) -> dict:
    fs = float(rec.get_sampling_frequency())
    analysis = [c for c in neural_channels(rec) if c not in bad_channels]
    if not analysis:
        raise RuntimeError("No analysis channels left after excluding bad channels.")
    regions = {r: [c for c in chs if c in analysis] for r, chs in (regions or {}).items()}
    regions = {r: chs for r, chs in regions.items() if chs}
    unused = sorted(set(c for chs in (regions or {}).values() for c in chs) ^ set(analysis))
    if not regions:
        log("WARNING: no channel is assigned to a region: region averages and region groups will not be available.")
    elif unused:
        log(f"Channels without a region: {unused}")
    check_params(fs, lfp_fmin, lfp_fmax, lfp_resample, spike_fmin, spike_fmax, car_alpha, car_scope)
    ref_groups = car_groups(analysis, regions, car_scope)
    if car_alpha > 0:
        small = [g for g in ref_groups if len(g) < 3]
        if small:
            log(f"WARNING: median reference over fewer than 3 channels is not meaningful: {small}")
        if any(3 <= len(g) < MIN_CAR_CHANNELS for g in ref_groups):
            log(f"WARNING: median reference over fewer than {MIN_CAR_CHANNELS} channels. If a spike is visible on a large "
                "share of them (tetrodes, few-channel probes) the median contains the spike: part of it is subtracted "
                "from its own channels and added, inverted, to the others. Consider CAR alpha = 0 or a reference channel.")
        if car_scope == "region":
            log("Median reference per region: " + "; ".join(", ".join(g) for g in ref_groups))

    sync = synchronize(rec, led_sample)
    log(f"Synchronised duration: {sync.get_total_duration():.2f} s (start sample {led_sample:,})")
    proc = to_uV(select_channels(sync, analysis))
    log(f"Analysis channels ({len(analysis)}): {analysis}")

    metadata = build_metadata(
        fs=fs, led_channel=led_channel, led_threshold_uv=led_threshold_uv, led_sample=led_sample, led_method=led_method,
        bad_channels=bad_channels, analysis_channels=analysis, regions=regions,
        lfp_fmin=lfp_fmin, lfp_fmax=lfp_fmax, lfp_resample=lfp_resample,
        spike_fmin=spike_fmin, spike_fmax=spike_fmax, car_alpha=car_alpha, car_scope=car_scope,
        raw_format=rec.get_annotation("raw_format") if "raw_format" in rec.get_annotation_keys() else None,
        aux=aux_channels(rec), led_events=led_events, raw_dir=raw_dir, block_index=block_index, segment_index=segment_index)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if save_lfp:
        log("Computing and saving LFP ...")
        lfp = make_lfp(proc, lfp_fmin, lfp_fmax, lfp_resample, log)
        metadata["lfp_processing"]["resample_hz_effective"] = float(lfp.get_sampling_frequency())
        log(f"LFP sampling frequency: {lfp.get_sampling_frequency():.4f} Hz")
        results["lfp"] = save_recording(lfp, out_dir, "lfp", metadata, log)
        log(f"LFP saved to: {results['lfp']}")
    if save_spike:
        log("Computing and saving spike band ...")
        spike = make_spike(proc, spike_fmin, spike_fmax, car_alpha, ref_groups, log)
        log(f"Spike-band sampling frequency: {spike.get_sampling_frequency():.1f} Hz")
        results["spike"] = save_recording(spike, out_dir, "spike", metadata, log)
        log(f"Spike band saved to: {results['spike']}")

    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2, default=str))
    log(f"Metadata written to: {out_dir / METADATA_FILE}")
    return results

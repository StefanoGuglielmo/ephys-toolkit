import json

import numpy as np
import pytest

from conftest import quiet
from ephys_toolkit import core
from ephys_toolkit import preprocessing as pp

FS = 20000.0


def _write_binary(folder, data, names, aux=(), gain=0.5, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    data.astype(np.int16).tofile(folder / "amplifier.dat")
    spec = {"file": "amplifier.dat", "sampling_frequency_hz": FS, "n_channels": data.shape[1], "dtype": "int16",
            "gain_to_uV": gain, "channel_names": names, "aux_channels": list(aux), **extra}
    (folder / pp.RECORDING_FILE).write_text(json.dumps(spec))
    return folder


def test_binary_import_scaling_and_aux_channels(tmp_path):
    raw = np.arange(40, dtype=np.int16).reshape(10, 4)
    mouse = _write_binary(tmp_path / "m1", raw, ["A", "B", "C", "SYNC"], aux=["SYNC"])
    assert pp.find_raw_dir(mouse) == mouse
    assert pp.list_mice(tmp_path) == {"m1": mouse}
    rec = pp.load_recording(pp.find_raw_dir(mouse), log=quiet)
    info = pp.recording_summary(rec)
    assert info["neural_channels"] == ["A", "B", "C"] and info["aux_channels"] == ["SYNC"]
    x = pp.to_uV(rec).get_traces()
    assert np.allclose(x, raw * 0.5)


def test_binary_import_rejects_inconsistent_size(tmp_path):
    mouse = _write_binary(tmp_path / "m", np.zeros((10, 3)), ["A", "B", "C"])
    spec = json.loads((mouse / pp.RECORDING_FILE).read_text())
    spec["n_channels"], spec["channel_names"] = 4, ["A", "B", "C", "D"]
    (mouse / pp.RECORDING_FILE).write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="whole number"):
        pp.load_recording(mouse, log=quiet)


def test_binary_spec_validation(tmp_path):
    mouse = _write_binary(tmp_path / "m", np.zeros((10, 2)), ["A", "B"], aux=["X"])
    with pytest.raises(ValueError, match="auxiliary"):
        pp.load_recording(mouse, log=quiet)


def test_aux_prefixes_for_open_ephys_names():
    import spikeinterface as si
    rec = si.NumpyRecording([np.zeros((10, 5), np.float32)], FS, channel_ids=["CH1", "CH2", "AUX1", "ADC1", "ADC2"])
    assert pp.neural_channels(rec) == ["CH1", "CH2"]


def test_car_groups():
    chans = ["a", "b", "c", "d", "e"]
    regions = {"R1": ["a", "b"], "R2": ["c", "d"]}
    assert pp.car_groups(chans, regions, "global") == [chans]
    assert pp.car_groups(chans, regions, "region") == [["a", "b"], ["c", "d"], ["e"]]
    with pytest.raises(ValueError):
        pp.car_groups(chans, regions, "probe")


def test_regional_median_reference_removes_regional_noise():
    import spikeinterface as si
    rng = np.random.default_rng(0)
    n = 20000
    shared1, shared2 = rng.normal(0, 50, n), rng.normal(0, 50, n)
    x = rng.normal(0, 5, (n, 6))
    x[:, :3] += shared1[:, None]
    x[:, 3:] += shared2[:, None]
    names = [f"CH{i}" for i in range(6)]
    rec = si.NumpyRecording([x.astype(np.float32)], FS, channel_ids=names)
    regions = {"R1": names[:3], "R2": names[3:]}

    def resid(scope, alpha):
        out = pp.make_spike(rec, 300.0, 6000.0, alpha, pp.car_groups(names, regions, scope), log=quiet)
        return out.get_traces(start_frame=2000, end_frame=18000).std(axis=0).mean()

    region_lazy, region_mem, glob = resid("region", 1.0), resid("region", 0.999), resid("global", 1.0)
    assert region_lazy < 0.3 * glob
    assert region_mem == pytest.approx(region_lazy, rel=0.02)


def test_pipeline_on_binary_recording(tmp_path):
    rng = np.random.default_rng(1)
    n, onset = int(6 * FS), int(1.5 * FS)
    neural = rng.normal(0, 20, (n, 4))
    led = np.where(np.arange(n) >= onset, 3000.0, 0.0) + rng.normal(0, 5, n)
    mouse = _write_binary(tmp_path / "m", np.column_stack([neural, led]), ["CH1", "CH2", "CH3", "CH4", "LED"],
                          aux=["LED"], gain=1.0)
    rec = pp.load_recording(pp.find_raw_dir(mouse), log=quiet)
    trace = pp.read_led_trace(rec, "LED", log=quiet)
    s, msg = pp.find_led_onset(trace, pp.auto_led_threshold(trace), FS)
    assert abs(s - onset) <= 2
    out = pp.run_pipeline(rec, s, mouse / "processed", regions={"CA1": ["CH1", "CH2"], "PFC": ["CH3", "CH4"]},
                          car_scope="region", lfp_resample=1000.0, led_channel="LED", raw_dir=mouse, log=quiet)
    assert set(out) == {"lfp", "spike"}
    meta, _ = core.load_metadata(mouse / "processed" / "spike")
    assert meta["raw_format"] == "binary" and meta["aux_channels"] == ["LED"]
    assert meta["spike_processing"]["reference_scope"] == "region"
    lfp = core.load_recording(mouse / "processed" / "lfp")
    assert lfp.get_sampling_frequency() == pytest.approx(1000.0)
    assert lfp.get_num_samples() == pytest.approx((n - s) / FS * 1000, abs=2)
    assert [str(c) for c in lfp.channel_ids] == ["CH1", "CH2", "CH3", "CH4"]

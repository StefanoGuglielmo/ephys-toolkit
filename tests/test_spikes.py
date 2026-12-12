import numpy as np

from conftest import quiet
from ephys_toolkit import spikes as sa
import synth


def _match(found_s, truth_s, tol_s=0.0005):
    idx = np.searchsorted(found_s, truth_s)
    lo = np.abs(found_s[np.clip(idx - 1, 0, len(found_s) - 1)] - truth_s)
    hi = np.abs(found_s[np.clip(idx, 0, len(found_s) - 1)] - truth_s)
    return np.minimum(lo, hi) <= tol_s


def test_detection_recovers_ground_truth(mouse, detection):
    det = detection
    for i, ch in enumerate(det.channels):
        found = det.samples[(det.ch == i) & det.good] / det.fs
        truth = mouse["truth"][ch]
        hit = _match(found, truth).mean()
        false_pos = (~_match(truth, found)).mean()
        assert hit > 0.97, (ch, hit)
        assert false_pos < 0.03, (ch, false_pos)
    assert np.allclose(det.sigma_uV, 10.0, rtol=0.15)


def test_artifacts_flagged_on_all_channels(mouse, detection):
    det = detection
    t = det.samples[det.artifact] / det.fs
    assert len(t) >= len(mouse["artifacts_s"]) * len(det.channels) * 0.9
    assert np.all(np.min(np.abs(t[:, None] - mouse["artifacts_s"][None, :]), axis=1) < 0.002)


def test_artifact_rejection_needs_enough_channels():
    s = np.array([100, 100, 100, 100])
    c = np.arange(4, dtype=np.int16)
    assert not sa.flag_artifacts(s, c, n_ch=4, fs=20000.0, min_channels=6).any()
    assert sa.flag_artifacts(s, c, n_ch=4, fs=20000.0, frac=1.0, min_channels=4).all()


def test_inactive_artifact_rejection_is_reported(mouse):
    msgs = []
    sa.run_detection(mouse["dir"], save=False, art_min_channels=20, log=msgs.append)
    assert any("artifact rejection is inactive" in m for m in msgs)


def _fake_det(times_s, ch, fs=1000.0, n=100_000, channels=("A", "B")):
    order = np.argsort(times_s)
    return sa.MuaDetection(
        mouse="m", fs=fs, n_samples=n, channels=list(channels), regions={c: "R" for c in channels},
        sigma_uV=np.ones(len(channels)), threshold_uV=np.ones(len(channels)),
        samples=np.round(np.asarray(times_s)[order] * fs).astype(np.int64), ch=np.asarray(ch, np.int16)[order],
        amp_uV=np.ones(len(ch), np.float32), artifact=np.zeros(len(ch), bool), block_s=10.0,
        block_sigma=np.ones((10, len(channels))))


def test_rates_in_windows_are_exact():
    t = np.r_[np.arange(0.5, 10, 1.0), np.arange(10.05, 20, 0.1)]
    det = _fake_det(t, np.zeros(len(t)))
    w = sa.core.single_window(0, 20_000, det.fs, "x")
    w = sa.core.split_into_blocks(w, det.fs, 10.0)
    groups = sa.build_groups(det.channels, det.regions)
    r = sa.analyze_windows(det, w, groups)
    a = r[r["group"] == "A"].sort_values("sample_start")
    assert np.allclose(a["rate_hz"], [1.0, 10.0])


def test_region_group_merges_coincident_events():
    det = _fake_det([1.0, 1.0002, 2.0], [0, 1, 0], fs=20000.0, n=60_000)
    groups = sa.build_groups(det.channels, det.regions)
    times = sa.group_event_times(det, groups, merge_ms=0.5)
    assert len(times["R"]) == 2 and len(times["A"]) == 2 and len(times["B"]) == 1


def test_peth_counts_align_to_segment_start(mouse):
    fs = synth.FS_SPIKE
    t = np.arange(0.0, 89.0, 0.01)
    det = _fake_det(t, np.zeros(len(t)), fs=fs, n=int(90 * fs), channels=("CH1", "CH2"))
    windows, *_ = sa.build_windows(mouse["dir"], det, mode="epochs", fps=synth.FPS, log=quiet)
    p = sa.compute_peth(det, {"CH1": {"kind": "channel", "idx": [0], "region": ""}}, windows,
                        pre_s=1.0, post_s=1.0, bin_s=0.1)
    assert np.allclose(np.nanmean(p.rates["CH1"]), 100.0, rtol=0.02)

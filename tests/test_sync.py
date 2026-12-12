import json

import numpy as np
import pandas as pd
import pytest

from conftest import quiet
from ephys_toolkit import core
from ephys_toolkit import preprocessing as pp
from ephys_toolkit import spatial as spa
from ephys_toolkit import spikes as sa
import synth

NOMINAL = 30.0


def _camera(true_fps, led_frame, event_times):
    """Frames at which a camera running at true_fps sees LED events at the given recording times."""
    return led_frame + np.round(np.asarray(event_times) * true_fps).astype(int)


def test_two_events_correct_drift():
    true_fps = NOMINAL * 0.997
    frames = _camera(true_fps, 100, [0.0, 1800.0])
    clock = core.fit_video_clock(frames, [0.0, 1800.0], NOMINAL)
    probe = 100 + np.array([0, 9000, 27000, 53000])
    truth = (probe - 100) / true_fps
    assert np.max(np.abs(clock.frame_to_time(probe) - truth)) < 1 / NOMINAL
    assert np.max(np.abs((probe - 100) / NOMINAL - truth)) > 5.0
    assert clock.report["video_fps_effective"] == pytest.approx(true_fps, rel=1e-4)
    assert clock.report["video_camera_drift_ppm"] == pytest.approx(-3000, abs=30)
    assert np.allclose(clock.time_to_frame(clock.frame_to_time(probe)), probe)


def test_many_events_report_residuals():
    rng = np.random.default_rng(0)
    t_ev = np.sort(rng.uniform(1, 1800, 10))
    t_ev[0] = 0.0
    frames = _camera(NOMINAL * 1.001, 0, t_ev)
    clock = core.fit_video_clock(frames, t_ev + rng.normal(0, 1e-4, 10), NOMINAL)
    assert clock.report["video_sync_n_events"] == 10
    assert clock.report["video_sync_residual_ms"] < 1e3 / NOMINAL
    assert not clock.warnings


def test_missed_event_is_flagged():
    t_ev = np.array([0.0, 600.0, 1200.0, 1800.0])
    frames = _camera(NOMINAL, 0, t_ev)
    clock = core.fit_video_clock(frames[[0, 1, 3]], t_ev[[0, 1, 2]], NOMINAL)
    assert clock.uniform and clock.warnings
    clock = core.fit_video_clock(frames, t_ev[[0, 1, 2]], NOMINAL)
    assert clock.uniform and "cannot be paired" in clock.warnings[0]


def test_single_event_is_exactly_the_old_conversion():
    clock = core.fit_video_clock([123], None, 30.02)
    f = np.arange(0, 50000, 7)
    assert clock.uniform
    assert np.array_equal(clock.frame_to_time(f), (f - 123) / 30.02)
    seg = pd.DataFrame({"label": ["a", "b"], "start_frame": [400, 9000], "end_frame": [520, 9300]})
    kw = dict(frame_offset=123, fps=30.02, fs=30000.0, n_samples=10 ** 8, epoch_type="segment")
    pd.testing.assert_frame_equal(core.build_epoch_windows(seg, **kw), core.build_epoch_windows(seg, clock=clock, **kw))


def test_frame_timestamps_handle_dropped_frames():
    t = np.arange(1000) / NOMINAL
    t[500:] += 0.2
    clock = core.fit_video_clock([10], None, NOMINAL, (np.arange(1000.0), t))
    assert not clock.uniform
    assert clock.frame_to_time(600) == pytest.approx(t[600] - t[10])
    assert clock.time_to_frame(t[700] - t[10]) == pytest.approx(700)


def test_all_led_onsets_detected():
    fs = 2000.0
    rng = np.random.default_rng(1)
    x = rng.normal(0, 5, int(60 * fs))
    onsets = (np.array([3.0, 20.0, 41.5]) * fs).astype(int)
    for o in onsets:
        x[o:o + int(0.5 * fs)] += 1000.0
    ev = pp.find_led_onsets(x, 500.0, fs)
    assert np.all(np.abs(ev - onsets) <= 1)
    assert ev[0] == pp.find_led_onset(x, 500.0, fs)[0]


def _drifting_mouse(root, true_fps, duration=60.0):
    m = synth.make_mouse(root, duration, seed=3)
    t_ev = np.array([0.0, duration - 2.0])
    pd.DataFrame({"Frame": _camera(true_fps, synth.LED_FRAME, t_ev)}).to_csv(m["dir"] / "LED_info.csv", index=False)
    pp.write_sync_events(m["dir"] / "processed", t_ev, log=quiet)
    return m


def test_epoch_windows_follow_the_recording_clock(tmp_path):
    true_fps = synth.FPS * 1.01
    m = _drifting_mouse(tmp_path, true_fps)
    meta = json.loads((m["dir"] / "processed" / "preprocessing_metadata.json").read_text())
    assert meta["synchronization"]["events_s"] == [0.0, 58.0]
    det = sa.run_detection(m["dir"], save=False, log=quiet)
    w, _, qc, warns = sa.build_windows(m["dir"], det, mode="epochs", epoch_type="segment", fps=synth.FPS, log=quiet)
    seg = core.read_scorer(m["dir"] / "exploration_segments.csv", synth.FPS).set_index(w.index)
    truth = (seg["start_frame"] - synth.LED_FRAME) / true_fps
    assert np.max(np.abs(w["sample_start"] / det.fs - truth)) < 1 / synth.FPS
    assert qc["video_sync_n_events"] == 2 and not warns


def test_place_map_recovered_under_drift(mouse, tmp_path):
    fps_true, led, fs, dur = NOMINAL * 1.005, 90, 20000.0, 400.0
    rng = np.random.default_rng(3)
    n_frames = int(dur * fps_true) + led
    from test_spatial import _walk
    x, y = _walk(n_frames, rng, fps=fps_true)
    pd.DataFrame({"frame": np.arange(n_frames), "body_x": x * 10, "body_y": y * 10,
                  "nose_x": x * 10 + 20, "nose_y": y * 10}).to_csv(tmp_path / "track.csv", index=False)
    t = (np.arange(n_frames) - led) / fps_true
    sel = t >= 0
    lam = 20 * np.exp(-((x[sel] - 15) ** 2 + (y[sel] - 35) ** 2) / (2 * 6 ** 2)) + 0.1
    cnt = rng.poisson(lam / fps_true)
    times = np.sort(np.repeat(t[sel], cnt) + rng.uniform(0, 1 / fps_true, cnt.sum()))
    det = sa.MuaDetection(mouse=mouse["dir"].name, fs=fs, n_samples=int(dur * fs), channels=["P"], regions={"P": "R"},
                          sigma_uV=np.ones(1), threshold_uV=np.ones(1), samples=np.round(times * fs).astype(np.int64),
                          ch=np.zeros(len(times), np.int16), amp_uV=np.ones(len(times)), artifact=np.zeros(len(times), bool),
                          block_s=10.0, block_sigma=np.ones((40, 1)))
    groups = {"P": {"kind": "channel", "idx": [0], "region": "R"}}
    clock = core.fit_video_clock(_camera(fps_true, led, [0.0, dur - 5.0]), [0.0, dur - 5.0], NOMINAL)
    dlc = spa.read_tracking(tmp_path / "track.csv")
    kw = dict(fps=NOMINAL, led_frame=led, position_part="body", head_from=["body"], head_to=["nose"],
              px_per_cm=10.0, bounds_px=(0, 500, 0, 500), log=quiet)
    out = {}
    for name, ck in (("corrected", clock), ("nominal", None)):
        tr = spa.process_tracking(dlc, clock=ck, **kw)
        res = spa.run_spatial(mouse["dir"], det, groups, tr, n_surrogates=0, mode="whole", fps=NOMINAL,
                              do_decode=False, do_hd=False, speed_min_cm_s=0, log=quiet)
        out[name] = res.stats.set_index("group").loc["P"]
    c, u = out["corrected"], out["nominal"]
    assert np.hypot(c["peak_x_cm"] - 15, c["peak_y_cm"] - 35) < 5
    assert c["info_bits_spike"] > 1.3 * u["info_bits_spike"]
    assert c["stability"] > u["stability"]

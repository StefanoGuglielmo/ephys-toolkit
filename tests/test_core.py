import numpy as np
import pandas as pd
import pytest

from ephys_toolkit import core
from ephys_toolkit.preprocessing import find_led_onset


def test_interval_to_samples_led_and_video_time():
    assert core.interval_to_samples(1.0, 2.0, 1000.0, 10_000) == (1000, 2000)
    assert core.interval_to_samples(4.0, 5.0, 1000.0, 10_000, time_ref="video", led_offset_s=3.0) == (1000, 2000)
    assert core.interval_to_samples(None, None, 1000.0, 10_000) == (0, 10_000)
    with pytest.raises(ValueError):
        core.interval_to_samples(1.0, 2.0, 1000.0, 10_000, time_ref="video", led_offset_s=3.0)
    with pytest.raises(ValueError):
        core.interval_to_samples(20.0, 30.0, 1000.0, 10_000)


def test_epoch_windows_convert_frames_to_samples():
    seg = pd.DataFrame({"label": ["a", "b", "a"], "start_frame": [130, 160, 50], "end_frame": [190, 220, 80]})
    w = core.build_epoch_windows(seg, frame_offset=100, fps=30.0, fs=1000.0, n_samples=5000, epoch_type="segment")
    assert list(w["sample_start"][:2]) == [1000, 2000]
    assert list(w["sample_end"][:2]) == [3000, 4000]
    assert list(w["status"]) == ["ok", "ok", "before_led"]


def test_epoch_windows_flag_truncation():
    seg = pd.DataFrame({"label": ["a"], "start_frame": [100 + 30 * 4], "end_frame": [100 + 30 * 6]})
    w = core.build_epoch_windows(seg, frame_offset=100, fps=30.0, fs=1000.0, n_samples=5000, epoch_type="segment")
    assert w["status"].iloc[0] == "truncated_end"


def test_split_into_blocks_covers_window_exactly():
    w = core.single_window(0, 95_000, 1000.0, "whole")
    b = core.split_into_blocks(w, 1000.0, 30.0)
    assert len(b) == 3
    assert b["sample_start"].iloc[0] == 0 and b["sample_end"].iloc[-1] == 95_000
    assert (b["sample_start"].to_numpy()[1:] == b["sample_end"].to_numpy()[:-1]).all()


def test_led_info_optional_fps(tmp_path):
    p = tmp_path / "LED_info.csv"
    pd.DataFrame({"Frame": [42]}).to_csv(p, index=False)
    assert core.read_led_info(p) == (42, None)
    pd.DataFrame({"Frame": [42], "fps": [59.94]}).to_csv(p, index=False)
    assert core.read_led_info(p) == (42, 59.94)
    assert core.read_led_frame(p) == 42
    pd.DataFrame({"Frame": [42], "fps": [0]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        core.read_led_info(p)


def test_scorer_times_converted_to_frames(tmp_path):
    p = tmp_path / "seg.csv"
    pd.DataFrame({"label": ["x"], "start_time_s": [2.0], "end_time_s": [3.5]}).to_csv(p, sep=";", index=False)
    df = core.read_scorer(p, fps=30.0)
    assert (df["start_frame"].iloc[0], df["end_frame"].iloc[0]) == (60, 105)


def test_led_onset_at_start_of_rising_edge():
    fs = 30000.0
    rng = np.random.default_rng(0)
    x = rng.normal(0, 5, 60000)
    onset = 30000
    ramp = np.clip((np.arange(60000) - onset) / 30.0, 0, 1)
    x += 1000 * ramp
    s, msg = find_led_onset(x, threshold=500, fs=fs)
    assert msg == ""
    assert abs(s - onset) <= 5


def test_led_onset_already_high_is_reported():
    s, msg = find_led_onset(np.full(1000, 10.0), threshold=5.0, fs=1000.0)
    assert s == 0 and msg

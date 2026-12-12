import numpy as np
import pandas as pd
import pytest

from conftest import quiet
from ephys_toolkit import spatial as spa
from ephys_toolkit import spikes as sa


def test_spatial_information_analytic_values():
    p = np.full(100, 0.01)
    assert spa._info_bits(np.full(100, 3.0), p)[0] == pytest.approx(0.0, abs=1e-12)
    half = np.r_[np.full(50, 2.0), np.zeros(50)]
    assert spa._info_bits(half, p)[0] == pytest.approx(1.0)
    quarter = np.r_[np.full(25, 4.0), np.zeros(75)]
    assert spa._info_bits(quarter, p)[0] == pytest.approx(2.0)


def _walk(n, rng, size=50.0, speed=15.0, fps=30.0):
    x, y = np.empty(n), np.empty(n)
    x[0] = y[0] = size / 2
    ang = 0.0
    for i in range(1, n):
        ang += rng.normal(0, 0.3)
        nx_, ny_ = x[i - 1] + speed / fps * np.cos(ang), y[i - 1] + speed / fps * np.sin(ang)
        if not (1 < nx_ < size - 1 and 1 < ny_ < size - 1):
            ang += np.pi
            nx_, ny_ = x[i - 1], y[i - 1]
        x[i], y[i] = nx_, ny_
    return x, y


def test_flat_tracking_csv_sleap_layout(tmp_path):
    p = tmp_path / "session.analysis.csv"
    pd.DataFrame({"track": ["track_0"] * 3, "frame_idx": [2, 0, 5], "instance.score": [0.9] * 3,
                  "nose.x": [1.0, 2.0, 3.0], "nose.y": [4.0, 5.0, 6.0], "nose.score": [0.8, 0.9, 0.95],
                  "tail.x": [7.0, 8.0, 9.0], "tail.y": [1.0, 1.0, 1.0]}).to_csv(p, index=False)
    d = spa.read_tracking(p)
    assert list(d.frames) == [0, 2, 5]
    assert d.names == ["nose", "tail"]
    assert list(d.parts["nose"]["x"]) == [2.0, 1.0, 3.0]
    assert list(d.parts["nose"]["lik"]) == [0.9, 0.8, 0.95]
    assert list(d.parts["tail"]["lik"]) == [1.0, 1.0, 1.0]


def test_flat_tracking_rejects_multiple_animals(tmp_path):
    p = tmp_path / "two.csv"
    pd.DataFrame({"track": ["a", "b"], "frame_idx": [0, 0], "nose.x": [1, 2], "nose.y": [1, 2]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        spa.read_tracking(p)


def test_dlc_csv_still_read_by_dispatcher(tmp_path):
    cols = pd.MultiIndex.from_tuples([("scorer", p, c) for p in ("nose", "ear") for c in ("x", "y", "likelihood")],
                                     names=["scorer", "bodyparts", "coords"])
    pd.DataFrame(np.ones((5, 6)), columns=cols).to_csv(tmp_path / "vidDLC_net.csv")
    d = spa.read_tracking(tmp_path / "vidDLC_net.csv")
    assert d.names == ["nose", "ear"] and len(d.frames) == 5


def test_place_field_recovered(mouse, tmp_path):
    fps, led, fs, dur = 30.0, 90, 20000.0, 400.0
    rng = np.random.default_rng(3)
    n_frames = int(dur * fps) + led
    x, y = _walk(n_frames, rng)
    pd.DataFrame({"frame": np.arange(n_frames), "body_x": x * 10, "body_y": y * 10,
                  "nose_x": x * 10 + 20, "nose_y": y * 10}).to_csv(tmp_path / "track.csv", index=False)
    tr = spa.process_tracking(spa.read_tracking(tmp_path / "track.csv"), fps=fps, led_frame=led, position_part="body",
                              head_from=["body"], head_to=["nose"], px_per_cm=10.0, bounds_px=(0, 500, 0, 500), log=quiet)
    t = (np.arange(n_frames) - led) / fps
    sel = t >= 0
    lam = 20 * np.exp(-((x[sel] - 15) ** 2 + (y[sel] - 35) ** 2) / (2 * 6 ** 2)) + 0.1
    cnt = rng.poisson(lam / fps)
    place_t = np.repeat(t[sel], cnt) + rng.uniform(0, 1 / fps, cnt.sum())
    noise_t = rng.uniform(0, dur, 300)
    times = np.r_[place_t, noise_t]
    ch = np.r_[np.zeros(len(place_t)), np.ones(len(noise_t))].astype(np.int16)
    o = np.argsort(times)
    det = sa.MuaDetection(mouse=mouse["dir"].name, fs=fs, n_samples=int(dur * fs), channels=["P", "N"],
                          regions={"P": "R", "N": "R"}, sigma_uV=np.ones(2), threshold_uV=np.ones(2),
                          samples=np.round(times[o] * fs).astype(np.int64), ch=ch[o], amp_uV=np.ones(len(o)),
                          artifact=np.zeros(len(o), bool), block_s=10.0, block_sigma=np.ones((40, 2)))
    groups = {c: {"kind": "channel", "idx": [i], "region": "R"} for i, c in enumerate(det.channels)}
    res = spa.run_spatial(mouse["dir"], det, groups, tr, n_surrogates=100, mode="whole", fps=fps, do_decode=False,
                          do_hd=False, speed_min_cm_s=0, log=quiet)
    st = res.stats.set_index("group")
    assert np.hypot(st.loc["P", "peak_x_cm"] - 15, st.loc["P", "peak_y_cm"] - 35) < 6
    assert st.loc["P", "info_p_surr"] < 0.05
    assert st.loc["P", "info_bits_spike"] > 5 * st.loc["N", "info_bits_spike"]

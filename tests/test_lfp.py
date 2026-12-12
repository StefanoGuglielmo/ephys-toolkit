import numpy as np
import pytest

from conftest import quiet
from ephys_toolkit import lfp as la
import synth


def test_band_power_of_sinusoid_matches_variance():
    fs, amp = 1000.0, 50.0
    t = np.arange(int(60 * fs)) / fs
    x = (amp * np.sin(2 * np.pi * 8.0 * t))[:, None]
    f, p = la.welch_psd(x, fs, 2.0)
    bp = la.band_powers(f, p, {"theta": (5.0, 10.0)}, total_range=(1.0, 100.0))
    assert bp["theta"]["abs"][0] == pytest.approx(amp ** 2 / 2, rel=0.02)
    assert bp["theta"]["rel"][0] == pytest.approx(1.0, abs=1e-3)
    assert bp["theta"]["peak_hz"][0] == pytest.approx(8.0, abs=0.5)


def test_line_noise_interpolation_removes_peak():
    fs = 1000.0
    rng = np.random.default_rng(0)
    t = np.arange(int(30 * fs)) / fs
    x = (rng.normal(0, 1, len(t)) + 5 * np.sin(2 * np.pi * 50 * t))[:, None]
    f, p = la.welch_psd(x, fs, 1.0)
    q = la.interpolate_line_noise(f, p, 50.0)
    k = np.argmin(np.abs(f - 50))
    assert p[0, k] > 50 * np.median(p[0])
    assert q[0, k] < 3 * np.median(p[0])
    assert la.interpolate_line_noise(f, p, None) is p


def test_band_validation():
    with pytest.raises(ValueError):
        la.check_bands({"x": (10.0, 5.0)}, 1000.0)
    with pytest.raises(ValueError):
        la.check_bands({"x": (100.0, 600.0)}, 1000.0)
    assert la.check_bands({"g": (60.0, 200.0)}, 1000.0, lfp_fmax=150.0)


def test_epoch_analysis_finds_theta(mouse):
    res = la.analyze_lfp_epochs(mouse["dir"], mode="epochs", fps=synth.FPS, channel_mode="region_average", log=quiet)
    th = res.bands[res.bands["band"] == "theta"]
    assert set(th["channel"]) == {"CA1_avg", "PFC_avg"}
    assert (th["peak_hz"].between(6.5, 9.5)).all()
    assert (th["rel_power"] > 0.5).all()
    assert set(th["label"]) == {"object_A", "object_B"}

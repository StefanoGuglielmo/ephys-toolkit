import numpy as np
import pytest

from conftest import quiet
from ephys_toolkit import core
from ephys_toolkit import phase as pl
from ephys_toolkit import spikes as sa
import synth


def test_ppc_is_unbiased_for_uniform_phases():
    rng = np.random.default_rng(0)
    vals = [pl.circ_stats(np.exp(1j * rng.uniform(-np.pi, np.pi, 30)))["ppc"] for _ in range(4000)]
    assert abs(np.mean(vals)) < 0.005


def test_ppc_equals_squared_resultant_of_generating_density():
    rng = np.random.default_rng(1)
    phi = rng.vonmises(0.5, 1.0, 20000)
    st = pl.circ_stats(np.exp(1j * phi))
    from scipy.special import i0, i1
    r = i1(1.0) / i0(1.0)
    assert st["ppc"] == pytest.approx(r ** 2, abs=0.01)
    assert np.radians(st["mean_phase_deg"]) == pytest.approx(0.5, abs=0.05)
    assert st["rayleigh_p"] < 1e-10


def test_benjamini_hochberg():
    q = core.benjamini_hochberg([0.01, 0.04, np.nan, 0.03, 0.005])
    assert np.allclose(q, [0.02, 0.04, np.nan, 0.04, 0.02], equal_nan=True)
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 200) ** 3
    q = core.benjamini_hochberg(p)
    o = np.argsort(p)
    assert np.all(q >= p - 1e-15) and np.all(np.diff(q[o]) >= -1e-15) and q.max() <= 1


def test_phase_locking_recovers_ground_truth(mouse, detection):
    groups = sa.build_groups(detection.channels, detection.regions)
    groups = {k: groups[k] for k in ("CA1", "PFC")}
    res = pl.run_phase_locking(mouse["dir"], detection, groups, mode="whole", fps=synth.FPS,
                               bands={"theta": (5.0, 10.0)}, n_surrogates=50, log=quiet)
    st = res.stats.set_index(["group", "lfp_source"])
    ca1 = st.loc[("CA1", "CA1_avg")]
    assert ca1["ppc"] == pytest.approx(0.45 ** 2, abs=0.03)
    assert abs((ca1["mean_phase_deg"] - np.degrees(synth.LOCK_PHASE) + 180) % 360 - 180) < 15
    assert bool(ca1["locked"])
    assert not st.loc[("PFC", "PFC_avg")]["locked"]
    assert set(res.lfp_sources) == {"CA1_avg", "PFC_avg"}


def test_gaussian_tail_matches_exact_isotropic_case():
    rng = np.random.default_rng(3)
    z = (rng.standard_normal((200_000, 2)) * np.sqrt(0.5)) @ np.array([1, 1j])
    for a in (5.0, 20.0, 50.0):
        assert pl.gaussian_sum_tail(z, np.sqrt(a)) == pytest.approx(np.exp(-a), rel=0.1)


def test_surrogate_p_is_empirical_unless_beyond_all_surrogates():
    rng = np.random.default_rng(4)
    z = rng.standard_normal(100) + 1j * rng.standard_normal(100)
    null = np.abs(z) ** 2
    p, tail = pl._surr_p(null, np.sort(null)[-3], z, 0)
    assert p == pytest.approx(4 / 101) and not tail
    p, tail = pl._surr_p(null, 1e3, z, np.sqrt(1e3))
    assert tail and p < 1e-50


def test_tail_p_values_are_calibrated_under_the_null():
    rng = np.random.default_rng(6)
    fs, T = 1000.0, 300.0
    n = int(T * fs)
    drift = np.cumsum(rng.normal(0, 1, n)) / np.sqrt(fs)
    phi = 2 * np.pi * np.cumsum(8 + np.tanh(drift)) / fs
    phi = phi + 0.6 * np.sin(phi)
    p_new, p_old = [], []
    for _ in range(600):
        t = np.sort(rng.uniform(0, T, rng.poisson(2 * T)))

        def w_at(d):
            return np.exp(1j * phi[(((t + d) % T) * fs).astype(int)])
        w = w_at(0.0)
        ws = [w_at(d) for d in rng.uniform(10, T - 10, 100)]
        null = np.array([pl._ppc(x) for x in ws])
        zn = np.array([x.sum() / np.sqrt(len(x)) for x in ws])
        zo = w.sum() / np.sqrt(len(w))
        p_new.append(pl._surr_p(null, pl._ppc(w), zn, zo, "gaussian_sum")[0])
        p_old.append(pl._surr_p(null, pl._ppc(w), zn, zo, "normal_ppc")[0])
    assert np.mean(np.array(p_new) < 0.002) <= 0.01
    assert np.mean(np.array(p_new) < 0.002) <= np.mean(np.array(p_old) < 0.002)

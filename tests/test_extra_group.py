import numpy as np
import pytest

from conftest import quiet
from ephys_toolkit import extra as ea
from ephys_toolkit import group as grp
from ephys_toolkit import spikes as sa
import synth


def test_modulation_index_bounds():
    assert ea._mi(np.ones(18)) == pytest.approx(0.0, abs=1e-12)
    peaked = np.zeros(18)
    peaked[3] = 1.0
    assert ea._mi(peaked) == pytest.approx(1.0)


def test_cfc_detects_theta_gamma_coupling(mouse):
    res = ea.run_cfc(mouse["dir"], lfp_sources="CA1", n_surrogates=20, comodulogram=False, alternatives=False,
                     mode="whole", fps=synth.FPS, log=quiet)
    st = res.stats.set_index("amp_band")
    assert st.loc["high_gamma", "mi"] > 10 * st.loc["low_gamma", "mi"]
    assert st.loc["high_gamma", "mi_p_surr"] == pytest.approx(1 / 21)


def test_acg_theta_index_separates_locked_and_unlocked(mouse, detection):
    groups = sa.build_groups(detection.channels, detection.regions)
    res = ea.run_acg(mouse["dir"], detection, groups, mode="whole", fps=synth.FPS, log=quiet)
    st = res.stats.set_index("group")
    locked = st.loc[synth.REGIONS["CA1"], "theta_index"]
    unlocked = st.loc[synth.REGIONS["PFC"], "theta_index"]
    assert locked.min() > unlocked.max()
    assert (st.loc[synth.REGIONS["CA1"] + synth.REGIONS["PFC"], "refr_viol"] == 0).all()


def test_exact_permutation_tests():
    rng = np.random.default_rng(0)
    a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    assert grp._perm_between(a, b, rng) == pytest.approx(2 / 20)
    d = [1.0, 2.0, 3.0, 4.0]
    assert grp._perm_paired(d, rng) == pytest.approx(2 / 16)
    assert grp._perm_paired([1.0, -1.0, 1.0, -1.0], rng) == pytest.approx(1.0)

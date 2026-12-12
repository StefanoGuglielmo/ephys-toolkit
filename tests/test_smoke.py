"""End-to-end runs of the analysis, export and group steps on synthetic data: they check that nothing crashes."""
import pandas as pd

from conftest import quiet
from ephys_toolkit import export as ex
from ephys_toolkit import extra as ea
from ephys_toolkit import group as grp
from ephys_toolkit import lfp as la
from ephys_toolkit import phase as pl
from ephys_toolkit import spikes as sa
from ephys_toolkit import trajectory as tj
import synth


def test_trajectories_without_tracking(mouse, detection):
    groups = {c: g for c, g in sa.build_groups(detection.channels, detection.regions).items() if g["kind"] == "channel"}
    res = tj.run_trajectories(mouse["dir"], detection, groups, None, mode="whole", fps=synth.FPS, log=quiet)
    assert len(res.units) == len(groups)


def test_population_decoding_runs(mouse, detection):
    groups = {c: g for c, g in sa.build_groups(detection.channels, detection.regions).items() if g["kind"] == "channel"}
    res = ea.run_population(mouse["dir"], detection, groups, n_perm=5, time_resolved=False, mode="epochs",
                            fps=synth.FPS, log=quiet)
    assert 0 <= res.decoder["balanced_accuracy"] <= 1


def test_exports_and_group_analysis(tmp_path):
    for i in range(4):
        m = synth.make_mouse(tmp_path, 40.0, seed=10 + i, name=f"m{i}")
        det = sa.run_detection(m["dir"], log=quiet)
        ex.export_spikes(sa.analyze_mua(m["dir"], det, mode="epochs", fps=synth.FPS, log=quiet), m["dir"],
                         figures="summary", log=quiet)
        ex.export_lfp([la.analyze_lfp_epochs(m["dir"], mode="epochs", fps=synth.FPS, log=quiet)], m["dir"],
                      figures="summary", log=quiet)
        if i == 0:
            groups = sa.build_groups(det.channels, det.regions)
            res = pl.run_phase_locking(m["dir"], det, {k: groups[k] for k in ("CA1", "PFC")}, mode="whole",
                                       fps=synth.FPS, bands={"theta": (5.0, 10.0)}, n_surrogates=10, log=quiet)
            out = ex.export_phase_locking(res, m["dir"], figures="summary", log=quiet)
            assert any(out.rglob("*.xlsx"))
    pd.DataFrame({"mouse": [f"m{i}" for i in range(4)], "group": ["a", "a", "b", "b"]}).to_csv(tmp_path / "groups.csv",
                                                                                               index=False)
    res = grp.analyse(grp.collect(tmp_path, log=quiet), log=quiet)
    t = res.tests
    assert {"between_groups", "group_x_label"} <= set(t["test"])
    assert t["p"].between(0, 1).all()

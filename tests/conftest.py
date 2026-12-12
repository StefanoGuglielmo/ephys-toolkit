import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import synth  # noqa: E402


def quiet(*_a, **_k):
    pass


@pytest.fixture(scope="session")
def mouse(tmp_path_factory):
    return synth.make_mouse(tmp_path_factory.mktemp("data"), duration_s=90.0)


@pytest.fixture(scope="session")
def detection(mouse):
    from ephys_toolkit import spikes as sa
    return sa.run_detection(mouse["dir"], save=False, log=quiet)

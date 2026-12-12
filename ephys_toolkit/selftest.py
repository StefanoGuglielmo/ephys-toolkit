"""Checks for packaged builds.

`<app> --self-test` imports every module the applications need; `<app> --self-test full` also runs detection,
LFP analysis, an Excel export and a short MountainSort5 sorting on a small simulated recording. The result is
written to selftest.log in the current folder and the exit code is 0 on success.
"""
import importlib
import json
import sys
import tempfile
import traceback
from pathlib import Path

MODULES = [
    "ephys_toolkit.gui", "ephys_toolkit.preprocessing_gui", "ephys_toolkit.export", "ephys_toolkit.group",
    "spikeinterface.core", "spikeinterface.extractors", "spikeinterface.preprocessing", "spikeinterface.sorters",
    "spikeinterface.exporters", "spikeinterface.qualitymetrics", "spikeinterface.postprocessing",
    "probeinterface", "neo", "mountainsort5", "sklearn.decomposition", "sklearn.linear_model", "sklearn.svm",
    "scipy.signal", "scipy.ndimage", "matplotlib.backends.backend_tkagg", "PIL.ImageTk", "xlsxwriter",
]


def _imports(failed):
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            failed.append(f"import {name}\n{traceback.format_exc()}")
    import spikeinterface.sorters as ss
    if "mountainsort5" not in ss.installed_sorters():
        failed.append("mountainsort5 is not available to spikeinterface.sorters")


def _mouse(root: Path, duration_s=20.0, fs=20000.0, fs_lfp=1000.0):
    import numpy as np
    import pandas as pd
    import spikeinterface as si
    rng = np.random.default_rng(0)
    channels = ["CH1", "CH2", "CH3", "CH4"]
    mouse = root / "mouse_test"
    proc = mouse / "processed"
    n = int(duration_s * fs)
    spike = rng.normal(0, 10, (n, 4)).astype(np.float32)
    wf = -150 * np.exp(-0.5 * (np.arange(-10, 20) / 3.0) ** 2)
    for k, amp in enumerate((1.0, 0.6)):
        for t in np.sort(rng.uniform(0.01, duration_s - 0.01, int(8 * duration_s))):
            s = int(t * fs)
            spike[s - 10:s + 20] += np.outer(wf, [amp, amp * 0.7, amp * 0.4, amp * 0.2] if k == 0 else [0.2, 0.4, 0.7, 1.0])
    t_l = np.arange(int(duration_s * fs_lfp)) / fs_lfp
    lfp = np.stack([100 * np.cos(2 * np.pi * 8 * t_l) + rng.normal(0, 20, len(t_l)) for _ in channels], 1).astype(np.float32)
    for folder, data, rate in (("spike", spike, fs), ("lfp", lfp, fs_lfp)):
        si.NumpyRecording([data], sampling_frequency=rate, channel_ids=channels).save(
            folder=proc / folder, format="binary", overwrite=True)
    meta = {"synchronization": {"channel": "ADC1", "threshold": 1.0, "method": "auto", "start_sample": 0, "start_time_s": 5.0},
            "anatomical_assignment": {"regions": {"CA1": channels}}}
    (proc / "preprocessing_metadata.json").write_text(json.dumps(meta))
    pd.DataFrame({"Frame": [150]}).to_csv(mouse / "LED_info.csv", index=False)
    return mouse


def _pipeline(failed):
    from ephys_toolkit import export, lfp, sorting, spikes
    quiet = lambda *a, **k: None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            mouse = _mouse(Path(tmp))
            det = spikes.run_detection(mouse, log=quiet)
            if len(det.samples) == 0:
                failed.append("detection found no events")
            res = lfp.analyze_lfp_epochs(mouse, mode="whole", fps=30.0, log=quiet)
            out = export.export_lfp([res], mouse, figures="summary", log=quiet)
            if not any(Path(out).rglob("*.xlsx")):
                failed.append("the LFP export wrote no Excel file")
            units = sorting.run_sorting(mouse, "CA1", log=quiet)
            if not units.names:
                failed.append("MountainSort5 returned no unit")
        except Exception:
            failed.append(f"pipeline\n{traceback.format_exc()}")


def _window(app, failed):
    try:
        if app == "suite":
            from ephys_toolkit.gui import Suite as App
        else:
            from ephys_toolkit.preprocessing_gui import App
        win = App()
        win.update()
        win.destroy()
    except Exception:
        failed.append(f"{app} window\n{traceback.format_exc()}")


def run(app: str, full: bool = False) -> int:
    failed: list[str] = []
    try:
        _imports(failed)
        if not failed:
            _window(app, failed)
        if full and not failed:
            _pipeline(failed)
    except Exception:
        failed.append(traceback.format_exc())
    report = ("OK" if not failed else "FAILED\n\n" + "\n\n".join(failed)) + "\n"
    Path("selftest.log").write_text(report, encoding="utf-8")
    if sys.stdout is not None:
        print(report)
    return 1 if failed else 0

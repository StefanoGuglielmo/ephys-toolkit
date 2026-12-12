# PyInstaller spec for the two applications. Build from the repository root:
#     pyinstaller packaging/ephys_toolkit.spec
# Output: dist/ephys_toolkit/ with "ephys_toolkit Preprocessing" and "ephys_toolkit Suite".
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent

datas, binaries, hidden = [], [], ["ephys_toolkit.selftest", "ephys_toolkit.gui", "ephys_toolkit.preprocessing_gui", "PIL._tkinter_finder"]
# spikeinterface, neo and the sorters import most of their modules by name at run time
for pkg in ("spikeinterface", "probeinterface", "neo", "mountainsort5", "isosplit6", "xlsxwriter"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h

excludes = ["torch", "tensorflow", "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PyQt6", "PySide2", "PySide6"]


def analysis(script):
    return Analysis([str(ROOT / script)], pathex=[str(ROOT)], binaries=binaries, datas=datas, hiddenimports=hidden,
                    excludes=excludes, noarchive=False)


def executable(a, name):
    return EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name=name, console=False, upx=False)


a_pre = analysis("run_preprocessing.py")
a_suite = analysis("run_suite.py")
exe_pre = executable(a_pre, "ephys_toolkit Preprocessing")
exe_suite = executable(a_suite, "ephys_toolkit Suite")

coll = COLLECT(exe_pre, a_pre.binaries, a_pre.datas, exe_suite, a_suite.binaries, a_suite.datas,
               name="ephys_toolkit", upx=False)

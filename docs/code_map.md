# Code map

| File | Content |
|---|---|
| `ephys_toolkit/preprocessing.py` | raw Open Ephys or flat binary (`recording.json`) loading, LED detection, LFP and spike-band filtering, median reference (global or per region), saving |
| `ephys_toolkit/preprocessing_gui.py` | Tk interface of the preprocessing |
| `ephys_toolkit/core.py` | defaults, file discovery, video clock and synchronisation checks, analysis windows (`build_windows`), LFP loading, FDR correction, plot helpers |
| `ephys_toolkit/spikes.py` | multiunit detection, channel QC, groups, rates, PETH |
| `ephys_toolkit/sorting.py` | MountainSort5 single units, quality metrics, curation, Phy export/import |
| `ephys_toolkit/lfp.py` | LFP spectra and band power |
| `ephys_toolkit/phase.py` | spike–LFP phase locking |
| `ephys_toolkit/extra.py` | cross-frequency coupling, spectrogram, autocorrelograms and bursting, population vectors and decoding |
| `ephys_toolkit/spatial.py` | tracking import (DeepLabCut or per-coordinate CSV) and cleaning, place and head-direction tuning, position decoding |
| `ephys_toolkit/trajectory.py` | neural trajectories and theta-cycle-locked trajectories |
| `ephys_toolkit/group.py` | merging the exports of several mice, mouse-level statistics |
| `ephys_toolkit/plots_spikes.py` | figures of the spike pages |
| `ephys_toolkit/export.py` | Excel workbooks, CSV tables, figures and READ_ME files for every analysis |
| `ephys_toolkit/gui.py` | Tk interface of the analysis suite (`Suite`, 14 pages) |
| `ephys_toolkit/selftest.py` | `--self-test` check of the packaged executables |
| `ephys_toolkit/ui_theme.py` | look shared by both applications: colours, fonts, ttk styles, sidebar navigation, window layout and log panel |
| `scripts/make_synthetic_data.py` | synthetic dataset for trying the applications (raw recording, processed files, behaviour, ground truth) |
| `packaging/ephys_toolkit.spec` | PyInstaller build of both applications |
| `tests/synth.py` | small synthetic mouse folder with known ground truth, used by the tests |
| `tests/test_*.py` | pytest suite |

Every analysis follows the same rule: events are detected, sorted and filtered once on the whole recording; the windows (whole recording, time interval, behavioural epochs) only select which samples enter the analysis.

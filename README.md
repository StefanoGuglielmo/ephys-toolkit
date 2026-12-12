# ephys_toolkit

Two desktop applications (Python, Tkinter) for in-vivo extracellular recordings in freely moving mice: one preprocesses the raw recording and aligns it to the behaviour video, the other detects and sorts spikes and runs the electrophysiological, behavioural and group analyses.

Video and electrophysiology are aligned with an LED in the camera's field of view whose drive signal is also recorded on an analog input of the acquisition system. The LED onset is time zero for every analysis; with several LED events the video clock is fitted to the recording clock, which corrects camera drift.

| Application | Start with | What it does |
|---|---|---|
| Preprocessing | `python run_preprocessing.py` | LED synchronisation, bad channels and brain regions, filtering, median reference, saving |
| Analysis suite | `python run_suite.py` | Spike detection and sorting, firing rates, LFP, phase locking, cross-frequency coupling, population analyses, tracking, spatial tuning, neural trajectories, group statistics |

The suite reads only preprocessed recordings, so every mouse goes through the preprocessing first.

![The analysis suite: multiunit detection, LFP power, phase locking, tracking, place maps, neural trajectories and group analysis](docs/images/suite_tour.gif)

*The screenshots and animations in this README were made with the synthetic dataset described below.*

## Installation

### Windows: ready-to-run version

Download `ephys_toolkit-<version>-windows-x64.zip` from the [Releases](https://github.com/StefanoGuglielmo/ephys-toolkit/releases) page, extract it and start `ephys_toolkit Preprocessing.exe` or `ephys_toolkit Suite.exe`. No Python installation is needed. The executables are not signed, so Windows SmartScreen may ask for confirmation the first time (*More info* → *Run anyway*); the first start takes longer than the following ones.

### From source

Requires [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda).

```bash
git clone https://github.com/StefanoGuglielmo/ephys-toolkit.git
cd ephys-toolkit
conda env create -f environment.yml
conda activate ephys_toolkit
```

Without conda, use Python 3.10 with Tkinter and `pip install -r requirements.txt`. The pinned versions are the ones the toolkit was tested with; MountainSort5 and SpikeInterface in particular change their interfaces between releases.

[Phy](https://github.com/cortex-lab/phy), used for optional manual curation of sorted units, is not included; install it separately if needed.

The applications were developed and tested on Windows 11. They use only cross-platform libraries, but Linux and macOS have not been tested.

## Running

```bash
python run_preprocessing.py
python run_suite.py
```

or `python -m ephys_toolkit.preprocessing_gui` and `python -m ephys_toolkit`. On Windows, `run_preprocessing.bat` and `run_suite.bat` activate the `ephys_toolkit` environment and start the applications with a double click.

Both applications have a sidebar with the numbered steps (preprocessing) or pages (suite) and a log at the bottom that can be resized or hidden. In the suite, the top bar holds the mouse, the spike source (multiunit or single units) and a *Display* menu for text size, plot height and a separate plot window. `Ctrl + PgUp / PgDn` moves between pages and `Ctrl + mouse wheel` changes the text size.

### Trying it on synthetic data

`scripts/make_synthetic_data.py` (or `make_synthetic_data.bat`) writes a complete dataset with known ground truth, by default 8 mice of 5 min (about 1.7 GB) in `ephys_synthetic/` next to the repository folder:

```bash
python scripts/make_synthetic_data.py --mice 8 --minutes 5
```

Each mouse has a broadband 20 kHz recording (CA1 and PFC, 4 channels each, one noisy channel and an LED channel with two pulses) that is run through the preprocessing, object-exploration bouts, a DeepLabCut-style tracking file with tracking errors, and a camera whose clock drifts by up to ±800 ppm. The units include CA1 place cells, a theta-locked interneuron, object-responsive and head-direction PFC cells, and the LFP has theta-gamma coupling. Half of the mice ("treated") have weaker theta, weaker theta locking and wider place fields. `ground_truth.json` in each mouse folder records what was simulated and `README.txt` lists the settings to use in the suite. The raw recording is kept for the first mouse so that the preprocessing can be tried on it.

## 1. Preprocessing

### Input

One folder per mouse, containing the raw recording and the behaviour files:

```
ephys/
  mouse_01/
    Record Node 101/
    LED_info.csv
    exploration_segments.csv
  mouse_02/
  ...
```

`LED_info.csv` has a `Frame` column with the video frame at which the LED turns on (one row per LED event if there are several, in order). An optional `fps` column gives the camera frame rate for that mouse.

`exploration_segments.csv` holds the behavioural epochs (see section 2); it is not needed for the preprocessing.

#### Recordings that are not Open Ephys

Any system that writes one flat binary file of interleaved samples (Intan `amplifier.dat`, SpikeGLX `.bin`, custom acquisition) can be read by putting a `recording.json` file in the mouse folder instead of a `Record Node` folder:

```json
{
  "format": "binary",
  "file": "amplifier.dat",
  "sampling_frequency_hz": 30000,
  "n_channels": 33,
  "dtype": "int16",
  "gain_to_uV": 0.195,
  "channel_names": ["CH1", "CH2", "...", "LED"],
  "aux_channels": ["LED"]
}
```

`file` is relative to the mouse folder. `gain_to_uV` is one number or one per channel; `offset_to_uV` and `file_offset_bytes` (header size) are optional, and `channel_names` defaults to `CH1…CHn`. Channels listed in `aux_channels` (synchronisation and other non-neural inputs) are not filtered, referenced or analysed; the LED channel is chosen among them. The file size is checked against the number of channels and the data type.

In Open Ephys recordings, channels whose names start with `ADC` or `AUX` (headstage accelerometer) are auxiliary.

### Steps

![Preprocessing: LED detection, LFP and spike-band traces](docs/images/preprocessing.gif)

Choose the ephys folder (or a single mouse folder), select the mouse and load the recording. If the Open Ephys block has several segments (recording stopped and restarted), the longest is used; enter another index in *Segment* to change it. The LED must be in the chosen segment.

**1. Synchronisation.** Select the analog channel connected to the LED (default `ADC1`), set the threshold or click *Auto threshold*, then *Detect LED*. The onset is placed at the start of the rising edge (10% of the step), not at the threshold crossing. If the detection fails, type the onset time under *Manual synchronisation* (clicking on the trace fills it in) and click *Use this time*; the method used is stored in the metadata.

*Detect LED* finds every LED onset at least 1 s apart. Their times are saved with the preprocessing (`synchronization.events_s` in the metadata) and used in the suite to correct camera drift. For recordings that are already processed, *Save LED events to processed files* adds them without reprocessing.

**2. Channels and QC.** Mark bad channels and assign the others to regions. Region names are free text (e.g. `CA1, mPFC`); channels can be assigned one by one or by range (`CH1-CH4, CH13`). Channels without a region are kept and can still be analysed individually. The viewer shows raw, LFP or spike-band traces.

**3. Process and save.** *Run preprocessing & save* writes two recordings:

| Signal | Processing |
|---|---|
| LFP | 0.5-150 Hz band-pass, downsampled to about 1 kHz |
| Spike band | 600-6000 Hz band-pass, median reference |

The median reference is computed over all analysis channels. Tick *Median reference within each region* when regions are on different probes or shanks; channels without a region then form their own group. With alpha = 1 (full subtraction) the reference is applied in chunks; other values load the whole recording into memory.

The median reference assumes that a spike appears on a small share of the referenced channels. With tetrodes or few channels per group it subtracts part of each spike from itself and adds an inverted copy to the other channels, and the preprocessing warns when a median reference covers fewer than 16 channels (see [`docs/development_notes.md`](docs/development_notes.md)).

### Output

```
mouse_01/
  processed/
    lfp/                          LFP (SpikeInterface binary folder)
    spike/                        spike band
    lfp_metadata.json
    spike_metadata.json
    preprocessing_metadata.json   synchronisation, bad channels, regions, filter settings
```

Both recordings start at the LED onset (t = 0). When a mouse is loaded again, the synchronisation, bad channels, regions and reference scope are restored from the metadata; the other settings return to their defaults.

## 2. Analysis suite

### Input

```
mouse_01/
  processed/
  LED_info.csv
  exploration_segments.csv
  video_timestamps.csv            (optional)
  <video>DLC_<model>.csv          (optional tracking)
```

- `exploration_segments.csv`: behavioural epochs with columns `label`, `start_frame`, `end_frame` (video frames) or `label`, `start_time_s`, `end_time_s`.
- Tracking: DeepLabCut output (single animal), or any CSV with one column per coordinate such as SLEAP analysis exports or Bonsai logs: `<part>_x`, `<part>_y` (or `<part>.x`, `<part>.y`), optionally `<part>_likelihood` / `<part>.score` and a `frame` / `frame_idx` column.

### Video timing

Video frames are converted to recording time with

$$
t = \frac{\text{frame} - \text{LED frame}}{\text{fps}}
$$

using the frame rate typed on page 1 or the `fps` column of `LED_info.csv`. This assumes the camera runs at exactly its nominal rate: a clock 0.1% off accumulates 1.8 s of error in 30 min. Two optional inputs correct it:

- **Several LED events.** One row per event in `LED_info.csv`, and the same events detected by the preprocessing. A straight line then maps the video clock onto the recording clock. Page 1 reports the drift, the correction at the last event and, with three or more events, the largest deviation from the fit. If the number of events differs between video and recording, or the fit implies a clock more than 2% off, no correction is applied and a warning says why.
- **Frame timestamps.** `video_timestamps.csv` with `time_s` (and optionally `frame`) replaces frame / fps, which also corrects irregular intervals and dropped frames. It can be combined with several LED events.

Tracking must be processed again after LED events or timestamps are added; the spatial analysis warns if the tracking and the analysis windows use different clocks.

### Pages

| Page | Analysis | Description |
|---|---|---|
| 1 | Data & sync | Load a mouse, set the video frame rate, check the synchronisation |
| 2 | Detection & sorting | Multiunit detection, or MountainSort5 single units with quality metrics, curation and Phy export/import |
| 3 | Analysis windows | Whole recording, a time interval or behavioural epochs; channel and unit groups |
| 4 | Firing rates | Rates by channel, unit, region, cell type and label; PETHs and rasters |
| 5 | LFP power | Welch spectra, absolute and relative band power |
| 6 | Phase locking | Spike-LFP phase locking (PPC, MVL) with time-shift surrogates, epoch bootstrap and FDR correction |
| 7 | Cross-frequency | Phase-amplitude coupling: modulation index, comodulograms, amplitude profiles |
| 8 | Spectrogram | Time-resolved power around behavioural epochs, normalised to a baseline |
| 9 | Autocorrelograms | Autocorrelograms, bursting and theta rhythmicity |
| 10 | Population & decoding | Population vectors, PCA and cross-validated decoding of behavioural labels |
| 11 | Tracking | Tracking import and cleaning, arena calibration, speed and head direction |
| 12 | Spatial firing | Place maps, spatial information, place fields, stability, head-direction tuning, remapping, Bayesian position decoding |
| 13 | Neural trajectories | Population trajectories in PCA space, their geometry, label separation, behavioural decoding, theta-cycle-locked trajectories |
| 14 | Group analysis | Merge exports across mice; compare groups and labels at the mouse level |

### Screenshots

| | |
|---|---|
| ![LED synchronisation](docs/images/preprocessing_sync.png) | ![Channels and regions](docs/images/preprocessing_channels_lfp.png) |
| Preprocessing: LED onset detection | Preprocessing: bad channels, regions and LFP traces |
| ![Multiunit detection](docs/images/suite_detection.png) | ![Single-unit quality metrics](docs/images/suite_sorting.png) |
| Page 2: multiunit detection, noise and event rate over time | Page 2: quality metrics of sorted units |
| ![LFP power](docs/images/suite_lfp.png) | ![Phase locking](docs/images/suite_phase_locking.png) |
| Page 5: Welch spectra and relative band power | Page 6: spikes over the theta cycle |
| ![Tracking](docs/images/suite_tracking.png) | ![Place maps](docs/images/suite_spatial.png) |
| Page 11: cleaned trajectory, speed and tracking quality | Page 12: place maps of sorted units |
| ![Neural trajectories](docs/images/suite_trajectories.png) | ![Group analysis](docs/images/suite_group.png) |
| Page 13: theta-cycle-locked population trajectories | Page 14: effect sizes across mice |

### Workflow

1. Load the mouse on page 1 and check the frame rate and synchronisation.
2. On page 2, detect multiunit activity or sort single units and curate them.
3. On page 3, choose the windows to analyse and the channel or unit groups.
4. Run the analyses on pages 4-10; with tracking, process it on page 11 and run the spatial analyses on page 12.
5. Export each analysis, repeat for every mouse, then compare mice on page 14.

Spike detection, sorting and filtering are done once on the whole recording. The windows chosen on page 3 only select which samples enter an analysis, so the choice of epochs cannot change which spikes exist.

### Exports

Every page has its own export, which creates a time-stamped folder:

```
<recording>_<analysis>_<YYYYMMDD-HHMM>/
  READ_ME.txt                     what each table and figure contains
  <recording>_<analysis>_results.xlsx
  figures/                        PNG (and optionally PDF)
  for_coding/                     CSV and JSON for further analysis, incl. settings.json
  large_tables/                   spike-level tables, per-window spectra, projections
```

## 3. Group analysis

Page 14 combines the exports of several mice. Put the mouse folders under one directory; the exports can be anywhere inside each mouse folder. An optional `groups.csv` assigns mice to experimental groups:

```
master/
  groups.csv
  mouse_a/
  mouse_b/
  mouse_c/
```

```
mouse,group
mouse_a,control
mouse_b,control
mouse_c,treated
```

The newest export of each analysis is used by default (or all of them, if selected) and the results are merged into tables with `mouse`, `mouse_group` and `label` columns.

Statistics are done at the mouse level: channels, units and windows are averaged within each animal first, which avoids pseudoreplication. Groups and paired labels are compared with permutation tests on the mouse means, with Benjamini-Hochberg correction; the smallest attainable p-value is reported when the number of mice limits it. Behavioural measures from the tracking are correlated with the electrophysiological ones when at least five mice are available.

## 4. Regions and channel groups

Regions are defined in the preprocessing and are not restricted to a fixed list. Each region gives a spike group with all its channels or units, an LFP source (`<region>_avg`, the mean of its channels) and a colour in the figures. Analyses that compare regions are skipped when only one is available.

## 5. Notes and limitations

- The toolkit has been developed and checked on simulated recordings (`tests/`, `scripts/make_synthetic_data.py`). Check parameters and results on your own data before drawing biological conclusions.
- Multiunit groups mix several neurons; cell-level conclusions (place cells, trajectories of single neurons) need sorted units.
- Single-unit sorting assumes small channel groups such as tetrodes; linear or high-density probes would need their geometry and sorting per shank.
- Place-cell and head-direction significance use time-shift shuffles of the spike train. Phase-locking p-values are FDR-corrected; when the observed PPC exceeds every surrogate, the p-value is extrapolated from a Gaussian fitted to the surrogate phase sums (details and simulations in [`docs/development_notes.md`](docs/development_notes.md)).
- Neural trajectory metrics depend on bin size, smoothing and the number of units, so compare them only between analyses with the same settings.
- The mains frequency (default 50 Hz) is set separately on the LFP power, phase-locking, cross-frequency and spectrogram pages.
- With a single LED event and no frame timestamps, the video is aligned with a constant frame rate and camera drift is not corrected.

## Tests

The tests build synthetic recordings with known spike times, phase locking, theta-gamma coupling and place fields, and check that the analyses recover them; they also run every export and the group analysis end to end.

```bash
python -m pytest tests
```

## Building the Windows release

`packaging/ephys_toolkit.spec` builds both applications with PyInstaller into one folder, `dist/ephys_toolkit/`:

```bash
pip install pyinstaller==6.22.3 pyinstaller-hooks-contrib==2026.11
pyinstaller --noconfirm packaging/ephys_toolkit.spec
```

The workflow in `.github/workflows/release.yml` does this on GitHub. Pushing a version tag that matches `ephys_toolkit.__version__` builds the applications on Windows, runs the tests, checks the executables and attaches the zip to a new release:

```bash
git tag v1.0.0
git push origin v1.0.0
```

*Run workflow* on the Actions page builds the same zip as a downloadable artifact without making a release. Either executable started with `--self-test` checks that every module loads and the window opens; `--self-test full` also runs detection, an LFP analysis with Excel export and a short sorting on simulated data. Both write `selftest.log` in the current folder.

## Repository layout

```
ephys_toolkit/        the package (see docs/code_map.md)
scripts/              synthetic dataset generator
tests/                pytest suite
docs/                 code map, validation notes, open issues and README images
packaging/            PyInstaller spec for the Windows release
.github/workflows/    tests on every push, Windows build on version tags
CITATION.cff          citation metadata
run_preprocessing.py, run_suite.py, *.bat   launchers
```

## Citation

If you use ephys_toolkit in your research, please cite it. GitHub's *Cite this repository* button, in the sidebar of the repository page, gives the reference in APA and BibTeX from [`CITATION.cff`](CITATION.cff):

```bibtex
@software{guglielmo_ephys_toolkit,
  author  = {Guglielmo, Stefano},
  title   = {ephys_toolkit},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/StefanoGuglielmo/ephys-toolkit}
}
```

The toolkit relies on [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) and [MountainSort5](https://github.com/flatironinstitute/mountainsort5); please also cite them when you use the spike sorting.

## Licence

MIT. See [`LICENSE`](LICENSE).

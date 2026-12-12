# Development notes

Checks of the methods, known limitations and planned work. All checks below were made on simulated recordings (`tests/synth.py`, `scripts/make_synthetic_data.py`); none of them is a validation on real data.

## Checks on simulated data

### Phase-locking p-values beyond the surrogate range

`phase._surr_p`, `phase.gaussian_sum_tail`

When the observed PPC exceeds every time-shift surrogate, the empirical p-value cannot go below 1/(N+1) and has to be extrapolated. A normal fit to the surrogate PPC values gives a tail that is far too light, because under the null the PPC is a shifted, scaled, exponential-like variable. The toolkit instead fits a bivariate Gaussian to the surrogate sums of spike phasors (each divided by √n), which is what the central limit theorem predicts for the sum, also with bursts and non-uniform phase occupancy, and computes P(|Z|² ≥ observed) under that fit by numerical integration (checked against Monte Carlo and against the exact isotropic formula down to 1e-27).

False-positive rates on 3,000 null datasets per scenario (Poisson and bursty spike trains; uniform, skewed and bimodal LFP phase occupancy; 1st and 2nd harmonic; 100 time-shift surrogates):

| Nominal level | Normal fit to the PPC | Gaussian fit to the phase sums (used) |
|---|---|---|
| p < 0.002 | 0.0020-0.0153 | 0.0000-0.0023 |
| p < 0.0005 | 0.0000-0.0123 | 0.0000-0.0010 |

A gamma fit to the PPC values was also tested and rejected (up to 50× too liberal). `surrogate_tail="normal_ppc"` in `phase.run_phase_locking` gives the normal fit, for comparison.

With time-shift surrogates, P(observed > all 100 surrogates) under the null was 0.011-0.018 instead of 1/101 = 0.0099, because surrogates from nearby shifts are correlated; evenly spaced shifts did not help. The effect is at most 2× at the 1/(N+1) level and applies to every shift-based test in the toolkit (phase locking, cross-frequency coupling, spatial shuffles).

### Video clock

`core.VideoClock`, `core.fit_video_clock`, `core.load_video_clock`

With several LED events, a straight-line fit maps the video clock onto the recording clock; drift, the correction at the last event and the residuals are reported on page 1 and in `sync_qc.csv`. Epoch windows, video-time intervals, PETH and segment plots, tracking times and speed, the assignment of spikes to frames and window membership in the spatial analysis all use this clock. With one LED event and no frame timestamps the conversion is frame / fps.

On a simulated place cell recorded with a camera 0.5% fast over 400 s, the uncorrected map put the field 15 cm from its true position (spatial information 0.81 vs 1.63 bits/spike, split-half stability 0.74 vs 0.97).

### Synthetic dataset

On the dataset from `scripts/make_synthetic_data.py`: sorted CA1 units are ≥ 90% pure (true units are often split into 2-3 clusters, to be merged during curation), place-field centres are within ~3 cm, theta phases are recovered for pyramidal cells (~0°) and the interneuron (91°, truth 90°), as is the head-direction preference (212°, truth 212°); position decoding reaches 11 cm median error (24 cm shuffled), the video clock drift is corrected, and the group differences between control and treated mice are detected.

### Median reference with tetrode-like channel groups

With two 4-channel groups and units visible on all 4 channels of their group, the global median reference kept 22% of the true CA1 spikes and flagged 28,534 events as artifacts; without reference, 91% of the spikes were kept and ~2,000 events flagged, mostly ringing around the 56 simulated artifacts. The median of 8 channels includes the spike when it is on 4 of them, and the inverted copy on the other 4 channels makes real spikes look like 8-channel artifacts and creates spurious low-SNR units in the other region. A per-region median is worse for tetrodes (40%). The preprocessing warns when a median reference covers fewer than 16 channels. On real tetrode recordings, compare multiunit counts and the artifact fraction with median-reference alpha 1 and 0.

### Spike sorting reproducibility

MountainSort5 is not deterministic: on the same synthetic recording, repeated sortings returned 6-8 CA1 units. Curate and save a sorting once, and reload it, rather than re-sorting before each analysis.

## Open issues

### Scientific

1. Synchronisation from TTL or digital pulses recorded as events (instead of an analog LED trace), and a plot of the LED-event residuals on page 1.

### Generalisation

2. **Native file formats** (SpikeGLX `.meta`, Intan `.rhd/.rhs`, Neuralynx). SpikeInterface reads them; the work is mapping their sync and auxiliary channels. Each should be added with a short real recording to test against.
3. **Mains frequency** is set separately on four pages (LFP power, phase locking, cross-frequency coupling, spectrogram), default 50 Hz. It should be stored once (preprocessing metadata or a settings file).
4. **Single-unit sorting** assumes small channel groups (four channels, 20 µm square geometry). Linear and high-density probes need the probe geometry (probeinterface) and sorting per shank.
5. **Behavioural events** come only from `exploration_segments.csv` in video frames. Events recorded on the acquisition system (reward, stimulus, laser) would remove the video dependency for event-locked analyses.
6. **Region colours** are hashed into a 7-colour palette, so two regions can share a colour, and `PFC` and `RSC` have fixed colours. Colours should be assigned once, in the order of the regions in the metadata, and shared by every figure.
7. **Default video frame rate** is 30.02 fps (the camera of the original setup). It is overridden by the `fps` column of `LED_info.csv` or the value on page 1.

### Analyses worth adding

8. Sharp-wave ripple detection (150-250 Hz envelope, threshold and duration criteria, immobility gating) and ripple-triggered firing. Needs a higher LFP cut-off than the current 150 Hz.
9. Theta phase precession of place cells (circular-linear regression, Kempter et al. 2012).
10. Cell assemblies (PCA + ICA, Lopes-dos-Santos et al. 2013) and their reactivation during ripples or rest.
11. Replay: Bayesian decoding of ripple events with shuffle-based scoring.
12. Behavioural and sleep state: running vs immobility from speed, theta/delta ratio for REM and NREM in rest sessions, so that every analysis can be split by state.
13. Pairwise synchrony: cross-correlograms with jitter-corrected significance, for synchrony and putative monosynaptic connections.

### Code

14. `gui.py` (about 3,000 lines) and `export.py` mix layout, callbacks and analysis calls, and `phase.run_phase_locking` is a 230-line function with nested closures. They should be split when they are next changed rather than in a separate rewrite.
15. The LFP is decimated by slicing after the 150 Hz low-pass. This is safe with the defaults (1 kHz output rate), but `check_params` only requires the cut-off to be below Nyquist; it should require a margin (e.g. cut-off ≤ 0.4 × new rate).
16. Only the synchronisation, bad channels, regions and reference scope are restored when a mouse is reloaded in the preprocessing; the other settings return to their defaults.

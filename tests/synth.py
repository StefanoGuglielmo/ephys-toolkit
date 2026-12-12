"""Synthetic mouse folder with known ground truth, in the layout produced by the preprocessing app."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FS_SPIKE = 20000.0
FS_LFP = 1000.0
THETA_HZ = 8.0
LED_FRAME = 90
FPS = 30.0
REGIONS = {"CA1": ["CH1", "CH2", "CH3", "CH4"], "PFC": ["CH5", "CH6", "CH7", "CH8"]}
LOCK_PHASE = 0.0


def theta_phase_series(n: int, fs: float, rng) -> np.ndarray:
    drift = np.cumsum(rng.normal(0, 1, n)) / np.sqrt(fs)
    freq = THETA_HZ + 1.0 * np.tanh(drift)
    return 2 * np.pi * np.cumsum(freq) / fs


def make_mouse(root: Path, duration_s: float = 120.0, seed: int = 0, name: str = "mouse_01") -> dict:
    import spikeinterface as si

    rng = np.random.default_rng(seed)
    mouse = Path(root) / name
    proc = mouse / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    channels = [c for chs in REGIONS.values() for c in chs]

    n_l = int(duration_s * FS_LFP)
    t_l = np.arange(n_l) / FS_LFP
    phi = theta_phase_series(n_l, FS_LFP, rng)
    theta = 100.0 * np.cos(phi)
    gamma_amp = 1 + 0.8 * np.cos(phi)
    gamma = 15.0 * gamma_amp * np.cos(2 * np.pi * 70.0 * t_l)
    lfp = np.stack([theta + gamma + rng.normal(0, 20, n_l) for _ in channels], axis=1).astype(np.float32)

    n_s = int(duration_s * FS_SPIKE)
    spike = rng.normal(0, 10, (n_s, len(channels))).astype(np.float32)
    wf = -120.0 * np.exp(-0.5 * ((np.arange(-10, 20) - 0) / 3.0) ** 2)

    truth = {}
    for ci, ch in enumerate(channels):
        locked = ch in REGIONS["CA1"]
        rate = 6.0
        lam_max = rate * (1 + 0.9) if locked else rate
        n_cand = rng.poisson(lam_max * duration_s)
        cand = np.sort(rng.uniform(0.01, duration_s - 0.01, n_cand))
        if locked:
            ph = phi[np.minimum((cand * FS_LFP).astype(int), n_l - 1)]
            keep = rng.uniform(0, 1, n_cand) < (1 + 0.9 * np.cos(ph - LOCK_PHASE)) / 1.9
            cand = cand[keep]
        isi_ok = np.concatenate([[True], np.diff(cand) > 0.003])
        cand = cand[isi_ok]
        truth[ch] = cand
        for t in cand:
            s = int(round(t * FS_SPIKE))
            spike[s - 10:s + 20, ci] += wf

    art = np.arange(5.0, duration_s, 20.0)
    for t in art:
        s = int(t * FS_SPIKE)
        spike[s:s + 10, :] -= 400.0

    meta = {
        "synchronization": {"channel": "ADC1", "threshold": 1.0, "method": "auto",
                            "start_sample": int(12.0 * 30000), "start_time_s": 12.0},
        "anatomical_assignment": {"regions": REGIONS},
        "lfp_processing": {"fmin_hz": 0.5, "fmax_hz": 150.0},
        "spike_processing": {"fmin_hz": 600.0, "fmax_hz": 6000.0},
    }
    for folder, data, fs in (("lfp", lfp, FS_LFP), ("spike", spike, FS_SPIKE)):
        rec = si.NumpyRecording([data], sampling_frequency=fs, channel_ids=channels)
        rec.save(folder=proc / folder, format="binary", overwrite=True)
    (proc / "preprocessing_metadata.json").write_text(json.dumps(meta))

    pd.DataFrame({"Frame": [LED_FRAME]}).to_csv(mouse / "LED_info.csv", index=False)
    starts = np.arange(5.0, duration_s - 10, 10.0)
    labels = np.where(np.arange(len(starts)) % 2 == 0, "object_A", "object_B")
    pd.DataFrame({"label": labels,
                  "start_frame": np.round(starts * FPS).astype(int) + LED_FRAME,
                  "end_frame": np.round((starts + 4.0) * FPS).astype(int) + LED_FRAME}
                 ).to_csv(mouse / "exploration_segments.csv", index=False)
    return {"dir": mouse, "theta_phase": phi, "truth": truth, "artifacts_s": art, "channels": channels, "duration_s": duration_s}

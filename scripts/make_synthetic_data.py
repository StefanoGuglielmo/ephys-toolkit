"""Synthetic dataset with known ground truth, for trying ephys_toolkit end to end.

For each mouse it writes a broadband raw recording (flat binary + recording.json, 20 kHz, 9 neural channels and an
LED channel), runs it through the preprocessing pipeline, and writes the behaviour files (LED_info.csv,
exploration_segments.csv, a DeepLabCut csv). ground_truth.json lists what each unit and the LFP were made to do.

    python scripts/make_synthetic_data.py --out ../ephys_synthetic --mice 8 --minutes 5
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ephys_toolkit import preprocessing as pp  # noqa: E402

FS = 20000.0
FS_LFP = 1000.0
FPS_NOMINAL = 30.0
ARENA_CM = 50.0
PX_PER_CM = 10.0
WALLS_PX = (40.0, 40.0 + ARENA_CM * PX_PER_CM, 30.0, 30.0 + ARENA_CM * PX_PER_CM)
OBJECTS = {"object_A": (14.0, 14.0), "object_B": (36.0, 36.0)}
REGIONS = {"CA1": ["CH1", "CH2", "CH3", "CH4"], "PFC": ["CH5", "CH6", "CH7", "CH8"]}
NOISY_CHANNEL = "CH9"
LED_CHANNEL = "ADC1"
CONTACTS_UM = np.array([(0, 0), (20, 0), (0, 20), (20, 20)], float)
GAIN_UV = 0.195
LED_GAIN_UV = 200.0
LED_LEVEL_UV = 5e6
LED_PULSE_S = 3.0
GROUPS = {"control": dict(theta_amp=1.0, lock_depth=0.6, field_sigma=(5.0, 7.0)),
          "treated": dict(theta_amp=0.7, lock_depth=0.25, field_sigma=(8.0, 11.0))}


def walk(n, fps, rng):
    """Position (cm, image axes: y down), heading (deg, 0 = right, 90 = up) and object-exploration bouts."""
    dt = 1.0 / fps
    pos = np.array([25.0, 25.0])
    vel = np.zeros(2)
    xy, head, mode_log = np.zeros((n, 2)), np.zeros(n), []
    heading, scan = 0.0, 0.0
    mode, left, target = "wander", rng.exponential(5.0), None
    for i in range(n):
        left -= dt
        if mode == "wander":
            vel += -vel * dt / 1.5 + 22.0 * np.sqrt(dt) * rng.normal(size=2)
            wall = np.clip(6.0 - pos, 0, None) - np.clip(pos - (ARENA_CM - 6.0), 0, None)
            vel += 30.0 * wall * dt
            if left <= 0:
                if rng.uniform() < 0.8:
                    mode, target = "approach", list(OBJECTS)[rng.integers(2)]
                else:
                    mode, left = "rest", rng.uniform(2.0, 6.0)
        elif mode == "approach":
            d = np.asarray(OBJECTS[target]) - pos
            dist = np.hypot(*d)
            vel += (20.0 * d / max(dist, 1e-6) - vel) * dt / 0.4
            if dist < 5.0:
                mode, left = "explore", rng.uniform(3.0, 7.0)
                mode_log.append([target, i, None])
        elif mode == "explore":
            vel *= np.exp(-dt / 0.15)
            vel += 3.0 * np.sqrt(dt) * rng.normal(size=2)
            if left <= 0:
                mode_log[-1][2] = i
                mode, left = "wander", rng.exponential(5.0)
        else:
            vel *= np.exp(-dt / 0.2)
            if left <= 0:
                mode, left = "wander", rng.exponential(5.0)
        speed = np.hypot(*vel)
        if speed > 35.0:
            vel *= 35.0 / speed
        pos = np.clip(pos + vel * dt, 1.0, ARENA_CM - 1.0)
        if np.hypot(*vel) > 3.0:
            heading = np.degrees(np.arctan2(-vel[1], vel[0]))
        if mode == "explore":
            d = np.asarray(OBJECTS[target]) - pos
            heading = np.degrees(np.arctan2(-d[1], d[0]))
        scan += -scan * dt / 0.8 + 40.0 * np.sqrt(dt) * rng.normal()
        xy[i], head[i] = pos, (heading + scan) % 360
    bouts = [(lab, a, b) for lab, a, b in mode_log if b is not None and b - a >= int(0.5 * fps)]
    return xy, head, bouts


def dlc_table(xy, head, rng):
    h = np.radians(head)
    u = np.c_[np.cos(h), -np.sin(h)]
    perp = np.c_[-u[:, 1], u[:, 0]]
    parts = {"nose": xy + 3.5 * u, "left_ear": xy + 1.0 * u + 1.2 * perp, "right_ear": xy + 1.0 * u - 1.2 * perp,
             "body": xy - 1.5 * u, "tail_base": xy - 5.0 * u}
    cols, data = [], []
    for name, p in parts.items():
        px = WALLS_PX[0] + p[:, 0] * PX_PER_CM + rng.normal(0, 1.5, len(p))
        py = WALLS_PX[2] + p[:, 1] * PX_PER_CM + rng.normal(0, 1.5, len(p))
        lik = rng.uniform(0.9, 1.0, len(p))
        bad = rng.uniform(size=len(p)) < 0.02
        lik[bad] = rng.uniform(0.0, 0.5, bad.sum())
        px[bad] += rng.normal(0, 80, bad.sum())
        py[bad] += rng.normal(0, 80, bad.sum())
        cols += [("DLC_resnet50_synthetic", name, c) for c in ("x", "y", "likelihood")]
        data += [px, py, lik]
    df = pd.DataFrame(np.column_stack(data), columns=pd.MultiIndex.from_tuples(cols, names=["scorer", "bodyparts", "coords"]))
    df.index.name = None
    return df


def pink_noise(n, rng):
    f = np.fft.rfftfreq(n, 1 / FS_LFP)
    spec = rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def band_noise(n, lo, hi, rng):
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=FS_LFP, output="sos")
    x = signal.sosfiltfilt(sos, rng.normal(size=n))
    return x / x.std()


def template(kind):
    t = (np.arange(40) - 10) / FS * 1e3
    if kind == "FS":
        return -np.exp(-0.5 * (t / 0.08) ** 2) + 0.45 * np.exp(-0.5 * ((t - 0.25) / 0.12) ** 2)
    return -np.exp(-0.5 * (t / 0.13) ** 2) + 0.3 * np.exp(-0.5 * ((t - 0.55) / 0.25) ** 2)


def channel_profile(rng):
    p = np.r_[rng.uniform(-5, 25, 2), rng.uniform(5, 25)]
    d = np.hypot(np.hypot(CONTACTS_UM[:, 0] - p[0], CONTACTS_UM[:, 1] - p[1]), p[2])
    return (1 / (1 + (d / 15.0) ** 2)) / (1 / (1 + (d.min() / 15.0) ** 2)), p.tolist()


def poisson_times(lam, rng, refractory_s=0.002):
    counts = rng.poisson(np.clip(lam, 0, None) / FS_LFP)
    t = np.repeat(np.arange(len(lam)) / FS_LFP, counts) + rng.uniform(0, 1 / FS_LFP, counts.sum())
    t = np.sort(t)
    keep = np.r_[True, np.diff(t) > refractory_s]
    return t[keep]


def add_bursts(t, rng, p=0.15):
    starts = t[rng.uniform(size=len(t)) < p]
    extra = [s + 0.005 * np.arange(1, rng.integers(2, 4)) for s in starts]
    amps = [0.85 ** np.arange(1, len(e) + 1) for e in extra]
    if not extra:
        return t, np.ones(len(t))
    tt = np.r_[t, np.concatenate(extra)]
    aa = np.r_[np.ones(len(t)), np.concatenate(amps)]
    o = np.argsort(tt)
    return tt[o], aa[o]


def make_mouse(out: Path, name: str, group: str, minutes: float, seed: int, raw_keep: bool, log=print):
    rng = np.random.default_rng(seed)
    g = GROUPS[group]
    dur = 60.0 * minutes
    pre = rng.uniform(5.0, 8.0)
    total = pre + dur + 4.0
    n_raw, n_l = int(total * FS), int(total * FS_LFP)
    t_l = np.arange(n_l) / FS_LFP
    mouse = out / name
    mouse.mkdir(parents=True, exist_ok=True)

    drift_ppm = rng.uniform(-800, 800)
    fps_true = FPS_NOMINAL * (1 + drift_ppm * 1e-6)
    t_v0 = rng.uniform(1.0, 3.0)
    n_frames = int((total - t_v0) * fps_true)
    xy, head, bouts = walk(n_frames, fps_true, rng)
    t_frames = t_v0 + np.arange(n_frames) / fps_true
    speed = np.hypot(*np.gradient(xy, 1 / fps_true, axis=0).T)
    x_l, y_l = np.interp(t_l, t_frames, xy[:, 0]), np.interp(t_l, t_frames, xy[:, 1])
    hd_l = np.degrees(np.interp(t_l, t_frames, np.unwrap(np.radians(head)))) % 360
    sp_l = np.interp(t_l, t_frames, speed)

    led_on = np.array([pre, pre + dur - 3.0])
    led_frames = np.ceil((led_on - t_v0) * fps_true).astype(int)
    pd.DataFrame({"Frame": led_frames, "fps": FPS_NOMINAL}).to_csv(mouse / "LED_info.csv", index=False)
    dlc_table(xy, head, rng).to_csv(mouse / f"{name}_videoDLC_resnet50_syntheticDec11shuffle1_100000.csv")
    seg = pd.DataFrame([{"label": lab, "start_frame": a, "end_frame": b} for lab, a, b in bouts])
    seg.to_csv(mouse / "exploration_segments.csv", index=False)

    freq = np.clip(7.0 + 0.06 * sp_l + 0.4 * np.tanh(np.cumsum(rng.normal(0, 1, n_l)) / np.sqrt(FS_LFP)), 5.5, 10.5)
    phi = 2 * np.pi * np.cumsum(freq) / FS_LFP
    theta_amp = g["theta_amp"] * np.clip(50.0 + 5.0 * sp_l, 50.0, 160.0)
    gamma = band_noise(n_l, 60.0, 90.0, rng) * 12.0 * (1 + 0.8 * np.cos(phi - np.pi))
    lfp = {"CA1": theta_amp * np.cos(phi) + gamma + 30.0 * pink_noise(n_l, rng),
           "PFC": 0.35 * theta_amp * np.cos(phi - np.radians(40)) + 45.0 * pink_noise(n_l, rng)}

    in_bout = {lab: np.zeros(n_l, bool) for lab in OBJECTS}
    for lab, a, b in bouts:
        in_bout[lab][(t_l >= t_frames[a]) & (t_l < t_frames[b])] = True
    moving = 1.0 / (1.0 + np.exp(-(sp_l - 4.0)))

    units = []
    for i in range(5):
        cx, cy = rng.uniform(8, ARENA_CM - 8, 2)
        sig, peak = rng.uniform(*g["field_sigma"]), rng.uniform(10, 20)
        pref = rng.normal(0, 0.35)
        lam = (peak * np.exp(-((x_l - cx) ** 2 + (y_l - cy) ** 2) / (2 * sig ** 2)) * (0.15 + 0.85 * moving) + 0.2) \
            * (1 + g["lock_depth"] * np.cos(phi - pref))
        units.append(dict(name=f"CA1_pyr{i + 1}", region="CA1", kind="RS", type="place cell", lam=lam, bursts=True,
                          field_center_cm=[cx, cy], field_sigma_cm=sig, peak_rate_hz=peak,
                          theta_pref_deg=float(np.degrees(pref)), theta_depth=g["lock_depth"]))
    lam = 18.0 * (0.5 + 0.5 * moving) * (1 + 0.7 * np.cos(phi - np.pi / 2))
    units.append(dict(name="CA1_int1", region="CA1", kind="FS", type="theta-locked interneuron", lam=lam, bursts=False,
                      rate_hz=18.0, theta_pref_deg=90.0, theta_depth=0.7))
    for i, lab in enumerate(OBJECTS):
        lam = 3.0 * (1 + 2.0 * in_bout[lab])
        units.append(dict(name=f"PFC_obj{i + 1}", region="PFC", kind="RS", type=f"responds to {lab}", lam=lam,
                          bursts=False, rate_hz=3.0, gain_in_bout=3.0))
    hd_pref = rng.uniform(0, 360)
    lam = 0.5 + 12.0 * np.exp(2.0 * (np.cos(np.radians(hd_l - hd_pref)) - 1))
    units.append(dict(name="PFC_hd1", region="PFC", kind="RS", type="head direction", lam=lam, bursts=False,
                      hd_pref_deg=hd_pref, kappa=2.0))
    for i in range(2):
        lam = rng.uniform(2, 5) * (1 + 0.15 * np.cos(phi - np.pi))
        units.append(dict(name=f"PFC_rs{i + 2}", region="PFC", kind="RS", type="weakly theta-modulated", lam=lam,
                          bursts=False, theta_depth=0.15, theta_pref_deg=180.0))

    names = [c for chs in REGIONS.values() for c in chs] + [NOISY_CHANNEL]
    data = np.empty((n_raw, len(names) + 1), np.float32)
    t_raw_l = np.arange(n_raw) / FS
    line = 6.0 * np.sin(2 * np.pi * 50.0 * t_raw_l)
    for j, ch in enumerate(names):
        region = next((r for r, chs in REGIONS.items() if ch in chs), "CA1")
        x = np.interp(t_raw_l, t_l, lfp[region] * rng.uniform(0.9, 1.1))
        x += rng.normal(0, 40.0 if ch == NOISY_CHANNEL else 8.0, n_raw) + line
        data[:, j] = x
    del t_raw_l, line

    truth_units = []
    for u in units:
        t = poisson_times(u.pop("lam"), rng)
        t, amp = add_bursts(t, rng) if u.pop("bursts") else (t, np.ones(len(t)))
        prof, pos = channel_profile(rng)
        peak_uv = rng.uniform(110, 220)
        chans = [names.index(c) for c in REGIONS[u["region"]]]
        tpl = template(u["kind"])
        s = np.round(t * FS).astype(np.int64)
        ok = (s > 20) & (s < n_raw - 40)
        s, amp = s[ok], amp[ok]
        for k, c in enumerate(chans):
            for off, v in enumerate(tpl):
                np.add.at(data[:, c], s - 10 + off, (peak_uv * prof[k] * v * amp).astype(np.float32))
        truth_units.append(
            {
                **u,
                "n_spikes": int(len(s)),
                "rate_hz_overall": float(len(s) / total),
                "peak_amplitude_uV": float(peak_uv),
                "channel_amplitudes": dict(zip(REGIONS[u["region"]], (peak_uv * prof).round(1).tolist())),
                "position_um": pos,
                "spike_times_s_since_led": (s / FS - pre).round(5).tolist(),
            }
        )

    art = np.arange(pre + 20.0, total - 5, 45.0) + rng.uniform(-5, 5, len(np.arange(pre + 20.0, total - 5, 45.0)))
    for a in art:
        s0 = int(a * FS)
        data[s0:s0 + 15, :len(names) - 1] += -700.0 * np.hanning(15)[:, None]
    led = np.zeros(n_raw, np.float32)
    for on in led_on:
        led[int(on * FS):int((on + LED_PULSE_S) * FS)] = LED_LEVEL_UV
    data[:, -1] = led + rng.normal(0, 2000.0, n_raw)

    gains = np.r_[np.full(len(names), GAIN_UV), LED_GAIN_UV]
    raw = np.clip(np.round(data / gains), -32768, 32767).astype(np.int16)
    del data
    raw.tofile(mouse / "amplifier.dat")
    del raw
    (mouse / pp.RECORDING_FILE).write_text(json.dumps({
        "format": "binary", "file": "amplifier.dat", "sampling_frequency_hz": FS, "n_channels": len(names) + 1,
        "dtype": "int16", "gain_to_uV": gains.tolist(), "channel_names": names + [LED_CHANNEL],
        "aux_channels": [LED_CHANNEL]}, indent=2))

    rec = pp.load_recording(mouse, log=log)
    trace = pp.read_led_trace(rec, LED_CHANNEL, log=log)
    thr = 0.5 * LED_LEVEL_UV
    onset, _ = pp.find_led_onset(trace, thr, FS)
    events = pp.find_led_onsets(trace, thr, FS)
    pp.run_pipeline(rec, onset, mouse / "processed", bad_channels=[NOISY_CHANNEL], regions=REGIONS,
                    led_channel=LED_CHANNEL, led_threshold_uv=thr, led_events=events, car_alpha=0.0,
                    raw_dir=mouse, log=log)
    del rec
    if not raw_keep:
        (mouse / "amplifier.dat").unlink()
        (mouse / pp.RECORDING_FILE).unlink()

    truth = {
        "mouse": name, "group": group, "seed": seed, "duration_after_led_s": dur,
        "recording": {"fs_hz": FS, "regions": REGIONS, "bad_channel": NOISY_CHANNEL, "led_channel": LED_CHANNEL,
                      "led_onsets_raw_s": led_on.tolist(), "led_onsets_detected_s": (events / FS).tolist(),
                      "artifact_times_s_since_led": (art - pre).round(4).tolist(), "line_noise_hz": 50.0},
        "video": {"fps_nominal": FPS_NOMINAL, "fps_true": fps_true,
                  "camera_drift_ppm": drift_ppm, "camera_drift_note": "positive = camera faster than nominal",
                  "video_start_raw_s": t_v0, "led_frames": led_frames.tolist(), "n_frames": n_frames,
                  "drift_at_last_led_ms": float(1e3 * ((led_frames[1] - led_frames[0]) / FPS_NOMINAL - (led_on[1] - led_on[0]))),
                  "arena_cm": [ARENA_CM, ARENA_CM], "walls_px_x0_x1_y0_y1": list(WALLS_PX), "px_per_cm": PX_PER_CM,
                  "objects_cm": OBJECTS, "n_exploration_bouts": len(bouts),
                  "coordinates": "x to the right, y downwards (image axes), in cm from the top-left wall; "
                                 "head direction 0 deg = right, 90 deg = up, as in the toolkit"},
        "lfp": {"theta_hz": "7 + 0.06 x speed (cm/s), 5.5-10.5", "theta_amplitude_uV": "(50 + 5 x speed, max 160) x "
                f"{g['theta_amp']} in CA1, 0.35x and 40 deg later in PFC",
                "gamma": "60-90 Hz in CA1, amplitude highest at theta phase 180 deg (modulation 0.8)"},
        "units": truth_units,
    }
    (mouse / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{name} ({group}): {len(bouts)} exploration bouts, camera drift {drift_ppm:+.0f} ppm, "
        f"{sum(u['n_spikes'] for u in truth_units):,} spikes in {len(truth_units)} units")


README = """Synthetic ephys_toolkit dataset (generated by scripts/make_synthetic_data.py).

Each mouse folder has:
  processed/                 output of the preprocessing (LFP, spike band, metadata with 2 LED events)
  recording.json, amplifier.dat
                             the raw broadband recording (flat binary), to try the preprocessing app
  LED_info.csv               2 LED events (start and end) and the nominal frame rate
  exploration_segments.csv   object_A / object_B exploration bouts (video frames)
  *DLC*.csv                  DeepLabCut-style tracking: nose, left_ear, right_ear, body, tail_base
  ground_truth.json          what was simulated: units, place fields, theta locking, camera drift, ...

Settings to use in the suite:
  Page 1    video fps 30 (read from LED_info.csv); the video clock is corrected with the 2 LED events
  Page 11   position = body, head vector from left_ear + right_ear to nose,
            arena 50 x 50 cm, walls x0 = 40, x1 = 540, y0 = 30, y1 = 530 px
  Regions   CA1 = CH1-CH4, PFC = CH5-CH8; CH9 is a noisy channel marked as bad.

Each mouse has 5 CA1 place cells (bursting), 1 CA1 theta-locked fast-spiking interneuron, 2 PFC cells that fire
3x more during object_A or object_B exploration, 1 PFC head-direction cell and 2 weakly theta-modulated PFC cells.
CA1 units and PFC units each sit on the 4 channels of their region, like tetrodes. The data were preprocessed
without median reference (CAR alpha = 0): no common noise is simulated, and with tetrode-like channels a median
reference subtracts part of each spike from itself (try it in the preprocessing app on mouse_01 to see the effect).

Groups (groups.csv): 'treated' mice have 30% weaker theta, weaker theta locking (0.25 vs 0.6) and wider place fields.
Camera clocks drift by up to +-800 ppm (see ground_truth.json -> video).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "ephys_synthetic"))
    ap.add_argument("--mice", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--raw", choices=("first", "all", "none"), default="first",
                    help="keep the raw recording for the first mouse, all mice or none (default: first)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        ans = input(f"{out} is not empty. Delete and regenerate it? [y/N] ")
        if ans.strip().lower() != "y":
            return
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = ["control" if i % 2 == 0 else "treated" for i in range(a.mice)]
    pd.DataFrame({"mouse": [f"mouse_{i + 1:02d}" for i in range(a.mice)], "group": groups}).to_csv(out / "groups.csv", index=False)
    (out / "README.txt").write_text(README)
    for i in range(a.mice):
        name = f"mouse_{i + 1:02d}"
        print(f"=== {name} ({i + 1}/{a.mice}) ===", flush=True)
        make_mouse(out, name, groups[i], a.minutes, a.seed * 1000 + i,
                   a.raw == "all" or (a.raw == "first" and i == 0), log=lambda *m: None)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()

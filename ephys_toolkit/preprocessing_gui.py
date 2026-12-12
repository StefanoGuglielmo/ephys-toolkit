from __future__ import annotations

import json
import queue
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import preprocessing as pp
from . import ui_theme as ui

DEFAULT_QC_START_S, DEFAULT_QC_DUR_S = 30.0, 10.0
NAV_LABELS = {1: "Synchronisation", 2: "Channels & QC", 3: "Process & save"}
NAV_SUBTITLES = {1: "Find the LED onset that defines t = 0, automatically or by hand.",
                 2: "Mark bad channels, assign regions and look at raw, LFP or spike-band traces.",
                 3: "Filter, reference and save the LFP and spike-band recordings with their metadata."}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ephys toolkit · Preprocessing")
        ui.apply(self)
        ui.fit_window(self, 1400, 900)
        self.minsize(1000, 640)
        self.shell = ui.Shell(self, "ephys toolkit", "Preprocessing")

        self.q: queue.Queue = queue.Queue()
        self.rec = None
        self.mice: dict[str, Path] = {}
        self.mouse_dir: Path | None = None
        self.raw_dir: Path | None = None
        self.neural: list[str] = []
        self.led_trace = None
        self.led_trace_channel = None
        self.led_sample: int | None = None
        self.bad_vars: dict[str, tk.BooleanVar] = {}
        self.region_vars: dict[str, tk.StringVar] = {}
        self.action_buttons: list[ttk.Button] = []

        self._build_top()
        self._build_notebook()
        self.after(100, self._poll)

    def guard(self, fn):
        def wrapper(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:
                self.log(f"ERROR: {e}")
                messagebox.showerror("Error", str(e))
        return wrapper

    def log(self, msg: str):
        self.q.put(("log", msg))

    def _append_log(self, msg: str):
        self.shell.log.append(msg)

    def run_async(self, work, done=None):
        self._set_busy(True)

        def worker():
            try:
                self.q.put(("done", done, work(), None))
            except Exception:
                self.q.put(("done", done, None, traceback.format_exc()))

        threading.Thread(target=worker, daemon=True).start()

    def _set_busy(self, busy: bool):
        for b in self.action_buttons:
            b.configure(state="disabled" if busy else "normal")
        ui.set_busy(self.pbar, busy)

    def _poll(self):
        try:
            while True:
                kind, *rest = self.q.get_nowait()
                if kind == "log":
                    self._append_log(rest[0])
                else:
                    cb, res, err = rest
                    self._set_busy(False)
                    if err:
                        self._append_log(err)
                        messagebox.showerror("Error", err.strip().splitlines()[-1])
                    elif cb:
                        try:
                            cb(res)
                        except Exception as e:
                            self._append_log(f"ERROR: {e}")
                            messagebox.showerror("Error", str(e))
        except queue.Empty:
            pass
        self.after(100, self._poll)

    @staticmethod
    def getf(var: tk.StringVar, name: str) -> float:
        try:
            return float(var.get().replace(",", "."))
        except ValueError:
            raise ValueError(f"'{name}' must be a number.") from None

    def _button(self, parent, text, cmd, action=False, primary=False):
        b = ttk.Button(parent, text=text, command=self.guard(cmd), style="Accent.TButton" if primary else "TButton")
        if action:
            self.action_buttons.append(b)
        return b

    def _entry(self, parent, label, var, row, col=0, width=9):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=4, pady=3)
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=col + 1, sticky="w", padx=4)

    @staticmethod
    def _embed(parent, fig):
        holder = ttk.Frame(parent)
        holder.pack(fill="both", expand=True, padx=4, pady=4)
        canvas = FigureCanvasTkAgg(fig, master=holder)
        tb_frame = ttk.Frame(holder)
        tb_frame.pack(side="bottom", fill="x")
        tb = NavigationToolbar2Tk(canvas, tb_frame)
        for w in (tb, *tb.winfo_children()):
            try:
                w.configure(background=ui.C["bg"])
            except tk.TclError:
                pass
        tb.update()
        widget = canvas.get_tk_widget()
        widget.configure(width=300, height=180)
        widget.pack(side="top", fill="both", expand=True)
        return canvas

    def _build_top(self):
        top = self.shell.topbar
        top.columnconfigure(1, weight=1)
        self.root_var = tk.StringVar()
        ttk.Label(top, text="Ephys folder", style="Hint.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(top, textvariable=self.root_var).grid(row=0, column=1, sticky="we")
        self._button(top, "Browse…", self.browse_root).grid(row=0, column=2, padx=(8, 4))
        self._button(top, "Refresh", self.refresh_mice).grid(row=0, column=3, padx=4)
        ttk.Separator(top, orient="vertical").grid(row=0, column=4, sticky="ns", padx=14)
        self.mouse_var = tk.StringVar()
        self.block_var = tk.StringVar(value=str(pp.DEFAULT_BLOCK))
        self.stream_var = tk.StringVar()
        self.segment_var = tk.StringVar()
        ttk.Label(top, text="Mouse", style="Hint.TLabel").grid(row=0, column=5, padx=(0, 8))
        self.mouse_cb = ttk.Combobox(top, textvariable=self.mouse_var, state="readonly", width=20)
        self.mouse_cb.grid(row=0, column=6)
        self._button(top, "Load recording", self.load_recording, action=True, primary=True).grid(row=0, column=7, padx=(8, 0))
        opt = ttk.Frame(top)
        opt.grid(row=1, column=0, columnspan=8, sticky="we", pady=(8, 0))
        self.info_var = tk.StringVar(value="No recording loaded.")
        ttk.Label(opt, textvariable=self.info_var, style="Status.TLabel").pack(side="left")
        self.pbar = ttk.Progressbar(opt, mode="indeterminate", length=160, style="Idle.Horizontal.TProgressbar")
        self.pbar.pack(side="right")
        for label, var, w in (("Segment", self.segment_var, 5), ("Stream", self.stream_var, 14), ("Block", self.block_var, 5)):
            ttk.Entry(opt, textvariable=var, width=w).pack(side="right", padx=(4, 14))
            ttk.Label(opt, text=label, style="Hint.TLabel").pack(side="right")
        ttk.Label(opt, text="Open Ephys only:", style="Hint.TLabel").pack(side="right", padx=(0, 8))
        self.after(200, self.refresh_mice)

    def _page(self, text):
        tab = ttk.Frame(self.nb, padding=(24, 18, 24, 12))
        self.nb.add(tab, text=text)
        num, _ = self.nb.split(text)
        ui.page_header(tab, f"{num}  ·  {self.nb.title(text)}", self.nb.subtitle(text))
        return tab

    def _build_notebook(self):
        self.nb = ui.SideNav(self.shell.body, self.shell.nav, {1: "Steps"}, NAV_LABELS, NAV_SUBTITLES)
        self.nb.pack(fill="both", expand=True)
        self.shell.footer_text("Ctrl+PgUp / PgDn: previous / next step")
        self._build_sync_tab()
        self._build_qc_tab()
        self._build_process_tab()

    def _build_sync_tab(self):
        tab = self._page("1. Synchronisation")
        bar = ttk.LabelFrame(tab, text="Automatic detection")
        bar.pack(fill="x", pady=(0, 8))
        self.led_ch_var = tk.StringVar(value=pp.DEFAULT_LED_CHANNEL)
        self.led_thr_var = tk.StringVar(value=str(pp.DEFAULT_LED_THRESHOLD_UV / 1000))
        self._entry(bar, "LED channel", self.led_ch_var, 0, 0, width=8)
        self._entry(bar, "Threshold (mV)", self.led_thr_var, 0, 2, width=9)
        self._button(bar, "Auto threshold", self.auto_threshold, action=True).grid(row=0, column=4, padx=6)
        self._button(bar, "Detect LED", self.detect_led, action=True, primary=True).grid(row=0, column=5, padx=6)
        self._button(bar, "Save LED events to processed files", self.save_led_events).grid(row=0, column=6, padx=6)
        man = ttk.LabelFrame(tab, text="Manual synchronisation")
        man.pack(fill="x", pady=(0, 8))
        self.led_manual_var = tk.StringVar()
        self._entry(man, "LED onset time in the recording (s)", self.led_manual_var, 0, 0, width=12)
        self._button(man, "Use this time", self.set_manual_led, action=True).grid(row=0, column=2, padx=6)
        ttk.Label(man, style="Hint.TLabel", text="Type the time, or click on the trace to fill it. "
                  "The onset is detected at the start of the rising edge (10% of the step).").grid(row=0, column=3, padx=6)
        self.sync_var = tk.StringVar(value="LED not detected yet.")
        ttk.Label(tab, textvariable=self.sync_var, style="Info.TLabel").pack(anchor="w", pady=(0, 4))
        self.led_fig = Figure(figsize=(8, 3.6), tight_layout=True)
        self.led_canvas = self._embed(tab, self.led_fig)
        self.led_canvas.mpl_connect("button_press_event", self._on_led_click)

    def _build_qc_tab(self):
        tab = self._page("2. Channels & QC")

        left = ttk.LabelFrame(tab, text="Channels (bad / region)")
        left.pack(side="left", fill="y", padx=(0, 10))
        self.regions_var = tk.StringVar()
        self.assign_var = tk.StringVar()
        self.assign_region_var = tk.StringVar()
        reg = ttk.Frame(left)
        reg.pack(fill="x", padx=4, pady=2)
        ttk.Label(reg, text="Regions").grid(row=0, column=0, sticky="w")
        ttk.Entry(reg, textvariable=self.regions_var, width=22).grid(row=0, column=1, padx=4)
        ttk.Button(reg, text="Update", command=self.guard(self._refresh_region_choices)).grid(row=0, column=2)
        ttk.Label(reg, text="Channels").grid(row=1, column=0, sticky="w")
        ttk.Entry(reg, textvariable=self.assign_var, width=22).grid(row=1, column=1, padx=4, pady=2)
        self.assign_cb = ttk.Combobox(reg, textvariable=self.assign_region_var, values=[], width=8)
        self.assign_cb.grid(row=1, column=2)
        ttk.Button(reg, text="Assign", command=self.guard(self.assign_channels)).grid(row=1, column=3, padx=2)
        ttk.Label(reg, text="e.g. CH1-CH4, CH13", style="Hint.TLabel").grid(row=2, column=1, sticky="w")
        canvas = tk.Canvas(left, width=230, highlightthickness=0)
        sb = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        self.ch_inner = ttk.Frame(canvas)
        self.ch_inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.ch_inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="y")
        sb.pack(side="right", fill="y")

        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.view_var = tk.StringVar(value="Raw (synchronised)")
        self.qc_start_var = tk.StringVar(value=str(DEFAULT_QC_START_S))
        self.qc_dur_var = tk.StringVar(value=str(DEFAULT_QC_DUR_S))
        ttk.Label(bar, text="View").grid(row=0, column=0, padx=4)
        ttk.Combobox(bar, textvariable=self.view_var, state="readonly", width=20,
                     values=["Raw (synchronised)", "LFP", "Spike band"]).grid(row=0, column=1, padx=4)
        self._entry(bar, "Start (s)", self.qc_start_var, 0, 2, width=7)
        self._entry(bar, "Duration (s)", self.qc_dur_var, 0, 4, width=7)
        self._button(bar, "Plot", self.plot_qc).grid(row=0, column=6, padx=8)
        ttk.Label(right, text="Raw view shows all neural channels (bad ones in red); "
                              "LFP / Spike views show analysis channels only, using the parameters of page 3.",
                  style="Hint.TLabel").pack(anchor="w", pady=2)
        self.qc_fig = Figure(figsize=(8, 5), tight_layout=True)
        self.qc_canvas = self._embed(right, self.qc_fig)

    def _build_process_tab(self):
        tab = self._page("3. Process & save")

        lfp = ttk.LabelFrame(tab, text="LFP")
        lfp.pack(fill="x", pady=(0, 10))
        self.lfp_min_var = tk.StringVar(value=str(pp.DEFAULT_LFP_FMIN))
        self.lfp_max_var = tk.StringVar(value=str(pp.DEFAULT_LFP_FMAX))
        self.lfp_rs_var = tk.StringVar(value=str(pp.DEFAULT_LFP_RESAMPLE))
        self._entry(lfp, "Bandpass min (Hz)", self.lfp_min_var, 0, 0)
        self._entry(lfp, "Bandpass max (Hz)", self.lfp_max_var, 0, 2)
        self._entry(lfp, "Resample (Hz)", self.lfp_rs_var, 0, 4)

        spk = ttk.LabelFrame(tab, text="Spike band")
        spk.pack(fill="x", pady=(0, 10))
        self.spk_min_var = tk.StringVar(value=str(pp.DEFAULT_SPIKE_FMIN))
        self.spk_max_var = tk.StringVar(value=str(pp.DEFAULT_SPIKE_FMAX))
        self.car_var = tk.StringVar(value=str(pp.DEFAULT_CAR_ALPHA))
        self.car_region_var = tk.BooleanVar(value=False)
        self._entry(spk, "Bandpass min (Hz)", self.spk_min_var, 0, 0)
        self._entry(spk, "Bandpass max (Hz)", self.spk_max_var, 0, 2)
        self._entry(spk, "CAR alpha (0–1)", self.car_var, 0, 4)
        ttk.Checkbutton(spk, text="Median reference within each region", variable=self.car_region_var).grid(
            row=0, column=6, sticky="w", padx=8)
        ttk.Label(spk, text="alpha=1: full median subtraction (lazy, memory-safe). "
                            "Other values need the whole recording in RAM. Per region: use when regions are on "
                            "different probes or shanks; channels without a region form their own group.",
                  style="Hint.TLabel").grid(row=1, column=0, columnspan=7, sticky="w", padx=4, pady=2)

        out = ttk.LabelFrame(tab, text="Output")
        out.pack(fill="x", pady=(0, 10))
        self.out_var = tk.StringVar()
        self.save_lfp_var = tk.BooleanVar(value=True)
        self.save_spk_var = tk.BooleanVar(value=True)
        ttk.Label(out, text="Output folder").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(out, textvariable=self.out_var, width=70).grid(row=0, column=1, sticky="we", padx=4)
        self._button(out, "Browse…", self.browse_out).grid(row=0, column=2, padx=4)
        ttk.Checkbutton(out, text="Save LFP", variable=self.save_lfp_var).grid(row=1, column=0, padx=4, sticky="w")
        ttk.Checkbutton(out, text="Save spike band", variable=self.save_spk_var).grid(row=1, column=1, padx=4, sticky="w")
        out.columnconfigure(1, weight=1)

        run = ttk.Frame(tab)
        run.pack(fill="x", pady=6)
        self._button(run, "Run preprocessing & save", self.run_processing, action=True, primary=True).pack(side="left")

    def region_names(self):
        return [r.strip() for r in self.regions_var.get().replace(";", ",").split(",") if r.strip()]

    def assign_channels(self):
        chs = pp.parse_channel_spec(self.assign_var.get(), self.neural)
        region = self.assign_region_var.get().strip()
        for c in chs:
            self.region_vars[c].set(region)

    def _refresh_region_choices(self):
        for cb in self.region_cbs:
            cb["values"] = [""] + self.region_names()
        self.assign_cb["values"] = self.region_names()

    def _build_channel_list(self, bad, assignment):
        for w in self.ch_inner.winfo_children():
            w.destroy()
        self.bad_vars, self.region_vars, self.region_cbs = {}, {}, []
        for col, text in enumerate(("Channel", "Bad", "Region")):
            ttk.Label(self.ch_inner, text=text).grid(row=0, column=col, padx=4)
        for i, ch in enumerate(self.neural, start=1):
            bv = tk.BooleanVar(value=ch in bad)
            rv = tk.StringVar(value=assignment.get(ch, ""))
            self.bad_vars[ch], self.region_vars[ch] = bv, rv
            ttk.Label(self.ch_inner, text=ch).grid(row=i, column=0, sticky="w", padx=4)
            ttk.Checkbutton(self.ch_inner, variable=bv).grid(row=i, column=1)
            cb = ttk.Combobox(self.ch_inner, textvariable=rv, values=[""] + self.region_names(), width=10)
            cb.grid(row=i, column=2, padx=4, pady=1)
            self.region_cbs.append(cb)

    def browse_root(self):
        d = filedialog.askdirectory(title="Select the ephys folder (or a single mouse folder)")
        if d:
            self.root_var.set(d)
            self.refresh_mice()

    def browse_out(self):
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            self.out_var.set(d)

    def refresh_mice(self):
        if not self.root_var.get().strip():
            self.info_var.set("Choose the ephys folder (or a single mouse folder).")
            return
        root = Path(self.root_var.get().strip()).expanduser()
        self.mice = pp.list_mice(root)
        names = list(self.mice)
        self.mouse_cb["values"] = names
        self.mouse_var.set(names[0] if names else "")
        if names:
            self.info_var.set(f"{len(names)} recording{'s' if len(names) > 1 else ''} found in {root}: {', '.join(names)}")
        elif not root.is_dir():
            self.info_var.set(f"Folder not found: {root}")
        else:
            self.info_var.set(f"No mouse folder in {root} has a 'Record Node …' subfolder or a {pp.RECORDING_FILE} file.")

    def load_recording(self):
        name = self.mouse_var.get()
        if name not in self.mice:
            raise ValueError("Select a mouse first.")
        self.mouse_dir = self.mice[name]
        self.raw_dir = pp.find_raw_dir(self.mouse_dir)
        self.log(f"Loading {self.raw_dir} ...")
        self.update_idletasks()
        seg_txt = self.segment_var.get().strip()
        self.rec = pp.load_recording(self.raw_dir, int(self.getf(self.block_var, "Block")),
                                     self.stream_var.get().strip() or None,
                                     int(seg_txt) if seg_txt else None, self.log)

        info = pp.recording_summary(self.rec)
        self.neural = info["neural_channels"]
        self.info_var.set(f"{name}: {info['fs']:.0f} Hz, {info['duration_s'] / 60:.2f} min, "
                          f"{len(self.neural)} neural channels, {len(info['aux_channels'])} auxiliary channels")
        self.log(f"Sampling frequency: {info['fs']:.4f} Hz | samples: {info['n_samples']:,} "
                 f"| duration: {info['duration_s'] / 60:.2f} min")
        self.log(f"Channels: {info['all_channels']}")
        if self.led_ch_var.get().strip() not in info["all_channels"] and info["aux_channels"]:
            self.led_ch_var.set(info["aux_channels"][0])
        for fname in ("exploration_segments.csv", "LED_info.csv"):
            self.log(f"{fname}: {'found' if (self.mouse_dir / fname).exists() else 'MISSING'}")

        self.led_trace, self.led_trace_channel, self.led_sample = None, None, None
        self.led_events = None
        self.led_method = "auto"
        self.led_manual_var.set("")
        self.sync_var.set("LED not detected yet.")
        for fig, canvas in ((self.led_fig, self.led_canvas), (self.qc_fig, self.qc_canvas)):
            fig.clear()
            canvas.draw_idle()
        self.out_var.set(str(self.mouse_dir / "processed"))
        bad, assignment = [], {}
        meta_path = self.mouse_dir / "processed" / pp.METADATA_FILE
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                bad = meta["quality_control"]["excluded_channels"]
                anat = meta["anatomical_assignment"]
                regs = anat.get("regions") or {k[:-len("_channels")].upper(): v for k, v in anat.items() if k.endswith("_channels")}
                assignment = {c: r for r, chs in regs.items() for c in chs}
                names = self.region_names() + [r for r in regs if r not in self.region_names()]
                self.regions_var.set(", ".join(names))
                self.led_ch_var.set(meta["synchronization"]["channel"])
                self.led_thr_var.set(f"{meta['synchronization']['threshold'] / 1000:g}")
                self.car_region_var.set(meta.get("spike_processing", {}).get("reference_scope") == "region")
                if meta["synchronization"].get("method") == "manual":
                    self.led_manual_var.set(f"{meta['synchronization']['start_time_s']:.4f}")
                self.log("Previous preprocessing settings loaded from metadata.")
            except Exception:
                self.log("Could not read previous metadata; using defaults.")
        self._build_channel_list(bad, assignment)
        self._refresh_region_choices()

    def _need_rec(self):
        if self.rec is None:
            raise ValueError("Load a recording first.")

    def _get_led_trace(self, channel):
        if self.led_trace is not None and self.led_trace_channel == channel:
            return self.led_trace
        return pp.read_led_trace(self.rec, channel, self.log)

    def auto_threshold(self):
        self._need_rec()
        ch = self.led_ch_var.get().strip()

        def work():
            trace = self._get_led_trace(ch)
            return trace, pp.auto_led_threshold(trace)

        def done(res):
            trace, thr = res
            self.led_trace, self.led_trace_channel = trace, ch
            self.led_thr_var.set(f"{thr / 1000:.1f}")
            self.log(f"Auto threshold: {thr / 1000:.1f} mV")
            self._plot_led(thr, None)

        self.run_async(work, done)

    def detect_led(self):
        self._need_rec()
        ch = self.led_ch_var.get().strip()
        thr = self.getf(self.led_thr_var, "Threshold") * 1000.0

        def work():
            trace = self._get_led_trace(ch)
            fs = float(self.rec.get_sampling_frequency())
            sample, warn = pp.find_led_onset(trace, thr, fs)
            return trace, sample, warn, pp.find_led_onsets(trace, thr, fs)

        def done(res):
            trace, sample, warn, events = res
            self.led_trace, self.led_trace_channel, self.led_sample = trace, ch, sample
            self.led_events = events[events >= sample]
            self.led_method = "auto"
            fs = float(self.rec.get_sampling_frequency())
            self.led_manual_var.set(f"{sample / fs:.4f}")
            msg = f"LED detected at sample {sample:,} ({sample / fs:.3f} s)."
            if len(self.led_events) > 1:
                msg += (f" {len(self.led_events)} LED events in total (last at {self.led_events[-1] / fs:.1f} s): "
                        "LED_info.csv needs one row per event to correct clock drift.")
            self.sync_var.set(msg + ("  ⚠ " + warn if warn else ""))
            self.log(msg + (" WARNING: " + warn if warn else ""))
            self._plot_led(thr, sample)

        self.run_async(work, done)

    def save_led_events(self):
        self._need_rec()
        if self.led_events is None or self.led_sample is None:
            raise ValueError("Detect the LED automatically first (manual onsets have a single event).")
        fs = float(self.rec.get_sampling_frequency())
        pp.write_sync_events(self.out_var.get().strip(), (self.led_events - self.led_sample) / fs, self.log)

    def _on_led_click(self, event):
        if event.inaxes is not None and event.xdata is not None and self.rec is not None:
            self.led_manual_var.set(f"{max(0.0, event.xdata):.4f}")

    def set_manual_led(self):
        self._need_rec()
        fs = float(self.rec.get_sampling_frequency())
        t = self.getf(self.led_manual_var, "LED onset time")
        n = self.rec.get_num_frames(segment_index=pp.SEGMENT)
        sample = int(round(t * fs))
        if not 0 <= sample < n:
            raise ValueError(f"Time outside the recording (0 - {n / fs:.2f} s).")
        ch = self.led_ch_var.get().strip()
        if self.led_trace is None or self.led_trace_channel != ch:
            self.led_trace, self.led_trace_channel = self._get_led_trace(ch), ch
        self.led_sample, self.led_method, self.led_events = sample, "manual", None
        msg = f"LED onset set manually at sample {sample:,} ({sample / fs:.3f} s)."
        self.sync_var.set(msg)
        self.log(msg)
        self._plot_led(self.getf(self.led_thr_var, "Threshold") * 1000.0, sample)

    def _plot_led(self, thr_uv, sample):
        fs = float(self.rec.get_sampling_frequency())
        idx, y = pp.minmax_decimate(self.led_trace)
        ax = self.led_fig.clear() or self.led_fig.add_subplot(111)
        ax.plot(idx / fs, y, lw=0.7, label=self.led_trace_channel)
        ax.axhline(thr_uv, color="tab:orange", ls="--", lw=1, label="threshold")
        if sample is not None:
            ax.axvline(sample / fs, color="tab:red", lw=1.2, label=f"LED onset ({sample / fs:.3f} s)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Signal (µV, scaled)")
        ax.legend(loc="upper right")
        self.led_canvas.draw_idle()

    def collect_params(self) -> dict:
        self._need_rec()
        if self.led_sample is None:
            raise ValueError("Detect the LED synchronisation first (page 1).")
        p = dict(
            led_sample=self.led_sample,
            out_dir=self.out_var.get().strip(),
            bad_channels=[c for c, v in self.bad_vars.items() if v.get()],
            regions={r: [c for c, v in self.region_vars.items() if v.get().strip() == r]
                     for r in dict.fromkeys(v.get().strip() for v in self.region_vars.values()) if r},
            lfp_fmin=self.getf(self.lfp_min_var, "LFP min"),
            lfp_fmax=self.getf(self.lfp_max_var, "LFP max"),
            lfp_resample=self.getf(self.lfp_rs_var, "Resample"),
            spike_fmin=self.getf(self.spk_min_var, "Spike min"),
            spike_fmax=self.getf(self.spk_max_var, "Spike max"),
            car_alpha=self.getf(self.car_var, "CAR alpha"),
            car_scope="region" if self.car_region_var.get() else "global",
            save_lfp=self.save_lfp_var.get(),
            save_spike=self.save_spk_var.get(),
            led_channel=self.led_ch_var.get().strip(),
            led_method=self.led_method,
            led_events=self.led_events,
            led_threshold_uv=self.getf(self.led_thr_var, "Threshold") * 1000.0,
            raw_dir=self.raw_dir,
            block_index=int(self.getf(self.block_var, "Block")),
            segment_index=int(self.segment_var.get()) if self.segment_var.get().strip() else None,
        )
        pp.check_params(float(self.rec.get_sampling_frequency()), p["lfp_fmin"], p["lfp_fmax"],
                        p["lfp_resample"], p["spike_fmin"], p["spike_fmax"], p["car_alpha"], p["car_scope"])
        if all(c in p["bad_channels"] for c in self.neural):
            raise ValueError("All neural channels are marked as bad.")
        return p

    def plot_qc(self):
        p = self.collect_params()
        label = self.view_var.get()
        mode = "lfp" if label == "LFP" else "spike" if label == "Spike band" else "raw"
        bad = p["bad_channels"]
        chans = self.neural if mode == "raw" else [c for c in self.neural if c not in bad]
        t0 = self.getf(self.qc_start_var, "Start")
        dur = self.getf(self.qc_dur_var, "Duration")

        x, fs = pp.get_qc_traces(
            self.rec, p["led_sample"], chans, mode, t0, dur,
            p["lfp_fmin"], p["lfp_fmax"], p["lfp_resample"],
            p["spike_fmin"], p["spike_fmax"], p["car_alpha"], p["car_scope"], p["regions"], self.log)

        step = max(np.median(np.percentile(np.abs(x - x.mean(0)), 99, axis=0)) * 2.2, 1e-6)
        ax = self.qc_fig.clear() or self.qc_fig.add_subplot(111)
        for i, ch in enumerate(chans):
            idx, y = pp.minmax_decimate(x[:, i] - x[:, i].mean())
            ax.plot(t0 + idx / fs, y - i * step, lw=0.5, color="tab:red" if ch in bad else "k")
        ax.set_yticks([-i * step for i in range(len(chans))])
        ax.set_yticklabels(chans, fontsize=8)
        for lbl, ch in zip(ax.get_yticklabels(), chans):
            if ch in bad:
                lbl.set_color("tab:red")
        ax.set_ylim(-(len(chans) - 0.3) * step, 1.2 * step)
        ax.set_xlim(t0, t0 + x.shape[0] / fs)
        ax.set_xlabel("Time since LED (s)")
        ax.set_title(f"{label} — {len(chans)} channels (offset step ≈ {step:.0f} µV)")
        self.qc_canvas.draw_idle()

    def run_processing(self):
        p = self.collect_params()
        if not (p["save_lfp"] or p["save_spike"]):
            raise ValueError("Select at least one output (LFP or spike band).")
        if not p["out_dir"]:
            raise ValueError("Choose an output folder.")
        rec = self.rec
        self.log("=== Running preprocessing ===")

        def done(res):
            self.log("=== Done ===")
            messagebox.showinfo("Done", "Preprocessing finished.\n\n"
                                + "\n".join(f"{k}: {v}" for k, v in res.items()))

        self.run_async(lambda: pp.run_pipeline(rec, log=self.log, **p), done)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

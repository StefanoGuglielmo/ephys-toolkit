from __future__ import annotations

import base64
import io
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure

from . import core, export as ex, extra as ea, group as grp, lfp as la, phase as pl, plots_spikes as sp
from . import sorting as ss, spatial as spa, spikes as sa, trajectory as tj, ui_theme as ui
from .core import SAVE_KW, ensure_readable_size, tight_size


EPOCH_TYPES = {"Starts at exploration start, fixed length": "from_start",
               "Starts at exploration start, up to window length (shorter kept whole)": "from_start_max",
               "Starts at exploration start, whole segment": "segment",
               "Centred on the segment": "centered"}
TIME_REFS = {"Seconds since LED (synced)": "led", "Video time (seconds)": "video"}
MODES = {"whole": "Entire recording", "interval": "Time interval", "epochs": "Behaviour epochs (scorer file)"}
METHODS = {"mua": "Multiunit (threshold crossings, no sorting)",
           "su": "Single units (MountainSort5 sorting)"}
QC_VIEWS = ["Noise & rate over time", "Amplitudes, intervals, rate per channel", "Waveforms"]
SU_QC_VIEWS = ["Quality metrics (pass / fail)", "Templates of all units", "Template similarity & cross-correlograms",
               "Rate of all units over time", "Single unit summary (selected unit)"]
V_BARS = "Rate per label (bars)"
V_SCATTER = "Unit rate: label vs label (scatter)"
V_PETH = "Peri-event histogram (PETH)"
V_PETH_POP = "PETH of all units (sorted by peak)"
V_RASTER = "Raster + PETH of one unit / group"
V_PETH_HM = "PETH heatmap (one row per epoch)"
V_TIME = "Rate over the entire recording"
V_EPOCH_MUA = "Epoch × channel heatmap"
V_EPOCH_SU = "Epoch × unit heatmap"
V_SUMMARY = "Single unit summary (selected unit)"
RESULT_VIEWS = {
    "mua": [V_BARS, V_PETH, V_PETH_HM, V_TIME, V_EPOCH_MUA],
    "su": [V_BARS, V_SCATTER, V_PETH, V_PETH_POP, V_RASTER, V_PETH_HM, V_TIME, V_EPOCH_SU, V_SUMMARY],
}
EPOCH_VIEWS = {V_PETH, V_PETH_HM, V_PETH_POP, V_RASTER}


SHOW = {"Rate (Hz)": ("Hz", "rate_hz"),
        "Rate of each unit (Hz): dots = units, SEM across units": ("unit", "unit_rate_hz"),
        "Rate per unit / channel (Hz)  (pooled group ÷ its members)": ("per_member", "rate_per_member_hz"),
        "Fold of whole-recording rate": ("fold", "rate_fold"),
        "z-score vs whole recording": ("z", "rate_z")}
GROUP_SETS = {
    "mua": [("Regions + custom groups", ("region", "custom")), ("Channels", ("channel",)), ("All groups", None)],
    "su": [("Pooled (regions + cell types)", ("region", "celltype")), ("Single units", ("unit",)),
           ("All groups", None)],
}
POLARITIES = ["negative", "positive", "both"]
PHY_EXCLUDE = {"noise": ("noise",), "noise + mua": ("noise", "mua"), "nothing": ()}

CHANNEL_MODES = {"Individual channels": "channels", "Average of each region": "region_average"}
PL_VIEWS = ["Coupling strength (bars)", "Phase histograms (one group)", "Heatmap: group × band",
            "Preferred phase (polar)", "Spikes on the cycle: average", "Spikes on the cycle: epoch by epoch",
            "Spikes on the real LFP (one epoch)"]
ALL_BANDS = "all bands"
PL_METRICS = {"PPC (2nd harmonic if two-peaked)": "ppc_best", "PPC: one preferred phase": "ppc",
              "PPC 2nd harmonic: two preferred phases": "ppc2", "Mean vector length (MVL)": "mvl",
              "PPC z-score vs surrogates": "ppc_z"}
PSD_SCALES = {"PSD axis: linear, from 0": "linear", "PSD axis: log": "log"}

CFC_VIEWS = ["Coupling strength (MI dots)", "Amplitude along the slow cycle", "Comodulogram",
             "Amplitude by phase and frequency", "Amplitude around slow-wave peaks"]
SPEC_VIEWS = ["Spectrogram (dB vs baseline)", "Spectrogram (% vs baseline)", "Spectrogram (absolute power)",
              "Band power over time (dB)", "Band power over time (absolute)", "Band change (dots)"]
ACG_VIEWS = ["Bursting metrics (dots)", "Rhythm / rate metrics (dots)", "Autocorrelograms: fine (±50 ms)",
             "Autocorrelograms: wide (±500 ms)"]
TRACK_VIEWS = ["Trajectory and quality", "Head direction", "Speed / direction over time"]
TRAJ_VIEWS = ["Cycle-locked loops (stages)", "Cycle-locked geometry and statistics", "Space coloured by label", "Space coloured by speed",
              "Space coloured by x", "Space coloured by y", "Space coloured by head direction", "Aligned to epochs", "Geometry and separation",
              "Behaviour and the trajectory"]
SPATIAL_VIEWS = ["Place maps (all groups)", "Head direction tuning (all groups)", "Place metrics (dots)",
                 "Head direction metrics (dots)", "Place metrics by region (units = dots)", "Head direction metrics by region (units = dots)",
                 "Single unit: place", "Single unit: head direction", "Remapping between labels", "Population decoding"]
GRP_MAPS_NORM = "Mean place maps per group (each unit normalised to its peak)"
GRP_MAPS_RAW = "Mean place maps per group (raw rate, Hz)"
GRP_SPECTRA = "LFP spectra per group"
POP_VIEWS = ["Population vectors", "Decoder", "Decoding over time", "PCA of the population"]
ALIGNS = {"start of the segment": "start", "end of the segment": "end", "centre of the segment": "center"}

PRIMARY_PREFIXES = ("Run", "Detect", "Process", "Merge")
NAV_SECTIONS = {1: "Data", 4: "Spikes & LFP", 11: "Behaviour & space", 14: "Cohort"}
NAV_LABELS = {1: "Data & sync", 2: "Detection & sorting", 3: "Analysis windows", 4: "Firing rates", 5: "LFP power",
              6: "Phase locking", 7: "Cross-frequency", 8: "Spectrogram", 9: "Autocorrelograms", 10: "Population & decoding",
              11: "Tracking", 12: "Spatial firing", 13: "Neural trajectories", 14: "Group analysis"}
NAV_SUBTITLES = {
    1: "Video frame rate, LED synchronisation and a summary of the loaded recording.",
    2: "Detect multiunit events or sort single units, then check their quality.",
    3: "Choose what to analyse (whole recording, an interval or behavioural epochs) and the channel or unit groups.",
    4: "Firing rates per channel, unit, region and behavioural label, PETHs and rasters.",
    5: "Welch spectra, absolute and relative band power.",
    6: "Spike–LFP phase locking (PPC, MVL) with surrogate statistics and FDR correction.",
    7: "Phase–amplitude coupling: modulation index, comodulograms and amplitude profiles.",
    8: "Time-resolved power around behavioural epochs, normalised to a baseline.",
    9: "Autocorrelograms, bursting and theta rhythmicity of spike trains.",
    10: "Population vectors, PCA and cross-validated decoding of behavioural labels.",
    11: "Import and clean the tracking, calibrate the arena, speed and head direction.",
    12: "Place and head-direction tuning, stability, remapping and position decoding.",
    13: "Population trajectories, their geometry and theta-cycle-locked dynamics.",
    14: "Merge exports across mice and compare groups and labels at the mouse level.",
}
BASE_DPI = 100
MAX_SIDE_PX = 9000
ZOOM_STEP = 1.25


def render_png(fig, dpi) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **SAVE_KW)
    return buf.getvalue()


def save_dialog(parent, fig, initial="figure"):
    f = filedialog.asksaveasfilename(parent=parent, defaultextension=".png", initialfile=f"{initial}.png",
                                     title="Save the figure",
                                     filetypes=[("PNG image", "*.png"), ("PDF (vector)", "*.pdf"),
                                                ("SVG (vector)", "*.svg"), ("TIFF image", "*.tif")])
    if f:
        fig.savefig(f, dpi=300, **SAVE_KW)
    return f


class FigureView(ttk.Frame):
    def __init__(self, parent, fig, height=620, title="figure", allow_popout=True, readable=True, popout_cb=None):
        super().__init__(parent)
        self.fig, self.title_text, self.readable = fig, title, readable
        self.popout_cb = popout_cb
        if not hasattr(fig, "_fv_base"):

            fig._fv_base = tuple(fig.get_size_inches())
            _clear = fig.clear

            def clear(*a, **k):
                fig.set_size_inches(*fig._fv_base, forward=False)
                return _clear(*a, **k)
            fig.clear = clear
        self.mode = "fit"
        self._scale = 1.0
        self._img = None
        self._tight = None
        self._after = None
        self._pending = True

        bar = ttk.Frame(self)
        bar.pack(side="top", fill="x")
        for text, cmd, w in (("Fit", self.fit, 5), ("−", lambda: self.zoom(1 / ZOOM_STEP), 3),
                             ("+", lambda: self.zoom(ZOOM_STEP), 3), ("100%", lambda: self.set_zoom(1.0), 6)):
            ttk.Button(bar, text=text, width=w, command=cmd, style="Tool.TButton").pack(side="left", padx=1, pady=2)
        self.zoom_var = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.zoom_var, width=8, style="Hint.TLabel").pack(side="left", padx=4)
        self._allow_popout = allow_popout
        if allow_popout:
            ttk.Button(bar, text="Open large window", command=self.popout, style="Tool.TButton").pack(side="left", padx=(10, 2))
        ttk.Button(bar, text="Save image…", command=self.save, style="Tool.TButton").pack(side="left", padx=2)
        ttk.Label(bar, style="Hint.TLabel", text="Ctrl+wheel = zoom · drag = move · double click = large window / fit").pack(
            side="right", padx=6)

        body = ttk.Frame(self)
        body.pack(side="top", fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, background=ui.C["canvas"], highlightthickness=0, width=900, height=height)
        self.vs = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        self.hs = ttk.Scrollbar(body, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.vs.set, xscrollcommand=self.hs.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vs.grid(row=0, column=1, sticky="ns")
        self.hs.grid(row=1, column=0, sticky="ew")
        self.item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas._is_fig = False

        c = self.canvas
        c.bind("<Configure>", self._on_resize)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._on_wheel(e, 120))
        c.bind("<Button-5>", lambda e: self._on_wheel(e, -120))
        c.bind("<ButtonPress-1>", self._drag_start)
        c.bind("<B1-Motion>", self._drag_move)
        c.bind("<ButtonRelease-1>", lambda e: c.configure(cursor=""))
        c.bind("<Double-Button-1>", self._double)

    def get_tk_widget(self):
        return self.canvas

    def draw_idle(self):
        self._pending = True
        self._tight = None
        if self._after is None:
            self._after = self.after(30, self.render)

    draw = draw_idle

    def fit(self):
        self.mode = "fit"
        self.render()

    def set_zoom(self, z, anchor=None):
        self._zoom_to(z, anchor)

    def zoom(self, factor, anchor=None):
        cur = self._scale if self.mode == "fit" else self.mode
        self._zoom_to(cur * factor, anchor)

    def _zoom_to(self, z, anchor=None):
        z = min(max(z, 0.1), 6.0)

        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        ax, ay = anchor if anchor else (cw / 2, ch / 2)
        old = self._scale
        fx, fy = self.canvas.canvasx(ax) / old, self.canvas.canvasy(ay) / old
        self.mode = z
        self.render()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self._scroll_to(fx * self._scale - ax, fy * self._scale - ay)

    def _scroll_to(self, x, y):
        bx0, by0, bx1, by1 = (float(v) for v in self.canvas.cget("scrollregion").split()) \
            if self.canvas.cget("scrollregion") else (0, 0, 1, 1)
        w, h = max(bx1 - bx0, 1), max(by1 - by0, 1)
        self.canvas.xview_moveto(max(0, x) / w)
        self.canvas.yview_moveto(max(0, y) / h)

    def render(self):
        self._after = None
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 60 or ch < 60:
            self._pending = True
            return
        if self.readable:
            ensure_readable_size(self.fig)
        if self._tight is None or self._tight[2] != tuple(self.fig.get_size_inches()):
            self._tight = (*tight_size(self.fig), tuple(self.fig.get_size_inches()))
        w_in, h_in = self._tight[:2]
        nat_w, nat_h = w_in * BASE_DPI, h_in * BASE_DPI
        if self.mode == "fit":
            scale = min((cw - 4) / nat_w, (ch - 4) / nat_h)
        else:
            scale = float(self.mode)
        scale = max(0.05, min(scale, MAX_SIDE_PX / max(nat_w, nat_h)))
        self._scale = scale
        try:
            png = render_png(self.fig, BASE_DPI * scale)
        except Exception as e:
            self.canvas.delete("msg")
            self.canvas.create_text(10, 10, anchor="nw", tags="msg", text=f"Could not draw the figure: {e}")
            return
        self.canvas.delete("msg")
        self._img = tk.PhotoImage(data=base64.b64encode(png))
        iw, ih = self._img.width(), self._img.height()
        self.canvas.itemconfigure(self.item, image=self._img)

        ox, oy = max(0, (cw - iw) // 2), max(0, (ch - ih) // 2)
        self.canvas.coords(self.item, ox, oy)
        self.canvas.configure(scrollregion=(0, 0, max(iw + ox, cw), max(ih + oy, ch)))
        overflow = iw > cw + 2 or ih > ch + 2
        self.canvas._is_fig = overflow
        self.zoom_var.set("fit" if self.mode == "fit" else f"{scale * 100:.0f}%")
        if self.mode == "fit":
            self.zoom_var.set(f"fit ({scale * 100:.0f}%)")
        self._pending = False

    def _on_resize(self, _e=None):
        if self.mode == "fit" or self._pending:
            if self._after is not None:
                self.after_cancel(self._after)
            self._after = self.after(150, self.render)

    def _on_wheel(self, e, delta=None):
        d = delta if delta is not None else e.delta
        if e.state & 0x4:
            self.zoom(ZOOM_STEP if d > 0 else 1 / ZOOM_STEP, anchor=(e.x, e.y))
            return "break"
        if not self.canvas._is_fig:
            return None
        step = -1 if d > 0 else 1
        if e.state & 0x1:
            self.canvas.xview_scroll(step * 3, "units")
        else:
            self.canvas.yview_scroll(step * 3, "units")
        return "break"

    def _drag_start(self, e):
        self.canvas.scan_mark(e.x, e.y)
        self.canvas.configure(cursor="fleur")

    def _drag_move(self, e):
        self.canvas.scan_dragto(e.x, e.y, gain=1)

    def _double(self, _e=None):
        if self._allow_popout:
            return self.popout()
        self.set_zoom(1.0) if self.mode == "fit" else self.fit()

    def save(self):
        save_dialog(self, self.fig, self.title_text.replace(" ", "_"))

    def popout(self):
        if self.popout_cb:
            return self.popout_cb()
        top = tk.Toplevel(self)
        top.title(self.title_text)
        sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
        top.geometry(f"{int(sw * 0.85)}x{int(sh * 0.85)}+{int(sw * 0.05)}+{int(sh * 0.04)}")
        view = FigureView(top, self.fig, height=400, title=self.title_text, allow_popout=False, readable=self.readable)
        view.pack(fill="both", expand=True)
        view.draw_idle()
        top.bind("<Escape>", lambda e: top.destroy())


class PlotSlot(ttk.Frame):

    def __init__(self, parent, fig, root, height, use_window, window_title):
        super().__init__(parent)
        self.fig, self.root, self.use_window, self.window_title = fig, root, use_window, window_title
        self.view = FigureView(self, fig, height=height, popout_cb=self.show_window)
        self.note = ttk.Frame(self)
        ttk.Label(self.note, style="Hint.TLabel", text="The plot is shown in the large plot window.").pack(side="left", padx=6)
        ttk.Button(self.note, text="Show plot window", command=self.show_window).pack(side="left", padx=4, pady=4)
        self.win = self.win_view = None
        self.apply_mode()

    @property
    def canvas(self):
        return self.view.canvas

    @property
    def title_text(self):
        return self.view.title_text

    @title_text.setter
    def title_text(self, t):
        self.view.title_text = t
        if self.win_view is not None:
            self.win_view.title_text = t

    def _refit(self):
        w = self.master
        while w is not None and not (hasattr(w, "_fit") and hasattr(w, "inner")):
            w = w.master
        if w is not None:
            self.update_idletasks()
            w._fit()

    def apply_mode(self):
        self.after_idle(self._refit)
        if self.use_window():
            self.view.pack_forget()
            self.note.pack(fill="x")
            if self.fig.axes:
                self.show_window()
        else:
            self.note.pack_forget()
            self.view.pack(fill="both", expand=True)
            self.view.draw_idle()

    def _window_open(self):
        return self.win is not None and self.win.winfo_exists() and self.win.state() != "withdrawn"

    def show_window(self):
        if self.win is None or not self.win.winfo_exists():
            self.win = tk.Toplevel(self.root)
            self.win.title(f"Plot · {self.window_title()}")
            sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
            self.win.geometry(f"{int(sw * 0.62)}x{int(sh * 0.78)}+{int(sw * 0.36)}+{int(sh * 0.05)}")
            self.win_view = FigureView(self.win, self.fig, height=400, title=self.view.title_text, allow_popout=False)
            self.win_view.pack(fill="both", expand=True)
            self.win.protocol("WM_DELETE_WINDOW", self.win.withdraw)
            self.win.bind("<Escape>", lambda e: self.win.withdraw())
        self.win.deiconify()
        self.win.lift()
        self.win_view.title_text = self.view.title_text
        self.win_view.draw_idle()

    def draw_idle(self):
        if self.use_window():
            if self.fig.axes or self._window_open():
                if self.fig.axes:
                    self.show_window()
                elif self.win_view is not None:
                    self.win_view.draw_idle()
        else:
            self.view.draw_idle()
            if self._window_open():
                self.win_view.draw_idle()

    draw = draw_idle


class ScrollFrame(ttk.Frame):

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, width=400, height=300)
        vs = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner = ttk.Frame(self.canvas)
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._fit)
        self.canvas.bind("<Configure>", self._fit)

    def _rewrap(self):
        self._wrap_job = None
        cw = self.canvas.winfo_width()
        if cw < 100 or cw == getattr(self, "_wrapped_at", None):
            return
        self._wrapped_at = cw
        x0 = self.canvas.winfo_rootx()
        stack = list(self.inner.winfo_children())
        while stack:
            w = stack.pop()
            stack.extend(w.winfo_children())
            if isinstance(w, ttk.Label):
                if not hasattr(w, "_wrap0"):
                    try:
                        w._wrap0 = int(str(w.cget("wraplength")) or 0)
                    except (tk.TclError, ValueError):
                        w._wrap0 = 0
                if not w.winfo_ismapped():
                    continue
                avail = max(260, cw - (w.winfo_rootx() - x0) - 40)
                long_static = not str(w.cget("textvariable")) and w.winfo_reqwidth() > avail
                if w._wrap0 > 0 or getattr(w, "_autowrap", False) or long_static:
                    w._autowrap = True
                    w.configure(wraplength=avail)
        self.after_idle(self._fit)

    def _fit(self, _event=None):
        if getattr(self, "_wrap_job", None) is None:
            self._wrap_job = self.after(120, self._rewrap)
        w = max(self.canvas.winfo_width(), self.inner.winfo_reqwidth())
        h = max(self.canvas.winfo_height(), self.inner.winfo_reqheight())
        self.canvas.itemconfigure(self.win, width=w, height=h)
        self.canvas.configure(scrollregion=(0, 0, w, h))


class FigUnitBrowser(tk.Toplevel):

    def __init__(self, master, units, segments=None, start=None):
        super().__init__(master)
        self.title(f"Single units - {units.mouse}")
        self.geometry("1250x900")
        self.units, self.segments = units, segments
        self.var = tk.StringVar(value=start if start in units.names else units.names[0])
        top = ttk.Frame(self)
        top.pack(fill="x", padx=6, pady=4)
        ttk.Button(top, text="◀", width=3, command=lambda: self.step(-1)).pack(side="left")
        cb = ttk.Combobox(top, textvariable=self.var, values=units.names, state="readonly", width=22)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.show())
        ttk.Button(top, text="▶", width=3, command=lambda: self.step(1)).pack(side="left")
        ttk.Label(top, style="Hint.TLabel", text="← / → keys: previous / next unit").pack(side="left", padx=12)
        self.fig = Figure(figsize=(11, 8.5))
        self.view = FigureView(self, self.fig, height=760, title="unit", allow_popout=False, readable=False)
        self.view.pack(fill="both", expand=True)
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Right>", lambda e: self.step(1))
        self.show()

    def step(self, d):
        i = (self.units.names.index(self.var.get()) + d) % len(self.units.names)
        self.var.set(self.units.names[i])
        self.show()

    def show(self):
        sp.plot_unit_summary(self.fig, self.units, self.var.get(), self.segments)
        self.view.title_text = f"unit_{self.var.get()}"
        self.view.draw_idle()


class ExportDialog(tk.Toplevel):

    def __init__(self, master, title, folder, show_spikes=False, spikes_text="Include every spike (long table)"):
        super().__init__(master)
        self.title(title)
        self.resizable(False, False)
        self.transient(master)
        self.result = None
        self.folder_var = tk.StringVar(value=str(folder))
        self.fig_var = tk.StringVar(value=list(ex.FIGURE_LEVELS)[2])
        self.pdf_var = tk.BooleanVar(value=False)
        self.spk_var = tk.BooleanVar(value=True)
        f = ttk.Frame(self, padding=20)
        f.pack(fill="both", expand=True)
        ttk.Label(f, justify="left", wraplength=520, style="Hint.TLabel", text=(
            "A NEW FOLDER is created inside the folder you choose. It contains an Excel file with every result "
            "(one sheet per table, plain-language headers, a READ ME sheet), the images, and the raw CSV files.")
                  ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Label(f, text="Save inside").grid(row=1, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.folder_var, width=52).grid(row=1, column=1, padx=6)
        ttk.Button(f, text="Browse…", command=self.browse).grid(row=1, column=2)
        ttk.Label(f, text="Images").grid(row=2, column=0, sticky="w", pady=6)
        ttk.Combobox(f, textvariable=self.fig_var, values=list(ex.FIGURE_LEVELS), state="readonly", width=50).grid(
            row=2, column=1, padx=6, sticky="w")
        ttk.Checkbutton(f, text="Also save each image as PDF (vector, editable in Illustrator / Inkscape)",
                        variable=self.pdf_var).grid(row=3, column=1, sticky="w", padx=6)
        if show_spikes:
            ttk.Checkbutton(f, text=spikes_text, variable=self.spk_var).grid(row=4, column=1, sticky="w", padx=6)
        b = ttk.Frame(f)
        b.grid(row=5, column=0, columnspan=3, pady=(12, 0), sticky="e")
        ttk.Button(b, text="Export", command=self.ok, style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="left")
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()
        self.wait_visibility()
        self.focus_set()

    def browse(self):
        d = filedialog.askdirectory(parent=self, title="Folder to save inside")
        if d:
            self.folder_var.set(d)

    def ok(self):
        folder = self.folder_var.get().strip()
        if not folder:
            messagebox.showerror("Export", "Choose a folder.", parent=self)
            return
        self.result = dict(folder=folder, figures=ex.FIGURE_LEVELS[self.fig_var.get()], pdf=self.pdf_var.get(),
                           spikes=self.spk_var.get())
        self.destroy()


def open_folder(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


class Suite(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("ephys toolkit · Analysis suite")
        ui.apply(self)
        ui.fit_window(self, 1480, 940)
        self.minsize(1000, 640)

        self.method_var = tk.StringVar(value="mua")
        self.plot_h = 620
        self.fig_widgets: list = []
        self.q: queue.Queue = queue.Queue()
        self.mouse_dir: Path | None = None
        self.det = None
        self.wave = None
        self.su_sets: dict = {}
        self.units = None
        self.results: dict = {}
        self.pethes: dict = {}
        self.last_windows = None
        self.scorer_labels: list[str] = []
        self.action_buttons: list[ttk.Button] = []
        self._export_dir = None
        self.big_var = tk.BooleanVar(value=True)
        self.slots: list = []
        self.lfp_results: list = []
        self.lfp_summary = None
        self.pl_result = None

        self.shell = ui.Shell(self, "ephys toolkit", "Analysis suite")
        self._build_top()
        self.log_panel = self.shell.log
        self._build_notebook()
        self.after(100, self._poll)
        self.bind_all("<MouseWheel>", self._on_wheel)
        self.bind_all("<Control-plus>", lambda e: self.ui_zoom(1))
        self.bind_all("<Control-equal>", lambda e: self.ui_zoom(1))
        self.bind_all("<Control-minus>", lambda e: self.ui_zoom(-1))

    def _on_wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        if e.state & 0x4:
            self.ui_zoom(1 if e.delta > 0 else -1)
            return
        if getattr(w, "_is_fig", False) or isinstance(w, (tk.Text, tk.Listbox, ttk.Treeview, ttk.Combobox)):
            return
        while w is not None and not isinstance(w, ScrollFrame):
            w = w.master
        if w is not None:
            step = -int(e.delta / 120) or (-1 if e.delta > 0 else 1)
            (w.canvas.xview_scroll if e.state & 0x1 else w.canvas.yview_scroll)(step, "units")

    def ui_zoom(self, d):
        ui.zoom_fonts(self, d)

    def set_plot_height(self):
        self.plot_h = int(self.getf(self.plot_h_var, "Plot height"))
        for w in self.fig_widgets:
            w.configure(height=self.plot_h)

    def _set_block(self):
        try:
            core.DEFAULT_BLOCK_S = max(float(self.win_block_var.get().replace(",", ".") or 0), 0.0)
        except ValueError:
            pass

    def _new_tab(self, nb, text):
        sf = ScrollFrame(nb)
        sf.inner.configure(padding=(24, 18, 24, 18))
        nb.add(sf, text=text)
        num, _ = nb.split(text)
        ui.page_header(sf.inner, f"{num}  ·  {nb.title(text)}" if num else nb.title(text), nb.subtitle(text))
        return sf.inner

    @property
    def method(self) -> str:
        return self.method_var.get()

    @property
    def result(self):
        return self.results.get(self.method)

    @property
    def peth(self):
        return self.pethes.get(self.method)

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
        print(msg, flush=True)
        self.log_panel.append(msg)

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
                        messagebox.showerror("Error", "\n".join(err.strip().splitlines()[-3:]) +
                                             "\n\n(full traceback in the Log at the bottom)")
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
    def getf(var: tk.StringVar, name: str, allow_empty=False):
        s = var.get().strip().replace(",", ".")
        if s == "" and allow_empty:
            return None
        try:
            return float(s)
        except ValueError:
            raise ValueError(f"'{name}' must be a number.") from None

    def _button(self, parent, text, cmd, action=False, primary=None):
        if primary is None:
            primary = action and text.startswith(PRIMARY_PREFIXES)
        b = ttk.Button(parent, text=text, command=self.guard(cmd), style="Accent.TButton" if primary else "TButton")
        if action:
            self.action_buttons.append(b)
        return b

    def _entry(self, parent, label, var, row, col=0, width=9):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=4, pady=3)
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=col + 1, sticky="w", padx=4)

    def _combo(self, parent, var, values, row, col, width=24, cmd=None):
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
        cb.grid(row=row, column=col, padx=4, pady=3, sticky="w")
        if cmd:
            cb.bind("<<ComboboxSelected>>", lambda e: self.guard(cmd)())
        return cb

    @staticmethod
    def _table(parent, columns, height, widths=None):
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=height)
        for c in columns:
            tree.heading(c, text=c)
            tree.column(c, width=(widths or {}).get(c, 95), anchor="center")
        return tree

    def _build_top(self):
        top = self.shell.topbar
        top.columnconfigure(1, weight=1)
        self.mouse_var = tk.StringVar()
        ttk.Label(top, text="Mouse", style="Hint.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ent = ttk.Entry(top, textvariable=self.mouse_var)
        ent.grid(row=0, column=1, sticky="we")
        ent.bind("<Return>", lambda e: self.guard(self.load_mouse)())
        self._button(top, "Browse…", self.browse_mouse).grid(row=0, column=2, padx=(8, 4))
        self._button(top, "Load mouse", self.load_mouse, primary=True).grid(row=0, column=3, padx=4)
        ttk.Separator(top, orient="vertical").grid(row=0, column=4, sticky="ns", padx=14)
        ttk.Label(top, text="Spikes", style="Hint.TLabel").grid(row=0, column=5, padx=(0, 8))
        ui.segmented(top, self.method_var, {"mua": "Multiunit", "su": "Single units"},
                     command=self.guard(self.on_method_change)).grid(row=0, column=6)
        self.plot_h_var = tk.StringVar(value=str(self.plot_h))
        mb = ttk.Menubutton(top, text="Display")
        menu = tk.Menu(mb, tearoff=False)
        menu.add_command(label="Larger text", accelerator="Ctrl +", command=lambda: self.ui_zoom(1))
        menu.add_command(label="Smaller text", accelerator="Ctrl −", command=lambda: self.ui_zoom(-1))
        menu.add_separator()
        menu.add_checkbutton(label="Plots in a separate large window", variable=self.big_var,
                             command=self.guard(self._apply_plot_mode))
        hm = tk.Menu(menu, tearoff=False)
        for h in ("400", "500", "620", "800", "1000", "1300"):
            hm.add_radiobutton(label=f"{h} px", value=h, variable=self.plot_h_var, command=self.guard(self.set_plot_height))
        menu.add_cascade(label="Plot height in the page", menu=hm)
        mb["menu"] = menu
        mb.grid(row=0, column=7, padx=(14, 0))
        self.mouse_status = tk.StringVar(value="No mouse loaded: choose a mouse folder (with processed/, LED_info.csv "
                                               "and the exploration segments csv)")
        ttk.Label(top, textvariable=self.mouse_status, style="Status.TLabel").grid(row=1, column=1, columnspan=5, sticky="w",
                                                                                  pady=(6, 0))
        self.pbar = ttk.Progressbar(top, mode="indeterminate", length=160, style="Idle.Horizontal.TProgressbar")
        self.pbar.grid(row=1, column=6, columnspan=2, sticky="e", pady=(6, 0))

    def _build_notebook(self):
        self.nb = ui.SideNav(self.shell.body, self.shell.nav, NAV_SECTIONS, NAV_LABELS, NAV_SUBTITLES)
        self.nb.pack(fill="both", expand=True)
        self.shell.footer_text("Ctrl+PgUp / PgDn: previous / next page\nCtrl + wheel: text size")
        self._build_data_tab()
        self._build_detect_tab()
        self._build_analysis_tab()
        self._build_results_tab()
        self._build_lfp_tab()
        self._build_pl_tab()
        self._build_extra_tabs()

    def _build_data_tab(self):
        tab = self._new_tab(self.nb, "1. Data & sync")
        sync = ttk.LabelFrame(tab, text="Synchronisation behaviour ↔ spike band")
        sync.pack(fill="x", padx=8, pady=8)
        self.fps_var = tk.StringVar(value=str(core.DEFAULT_BEHAVIOR_FPS))
        self.led_frame_var = tk.StringVar()
        self._entry(sync, "Behaviour video fps", self.fps_var, 0, 0)
        self._entry(sync, "LED frame in video", self.led_frame_var, 0, 2)
        ttk.Label(sync, style="Hint.TLabel", text="(read from LED_info.csv; you can overwrite it)").grid(
            row=0, column=4, sticky="w", padx=8)
        ttk.Label(sync, justify="left", style="Hint.TLabel", wraplength=1150, text=(
            "The saved spike band starts at the LED onset (t = 0), like the LFP. Behaviour frames are converted "
            "with t = (frame − LED frame) / fps, then to samples at the spike-band sampling rate. With several LED events "
            "(one row per event in LED_info.csv, events saved by the preprocessing) the video clock is fitted to the "
            "recording clock, which corrects drift; video_timestamps.csv (frame, time_s) corrects irregular frame intervals.")
                  ).grid(row=1, column=0, columnspan=6, sticky="w", padx=4, pady=4)
        self.info_var = tk.StringVar(value="No mouse loaded.")
        box = ttk.LabelFrame(tab, text="Recording and sync check")
        box.pack(fill="both", expand=True, padx=8, pady=8)
        ttk.Label(box, textvariable=self.info_var, justify="left", anchor="nw").pack(fill="both", padx=8, pady=8)

    def _build_detect_tab(self):
        tab = self._new_tab(self.nb, "2. Detection / sorting")
        self.mua_frame, self.su_frame = ttk.Frame(tab), ttk.Frame(tab)
        self._build_mua_frame(self.mua_frame)
        self._build_su_frame(self.su_frame)
        self.mua_frame.pack(fill="both", expand=True)

    def _build_mua_frame(self, tab):

        ttk.Label(tab, style="Note.TLabel", justify="left", wraplength=1200, text=(
            "Multiunit events are detected ONCE on the ENTIRE recording, with a fixed threshold per channel "
            "(k × noise sigma of the whole recording). Epochs are applied afterwards on page 3, only to count the "
            "stored events — so the choice of epochs cannot bias which events exist.")).pack(
            anchor="w", padx=10, pady=(8, 2))

        pf = ttk.LabelFrame(tab, text="Detection parameters")
        pf.pack(fill="x", padx=8, pady=4)
        self.thr_var = tk.StringVar(value=str(sa.DEFAULT_THRESHOLD_SD))
        self.pol_var = tk.StringVar(value=sa.DEFAULT_POLARITY)
        self.dead_var = tk.StringVar(value=str(sa.DEFAULT_DEAD_MS))
        self.block_var = tk.StringVar(value=str(sa.DEFAULT_BLOCK_S))
        self.art_on_var = tk.BooleanVar(value=True)
        self.art_frac_var = tk.StringVar(value=str(sa.DEFAULT_ART_FRAC))
        self.art_min_var = tk.StringVar(value=str(sa.DEFAULT_ART_MIN_CH))
        self.art_win_var = tk.StringVar(value=str(sa.DEFAULT_ART_WINDOW_MS))
        self.save_det_var = tk.BooleanVar(value=True)
        self._entry(pf, "Threshold (× sigma)", self.thr_var, 0, 0, width=6)
        ttk.Label(pf, text="Polarity").grid(row=0, column=2, padx=4)
        self._combo(pf, self.pol_var, POLARITIES, 0, 3, width=10)
        self._entry(pf, "Dead time (ms)", self.dead_var, 0, 4, width=6)
        self._entry(pf, "Block (s)", self.block_var, 0, 6, width=6)
        ttk.Checkbutton(pf, text="Reject artifacts: events on ≥", variable=self.art_on_var).grid(
            row=1, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Entry(pf, textvariable=self.art_frac_var, width=6).grid(row=1, column=2, sticky="e")
        ttk.Label(pf, text="of channels (and ≥").grid(row=1, column=3, sticky="w")
        ttk.Entry(pf, textvariable=self.art_min_var, width=4).grid(row=1, column=4, sticky="w")
        ttk.Label(pf, text="channels) within (ms)").grid(row=1, column=5, sticky="w")
        ttk.Entry(pf, textvariable=self.art_win_var, width=6).grid(row=1, column=6, sticky="w")
        ttk.Checkbutton(pf, text="Save to <mouse>/processed/mua", variable=self.save_det_var).grid(
            row=2, column=0, columnspan=3, sticky="w", padx=4, pady=3)
        ttk.Label(pf, style="Hint.TLabel", text="Artifact rule: must exceed what two tetrodes can reach by chance "
                                              "(8 wires).").grid(row=2, column=3, columnspan=4, sticky="w")

        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=4)
        self._button(run, "Detect multiunits on the ENTIRE recording", self.run_detection, action=True).pack(side="left")
        self._button(run, "Load saved detection", self.load_saved_detection, action=True).pack(side="left", padx=8)

        qc = ttk.Frame(tab)
        qc.pack(fill="x", padx=8, pady=(6, 0))
        self.qc_view_var = tk.StringVar(value=QC_VIEWS[0])
        ttk.Label(qc, text="QC view").grid(row=0, column=0, padx=4)
        self._combo(qc, self.qc_view_var, QC_VIEWS, 0, 1, width=38, cmd=self.plot_qc)
        self._button(qc, "Plot", self.plot_qc).grid(row=0, column=2, padx=4)
        self._button(qc, "Extract waveforms", self.extract_waveforms, action=True).grid(row=0, column=3, padx=4)

        self.qc_fig = Figure(figsize=(10, 6))
        self.qc_canvas = self._embed(tab, self.qc_fig)

        cols = ("channel", "region", "sigma_uV", "threshold_uV", "rate_hz", "n_events", "n_artifact", "flag")
        self.ch_tree = self._table(tab, cols, 5, {"flag": 260})
        self.ch_tree.pack(fill="x", padx=6, pady=(0, 6))

    def _build_su_frame(self, tab):
        self.su_nb = ttk.Notebook(tab)
        self.su_nb.pack(fill="both", expand=True)
        setup = ttk.Frame(self.su_nb)
        self.su_nb.add(setup, text="Setup & run")
        qc = ttk.Frame(self.su_nb)
        self.su_nb.add(qc, text="Unit QC & curation")

        ttk.Label(setup, style="Note.TLabel", justify="left", wraplength=1250, text=(
            "Single units are sorted on ONE region at a time (whitening, the N best wires of that region, "
            "MountainSort5, merge of duplicates) on the ENTIRE recording. All units are kept with a pass / fail "
            "flag: change the thresholds and click 'Apply thresholds' without re-sorting. Epochs are applied "
            "afterwards on page 3, only to count the stored spikes.")).pack(anchor="w", padx=10, pady=(8, 2))

        self.su_region_var = tk.StringVar()
        self.su_chan_var, self.su_nch_var = tk.StringVar(), tk.StringVar(value=str(ss.DEFAULT_N_CHANNELS))
        self.su_whiten_var = tk.BooleanVar(value=True)
        self.su_pos_var = tk.StringVar(value="; ".join(f"{x},{y}" for x, y in ss.DEFAULT_POSITIONS))
        cf = ttk.LabelFrame(setup, text="Channels to sort")
        cf.pack(fill="x", padx=8, pady=4)
        ttk.Label(cf, text="Region").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        self.su_region_cb = self._combo(cf, self.su_region_var, [], 0, 1, width=10)
        self._entry(cf, "Number of wires", self.su_nch_var, 0, 2, width=5)
        ttk.Label(cf, text="Wires (empty = the N with the largest spikes)").grid(row=1, column=0, sticky="w", padx=4)
        ttk.Entry(cf, textvariable=self.su_chan_var, width=44).grid(row=1, column=1, columnspan=3, sticky="we", padx=4)
        ttk.Checkbutton(cf, text="Whiten before sorting", variable=self.su_whiten_var).grid(
            row=0, column=4, padx=12, sticky="w")
        ttk.Label(cf, text="Wire positions (µm)").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(cf, textvariable=self.su_pos_var, width=44).grid(row=2, column=1, columnspan=3, sticky="we", padx=4)
        ttk.Label(cf, style="Hint.TLabel", text="x,y of every wire in the order of the sorted wires; a tetrode = "
                                              "20 µm square").grid(row=2, column=4, sticky="w", padx=8)

        self.su_scheme_var, self.su_thr_var = tk.StringVar(value="2"), tk.StringVar(value="4.6")
        self.su_sign_var, self.su_npca_var = tk.StringVar(value="negative"), tk.StringVar(value="8")
        self.su_adv_var, self.su_merge_var = tk.StringVar(), tk.BooleanVar(value=True)
        mf = ttk.LabelFrame(setup, text="MountainSort5")
        mf.pack(fill="x", padx=8, pady=4)
        ttk.Label(mf, text="Scheme").grid(row=0, column=0, padx=4, pady=3)
        self._combo(mf, self.su_scheme_var, ["1", "2", "3"], 0, 1, width=4)
        self._entry(mf, "Detect threshold", self.su_thr_var, 0, 2, width=6)
        ttk.Label(mf, text="Polarity").grid(row=0, column=4, padx=4)
        self._combo(mf, self.su_sign_var, POLARITIES, 0, 5, width=10)
        self._entry(mf, "PCs per wire", self.su_npca_var, 0, 6, width=4)
        ttk.Checkbutton(mf, text="Merge likely duplicates (template similarity + correlograms)",
                        variable=self.su_merge_var).grid(row=1, column=0, columnspan=5, sticky="w", padx=4, pady=3)
        ttk.Label(mf, text="Other parameters (JSON)").grid(row=2, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Entry(mf, textvariable=self.su_adv_var, width=70).grid(row=2, column=2, columnspan=5, sticky="we", padx=4)
        ttk.Label(mf, style="Hint.TLabel", text='e.g. {"snippet_T1": 20, "scheme2_detect_channel_radius": 30}').grid(
            row=3, column=2, columnspan=5, sticky="w", padx=4)

        self.snr_var, self.isi_var = tk.StringVar(value="3.0"), tk.StringVar(value="0.01")
        self.pres_var, self.ampc_var = tk.StringVar(value="0.9"), tk.StringVar(value="0.2")
        self.fsw_var, self.fsr_var = tk.StringVar(value="0.3"), tk.StringVar(value="10")
        tf = ttk.LabelFrame(setup, text="Curation (applied instantly to the stored metrics)")
        tf.pack(fill="x", padx=8, pady=4)
        self._entry(tf, "SNR >", self.snr_var, 0, 0, width=6)
        self._entry(tf, "ISI < 1.5 ms (fraction of spikes) <", self.isi_var, 0, 2, width=6)
        self._entry(tf, "Presence ratio >", self.pres_var, 0, 4, width=6)
        self._entry(tf, "Amplitude cutoff <", self.ampc_var, 0, 6, width=6)
        self._entry(tf, "FS: width (ms) <", self.fsw_var, 1, 0, width=6)
        self._entry(tf, "and rate (Hz) >", self.fsr_var, 1, 2, width=6)
        ttk.Label(tf, style="Hint.TLabel", text="FS = fast-spiking (narrow and fast), everything else RS").grid(
            row=1, column=4, columnspan=4, sticky="w", padx=8)
        self._button(tf, "Apply thresholds", self.apply_thresholds).grid(row=0, column=8, padx=12)

        self.phy_excl_var = tk.StringVar(value="noise")
        run = ttk.Frame(setup)
        run.pack(fill="x", padx=8, pady=8)
        self._button(run, "Run spike sorting", self.run_sorting, action=True).pack(side="left")
        self._button(run, "Load saved sorting", self.load_saved_sorting, action=True).pack(side="left", padx=8)
        ttk.Label(run, text="   Manual curation:").pack(side="left")
        self._button(run, "Export passed units to Phy…", self.export_phy, action=True).pack(side="left", padx=4)
        ttk.Label(run, text="then drop Phy groups").pack(side="left", padx=(8, 2))
        ttk.Combobox(run, textvariable=self.phy_excl_var, values=list(PHY_EXCLUDE), state="readonly",
                     width=12).pack(side="left")
        self._button(run, "Import from Phy", self.import_phy, action=True).pack(side="left", padx=4)

        self.su_view_var, self.su_unit_var = tk.StringVar(value=SU_QC_VIEWS[0]), tk.StringVar()
        bar = ttk.Frame(qc)
        bar.pack(fill="x", padx=6, pady=(6, 0))
        ttk.Label(bar, text="Region").grid(row=0, column=0, padx=4)
        self.su_region_cb2 = self._combo(bar, self.su_region_var, [], 0, 1, width=8, cmd=self._region_changed)
        ttk.Label(bar, text="View").grid(row=0, column=2, padx=4)
        self._combo(bar, self.su_view_var, SU_QC_VIEWS, 0, 3, width=40, cmd=self.plot_su_qc)
        ttk.Label(bar, text="Unit").grid(row=0, column=4, padx=4)
        self.su_unit_cb = self._combo(bar, self.su_unit_var, [], 0, 5, width=12, cmd=self._unit_changed)
        self._button(bar, "◀", lambda: self._step_unit(-1)).grid(row=0, column=6)
        self._button(bar, "▶", lambda: self._step_unit(1)).grid(row=0, column=7)
        self._button(bar, "Plot", self.plot_su_qc).grid(row=0, column=8, padx=6)
        self._button(bar, "Unit browser…", self.open_qc_browser).grid(row=0, column=9, padx=4)
        self._button(bar, "PDF report…", self.report_pdf, action=True).grid(row=0, column=10, padx=4)

        self.su_fig = Figure(figsize=(10, 6))
        self.su_canvas = self._embed(qc, self.su_fig)
        cols = ("unit", "channel", "n_spikes", "rate_hz", "snr", "isi_%", "presence", "amp_cutoff", "width_ms",
                "type", "passed", "fail")
        self.su_tree = self._table(qc, cols, 6, {"fail": 170, "unit": 90})
        self.su_tree.pack(fill="x", padx=6, pady=(0, 6))
        self.su_tree.bind("<Double-1>", lambda e: self.guard(self._tree_pick)())

    def _build_analysis_tab(self):
        tab = self._new_tab(self.nb, "3. Analysis")

        mode = ttk.LabelFrame(tab, text="What to analyse (counts the events already detected on the entire recording)")
        mode.pack(fill="x", padx=8, pady=(8, 4))
        self.mode_var = tk.StringVar(value="whole")
        for i, (key, text) in enumerate(MODES.items()):
            ttk.Radiobutton(mode, text=text, value=key, variable=self.mode_var).grid(
                row=0, column=i, padx=12, pady=4, sticky="w")

        iv = ttk.LabelFrame(tab, text="Time interval (used when 'Time interval' is selected)")
        iv.pack(fill="x", padx=8, pady=4)
        self.iv_start_var, self.iv_end_var = tk.StringVar(value="0"), tk.StringVar()
        self.iv_ref_var = tk.StringVar(value=list(TIME_REFS)[0])
        self._entry(iv, "Start (s)", self.iv_start_var, 0, 0, width=8)
        self._entry(iv, "End (s, empty = to the end)", self.iv_end_var, 0, 2, width=8)
        self._combo(iv, self.iv_ref_var, list(TIME_REFS), 0, 4, width=28)
        self.win_block_var = tk.StringVar(value="0")
        self._entry(iv, "Block length (s)", self.win_block_var, 1, 0, width=8)
        ttk.Label(iv, style="Hint.TLabel", text="'Entire recording' and 'Time interval' are cut into blocks of this length so that means "
                  "have a SEM and single dots (0 = one single window, no SEM).").grid(row=1, column=2, columnspan=6, sticky="w", padx=4)
        self.win_block_var.trace_add("write", lambda *a: self._set_block())
        self._set_block()

        ep = ttk.LabelFrame(tab, text="Behaviour epochs (used when 'Behaviour epochs' is selected)")
        ep.pack(fill="x", padx=8, pady=4)
        self.scorer_var = tk.StringVar()
        ttk.Label(ep, text="Scorer csv").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(ep, textvariable=self.scorer_var, width=70).grid(row=0, column=1, columnspan=3, sticky="we", padx=4)
        self._button(ep, "Browse…", self.browse_scorer).grid(row=0, column=4, padx=4)
        self._button(ep, "Load labels", self.load_scorer).grid(row=0, column=5, padx=4)
        ttk.Label(ep, text="Labels to analyse").grid(row=1, column=0, sticky="nw", padx=4, pady=3)
        self.labels_lb = tk.Listbox(ep, selectmode="multiple", exportselection=False, height=5, width=28)
        self.labels_lb.grid(row=1, column=1, rowspan=3, sticky="w", padx=4)
        self.epoch_type_var = tk.StringVar(value=list(EPOCH_TYPES)[0])
        self.window_var = tk.StringVar(value=str(core.DEFAULT_WINDOW_S))
        self.min_win_var = tk.StringVar(value=str(sa.DEFAULT_MIN_WINDOW_S))
        ttk.Label(ep, text="Epoch").grid(row=1, column=2, sticky="e", padx=4)
        self._combo(ep, self.epoch_type_var, list(EPOCH_TYPES), 1, 3, width=60)
        ttk.Label(ep, text="Window length (s)  [fixed length]").grid(row=2, column=2, sticky="e", padx=4)
        ttk.Entry(ep, textvariable=self.window_var, width=8).grid(row=2, column=3, sticky="w", padx=4)
        ttk.Label(ep, text="Shortest usable epoch (s)").grid(row=3, column=2, sticky="e", padx=4)
        ttk.Entry(ep, textvariable=self.min_win_var, width=8).grid(row=3, column=3, sticky="w", padx=4)
        self._button(ep, "Preview epochs", self.preview_epochs).grid(row=4, column=2, padx=4, pady=4, sticky="e")
        self._button(ep, "Save windows CSV…", self.save_windows).grid(row=4, column=3, padx=4, pady=4, sticky="w")

        gcont = ttk.Frame(tab)
        gcont.pack(fill="x")
        gf = self.gf_mua = ttk.LabelFrame(gcont, text="Channels and groups")
        gf.pack(fill="x", padx=8, pady=4)
        self.excl_var = tk.StringVar()
        self.custom_var = tk.StringVar()
        self.merge_var = tk.StringVar(value=str(sa.DEFAULT_MERGE_MS))
        ttk.Label(gf, text="Exclude channels").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(gf, textvariable=self.excl_var, width=40).grid(row=0, column=1, sticky="w", padx=4)
        self._button(gf, "Fill from QC flags", self.fill_excluded).grid(row=0, column=2, padx=4)
        ttk.Label(gf, style="Hint.TLabel", text="e.g. CH6, CH12 — removed from every group (noisy / dead wires)").grid(
            row=0, column=3, sticky="w", padx=8)
        ttk.Label(gf, text="Custom groups").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(gf, textvariable=self.custom_var, width=70).grid(row=1, column=1, columnspan=2, sticky="we", padx=4)
        ttk.Label(gf, style="Hint.TLabel", text="e.g. TT1=CH1,CH2,CH3,CH4; TT2=CH5,CH6,CH7,CH8  (tetrodes)").grid(
            row=1, column=3, sticky="w", padx=8)
        self._entry(gf, "Merge events of a group within (ms)", self.merge_var, 2, 0, width=6)
        ttk.Label(gf, style="Hint.TLabel", text="Every channel, every region (from the metadata) and your custom groups "
                                              "are analysed. A spike seen by several wires of a group counts once."
                  ).grid(row=2, column=3, sticky="w", padx=8)

        gs = self.gf_su = ttk.LabelFrame(gcont, text="Units and groups")
        self.excl_units_var, self.celltype_var = tk.StringVar(), tk.BooleanVar(value=False)
        ttk.Label(gs, text="Exclude units").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(gs, textvariable=self.excl_units_var, width=40).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(gs, style="Hint.TLabel", text="e.g. unit names from the table of page 2").grid(row=0, column=2, sticky="w", padx=8)
        ttk.Checkbutton(gs, text="Pooled cell-type groups (FS / RS of each region)",
                        variable=self.celltype_var).grid(row=1, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Label(gs, style="Hint.TLabel", justify="left", text=(
            "Only the units that PASSED the curation (page 2) are analysed: every unit, every region and the "
            "FS / RS pools are groups.")).grid(row=2, column=0, columnspan=4, sticky="w", padx=4, pady=3)

        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=10)
        self._button(run, "Run analysis", self.run_analysis, action=True).pack(side="left")

    def _build_results_tab(self):
        tab = self._new_tab(self.nb, "4. Results")
        self.view_var = tk.StringVar(value=RESULT_VIEWS["mua"][0])
        self.show_var = tk.StringVar(value=list(SHOW)[0])
        self.gset_var = tk.StringVar(value=GROUP_SETS["mua"][0][0])
        self.align_var = tk.StringVar(value="start")
        self.pre_var, self.post_var, self.bin_var = tk.StringVar(value="5"), tk.StringVar(value="5"), tk.StringVar(value="0.25")
        self.smooth_var = tk.StringVar(value="1")
        self.tc_bin_var = tk.StringVar(value="10")
        self.hm_group_var, self.hm_label_var = tk.StringVar(), tk.StringVar(value="all")

        b1 = ttk.Frame(tab)
        b1.pack(fill="x", padx=6, pady=(6, 0))
        ttk.Label(b1, text="Plot").grid(row=0, column=0, padx=4)
        self.view_cb = self._combo(b1, self.view_var, RESULT_VIEWS["mua"], 0, 1, width=38, cmd=self.draw_results)
        ttk.Label(b1, text="Show").grid(row=0, column=2, padx=4)
        self._combo(b1, self.show_var, list(SHOW), 0, 3, width=28, cmd=self.draw_results)
        ttk.Label(b1, text="Groups").grid(row=0, column=4, padx=4)
        self.gset_cb = self._combo(b1, self.gset_var, [g for g, _ in GROUP_SETS["mua"]], 0, 5, width=28,
                                   cmd=self.draw_results)
        self._button(b1, "Draw", self.draw_results).grid(row=0, column=6, padx=8)
        self._button(b1, "Export dataset", self.export).grid(row=0, column=8, padx=8)
        self.browser_btn = self._button(b1, "Unit browser…", self.open_result_browser)
        self.browser_btn.grid(row=0, column=7, padx=4)
        self.browser_btn.grid_remove()

        b2 = ttk.Frame(tab)
        b2.pack(fill="x", padx=6)
        ttk.Label(b2, text="PETH align to").grid(row=0, column=0, padx=4)
        self._combo(b2, self.align_var, ["start", "end", "center"], 0, 1, width=8)
        self._entry(b2, "pre (s)", self.pre_var, 0, 2, width=5)
        self._entry(b2, "post (s)", self.post_var, 0, 4, width=5)
        self._entry(b2, "bin (s)", self.bin_var, 0, 6, width=5)
        self._entry(b2, "smooth (bins)", self.smooth_var, 0, 8, width=4)
        ttk.Label(b2, text="Group / unit").grid(row=1, column=0, padx=4)
        self.hm_group_cb = self._combo(b2, self.hm_group_var, [], 1, 1, width=12)
        ttk.Label(b2, text="label").grid(row=1, column=2, padx=4)
        self.hm_label_cb = self._combo(b2, self.hm_label_var, ["all"], 1, 3, width=14)
        self._entry(b2, "Time-course bin (s)", self.tc_bin_var, 1, 4, width=5)

        self.res_fig = Figure(figsize=(10, 6))
        self.res_canvas = self._embed(tab, self.res_fig)

        cols = ("label", "group", "kind", "n_windows", "rate_mean", "rate_sem", "fold_mean", "z_mean")
        self.sum_tree = self._table(tab, cols, 6)
        self.sum_tree.pack(fill="x", padx=6, pady=(0, 4))

        exf = ttk.Frame(tab)
        exf.pack(fill="x", padx=6, pady=(0, 6))
        self.out_var = tk.StringVar()
        ttk.Label(exf, text="Export to").grid(row=0, column=0, padx=4)
        ttk.Entry(exf, textvariable=self.out_var, width=70).grid(row=0, column=1, padx=4)
        self._button(exf, "Browse…", self.browse_out).grid(row=0, column=2, padx=4)
        self.spikes_out_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(exf, text="include every spike time", variable=self.spikes_out_var).grid(
            row=0, column=3, padx=8)
        self._button(exf, "Export dataset", self.export).grid(row=0, column=4, padx=4)

    def browse_mouse(self):
        d = filedialog.askdirectory(title="Select the mouse folder")
        if d:
            self.mouse_var.set(d)
            self.load_mouse()

    def _need_mouse(self):
        if self.mouse_dir is None:
            raise ValueError("Load a mouse first (top bar).")

    def _need_det(self):
        self._need_mouse()
        if self.det is None:
            raise ValueError("Detect (or load) the multiunits first: page 2.")

    def _need_src(self):
        self._need_mouse()
        if self.method == "mua":
            if self.det is None:
                raise ValueError("Detect (or load) the multiunits first: page 2.")
            return self.det
        if self.units is None:
            raise ValueError("Sort (or load) single units first (page 2); at least one unit must pass the criteria.")
        return self.units

    def load_mouse(self):
        self._load_mouse_spikes()
        self.lfp_results, self.lfp_summary, self.pl_result = [], None, None
        self._reset_extra()
        self.lfp_tree.delete(*self.lfp_tree.get_children())
        self.pl_tree.delete(*self.pl_tree.get_children())
        lfp_dir = core.find_processed_lfp(self.mouse_dir)
        if lfp_dir is None:
            self.lfp_info_var.set(f"No saved LFP found: expected {self.mouse_dir / 'processed' / 'lfp'}")
            return
        rec = core.load_recording(lfp_dir)
        fs, n = float(rec.get_sampling_frequency()), rec.get_num_frames(segment_index=core.SEGMENT)
        channels = [str(c) for c in rec.channel_ids]
        meta, _ = core.load_metadata(lfp_dir)
        regions = core.channel_regions(channels, meta)
        by = {}
        for c, r in regions.items():
            by.setdefault(r, []).append(c)
        self.lfp_info_var.set(f"LFP: {fs:.2f} Hz, {n / fs / 60:.2f} min | "
                              + " | ".join(f"{r}: {', '.join(cs)}" for r, cs in by.items()))
        sources = ", ".join(la.region_names(regions) or channels[:2])
        for var in (self.pl_lfp_var, self.cfc_lfp_var, self.spec_lfp):
            var.set(sources)
        self.traj_cvars["src"].set((la.region_names(regions) or channels[:1])[0])

    def _load_mouse_spikes(self):
        path = self.mouse_var.get().strip()
        if not path:
            raise ValueError("Select the mouse folder first.")
        self.mouse_dir = core.resolve_mouse_dir(Path(path).expanduser())
        self.mouse_var.set(str(self.mouse_dir))
        spike_dir = sa.find_processed_spike(self.mouse_dir)
        if spike_dir is None:
            raise FileNotFoundError(f"No spike recording found: expected {self.mouse_dir / 'processed' / 'spike'}")
        rec = core.load_recording(spike_dir)
        fs = float(rec.get_sampling_frequency())
        n = rec.get_num_frames(segment_index=sa.SEGMENT)
        channels = [str(c) for c in rec.channel_ids]
        meta, meta_file = core.load_metadata(spike_dir)
        regions = core.channel_regions(channels, meta)

        led_path = self.mouse_dir / "LED_info.csv"
        led_frame, led_fps = core.read_led_info(led_path) if led_path.exists() else (None, None)
        self.led_frame_var.set("" if led_frame is None else str(led_frame))
        if led_fps is not None:
            self.fps_var.set(f"{led_fps:g}")
            self.log(f"Video frame rate {led_fps:g} fps taken from LED_info.csv")
        fps = self.getf(self.fps_var, "fps")
        clock = core.load_video_clock(self.mouse_dir, fps, led_frame, meta, self.log) if led_frame is not None else None
        qc = core.sync_qc(meta, n / fs, led_frame, fps, clock=clock)

        by_region = {}
        for c, r in regions.items():
            by_region.setdefault(r, []).append(c)
        saved = sa.find_saved_detection(self.mouse_dir)
        saved_su = ss.find_saved_sorting(self.mouse_dir)
        reg_names = list(by_region)
        for cb in (self.su_region_cb, self.su_region_cb2):
            cb["values"] = reg_names
        pref = [r for r in reg_names if r != "other"] or reg_names
        self.su_region_var.set(pref[0] if pref else "")
        lines = [
            f"Mouse: {self.mouse_dir.name}",
            f"Spike band: {spike_dir}",
            f"Sampling rate: {fs:.2f} Hz | duration after LED: {n / fs / 60:.2f} min ({n / fs:.1f} s)",
            f"Channels ({len(channels)}): " + " | ".join(f"{r}: {', '.join(cs)}" for r, cs in by_region.items()),
            f"Preprocessing metadata: {meta_file if meta_file else 'NOT FOUND (all channels = other)'}",
            "",
            f"Ephys LED: channel {qc['ephys_sync_channel']}, at {qc['ephys_sync_start_time_s']} s of the raw recording",
            (f"Video LED: frame {led_frame} = {qc['behavior_sync_time_s']:.3f} s of the video"
             if led_frame is not None else "Video LED: LED_info.csv NOT FOUND"),
            "",
            (f"Video clock: {qc['video_sync_mode']}"
             + (f", camera {abs(qc.get('video_camera_drift_ppm', 0)):.0f} ppm "
                f"{'fast' if qc.get('video_camera_drift_ppm', 0) > 0 else 'slow'}, correction "
                f"{qc.get('video_sync_correction_at_last_event_ms', 0):+.0f} ms at the last event"
                if not clock.uniform else " (no drift correction: add LED events or frame timestamps)")
             if clock is not None else "Video clock: no LED frame"),
            *([f"⚠ {w}" for w in clock.warnings] if clock is not None else []),
            "",
            f"Saved multiunit detection: {saved if saved else 'none yet (page 2)'}",
            f"Saved single-unit sorting: {', '.join(p.name for p in saved_su) if saved_su else 'none yet (page 2)'}",
        ]
        if qc["flag_ephys_sync_suspect"]:
            lines.append("⚠ ephys sync time looks suspicious - verify manually")
        if qc["flag_behavior_sync_suspect"]:
            lines.append("⚠ behaviour sync frame looks suspicious - verify manually")
        self.info_var.set("\n".join(lines))
        self.mouse_status.set(f"{self.mouse_dir.name}  ·  {fs / 1000:.1f} kHz  ·  {n / fs / 60:.1f} min after the LED  ·  "
                              f"{len(channels)} channels  ·  " + ", ".join(r for r in by_region if r != "other"))
        self.log(f"Loaded {self.mouse_dir.name}")

        scorer = self.mouse_dir / "exploration_segments.csv"
        self.scorer_var.set(str(scorer) if scorer.exists() else "")
        self.scorer_labels, self.last_windows = [], None
        self.labels_lb.delete(0, "end")
        if scorer.exists():
            self.load_scorer()
        self.out_var.set(str(self.mouse_dir / ("mua_analysis" if self.method == "mua" else "su_analysis")))
        self.det = self.wave = self.units = None
        self.su_sets, self.results, self.pethes = {}, {}, {}
        self._fill_su_table(None)
        if saved:
            self.load_saved_detection()
        if saved_su:
            self.load_saved_sorting(quiet=True)

    def run_detection(self):
        self._need_mouse()
        kw = dict(
            threshold_sd=self.getf(self.thr_var, "Threshold"), polarity=self.pol_var.get(),
            dead_ms=self.getf(self.dead_var, "Dead time"), block_s=self.getf(self.block_var, "Block"),
            reject_artifacts=self.art_on_var.get(), art_frac=self.getf(self.art_frac_var, "Artifact fraction"),
            art_min_channels=int(self.getf(self.art_min_var, "Artifact min channels")),
            art_window_ms=self.getf(self.art_win_var, "Artifact window"), save=self.save_det_var.get())
        mouse_dir = self.mouse_dir
        self.log("=== Multiunit detection on the ENTIRE recording (this can take several minutes) ===")
        self.run_async(lambda: sa.run_detection(mouse_dir, log=self.log, **kw), self._detected)

    def load_saved_detection(self):
        self._need_mouse()
        self._detected(sa.load_detection(self.mouse_dir))
        self.log("Saved detection loaded.")

    def _detected(self, det):
        self.det, self.wave = det, None
        self.results.pop("mua", None)
        self.pethes.pop("mua", None)
        self.log(f"{det.mouse}: {int(det.good.sum()):,} events on {len(det.channels)} channels "
                 f"({int(det.artifact.sum()):,} artifacts), params: {det.params}")
        if self.method == "mua":
            self.sum_tree.delete(*self.sum_tree.get_children())
        self.ch_tree.delete(*self.ch_tree.get_children())
        for _, r in sa.channel_table(det).iterrows():
            self.ch_tree.insert("", "end", values=(
                r["channel"], r["region"], f"{r['sigma_uV']:.1f}", f"{r['threshold_uV']:.1f}",
                f"{r['rate_hz']:.2f}", r["n_events"], r["n_artifact"], r["flag"]))
        self.nb.select(1)
        self.qc_view_var.set(QC_VIEWS[0])
        self.plot_qc()

    def _qc_segments(self):
        return sa.segments_for_plot(self.last_windows) if self.last_windows is not None else None

    def plot_qc(self):
        self._need_det()
        view = self.qc_view_var.get()
        if view == QC_VIEWS[0]:
            sp.plot_noise_rate(self.qc_fig, self.det, self._qc_segments())
        elif view == QC_VIEWS[1]:
            groups = sa.build_groups(self.det.channels, self.det.regions)
            sp.plot_amplitude_isi(self.qc_fig, self.det, sa.group_event_times(self.det, groups), groups)
        else:
            if self.wave is None:
                raise ValueError("Click 'Extract waveforms' first (reads snippets from the spike band).")
            sp.plot_waveforms(self.qc_fig, self.wave, self.det)
        self.qc_canvas.draw_idle()

    def extract_waveforms(self):
        self._need_det()
        det, mouse_dir = self.det, self.mouse_dir

        def work():
            rec = core.load_recording(sa.find_processed_spike(mouse_dir))
            return sa.extract_waveforms(rec, det, log=self.log)

        def done(w):
            self.wave = w
            self.qc_view_var.set(QC_VIEWS[2])
            self.plot_qc()

        self.run_async(work, done)

    def fill_excluded(self):
        self._need_det()
        tab = sa.channel_table(self.det)
        flagged = tab[tab["flag"] != ""]["channel"].tolist()
        self.excl_var.set(", ".join(flagged))
        self.log(f"Channels with QC flags: {flagged or 'none'}")

    def browse_scorer(self):
        f = filedialog.askopenfilename(title="Scorer csv", filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if f:
            self.scorer_var.set(f)
            self.load_scorer()

    def load_scorer(self):
        path = self.scorer_var.get().strip()
        if not path:
            raise ValueError("Choose a scorer csv first.")
        df = core.read_scorer(path, self.getf(self.fps_var, "fps"))
        self.scorer_labels = sorted(df["label"].unique())
        self.labels_lb.delete(0, "end")
        for lab in self.scorer_labels:
            self.labels_lb.insert("end", lab)
        self.labels_lb.select_set(0, "end")
        self.log(f"Scorer: {len(df)} segments, labels: {df['label'].value_counts().to_dict()}")

    def _selected_labels(self):
        return [self.labels_lb.get(i) for i in self.labels_lb.curselection()]

    def _led_frame(self):
        v = self.led_frame_var.get().strip()
        return int(float(v)) if v else None

    def _epoch_kwargs(self):
        return dict(
            scorer_path=self.scorer_var.get().strip() or None, labels=self._selected_labels() or None,
            epoch_type=EPOCH_TYPES[self.epoch_type_var.get()],
            window_s=self.getf(self.window_var, "Window length"),
            fps=self.getf(self.fps_var, "fps"), led_frame=self._led_frame(),
            min_window_s=self.getf(self.min_win_var, "Shortest usable epoch"))

    def preview_epochs(self):
        src = self._need_src()
        if not self._selected_labels():
            raise ValueError("Select at least one label.")
        w, *_ = sa.build_windows(self.mouse_dir, src, mode="epochs", log=self.log, **self._epoch_kwargs())
        self.last_windows = w
        self.log("Epoch preview (segments per label and status):\n"
                 + w.groupby(["label", "status"]).size().unstack(fill_value=0).to_string())

    def save_windows(self):
        if self.last_windows is None:
            raise ValueError("Click 'Preview epochs' first.")
        f = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="analysis_windows.csv",
                                         filetypes=[("CSV", "*.csv")])
        if f:
            self.last_windows.to_csv(f, index=False)
            self.log(f"Windows saved to {f}")

    def collect(self) -> dict:
        self._need_src()
        mode = self.mode_var.get()
        kw = dict(
            mode=mode, interval=(self.getf(self.iv_start_var, "Start", True), self.getf(self.iv_end_var, "End", True)),
            time_ref=TIME_REFS[self.iv_ref_var.get()], **self._epoch_kwargs())
        if mode == "epochs" and not kw["labels"]:
            raise ValueError("Select at least one label (page 3).")
        if self.method == "mua":
            excl = [c.strip() for c in self.excl_var.get().replace(";", ",").split(",") if c.strip()]
            kw.update(merge_ms=self.getf(self.merge_var, "Merge window"),
                      custom_groups=sa.parse_custom_groups(self.custom_var.get(), self.det.channels) or None,
                      exclude_channels=excl)
        else:
            excl = [c.strip() for c in self.excl_units_var.get().replace(";", ",").split(",") if c.strip()]
            kw.update(exclude_units=excl, celltype_groups=self.celltype_var.get())
        return kw

    def run_analysis(self):
        src, method = self._need_src(), self.method
        kw, mouse_dir = self.collect(), self.mouse_dir
        fn = sa.analyze_mua if method == "mua" else ss.analyze_units
        self.log(f"=== Analysis: {src.mouse} ({METHODS[method]}, {kw['mode']}) ===")
        self.run_async(lambda: fn(mouse_dir, src, log=self.log, **kw), lambda res: self._show_results(res, method))

    def _fill_result_controls(self, result):
        labels = sorted(result.rates["label"].unique())
        self.hm_label_cb["values"] = ["all"] + labels
        if self.hm_label_var.get() not in ["all"] + labels:
            self.hm_label_var.set("all")
        names = list(result.groups)
        self.hm_group_cb["values"] = names
        if self.hm_group_var.get() not in names:
            kind_pref = ("unit",) if self.method == "su" else ("region", "custom")
            pick = [g for g, v in result.groups.items() if v["kind"] in kind_pref]
            self.hm_group_var.set(pick[0] if pick else names[0])
        summ = sa.summarize(result)
        self.sum_tree.delete(*self.sum_tree.get_children())
        for _, r in summ.iterrows():
            self.sum_tree.insert("", "end", values=(
                r["label"], r["group"], r["kind"], int(r["n_windows"]), f"{r['rate_mean']:.3f}",
                "" if np.isnan(r["rate_sem"]) else f"{r['rate_sem']:.3f}", f"{r['fold_mean']:.3f}",
                "" if np.isnan(r["z_mean"]) else f"{r['z_mean']:.2f}"))

    def _show_results(self, result, method):
        self.results[method] = result
        self.pethes.pop(method, None)
        if result.params["mode"] == "epochs":
            self.last_windows = result.windows
        if method != self.method:
            self.log(f"Analysis finished ({METHODS[method]}): switch the method in the top bar to see it.")
            return
        self.hm_label_var.set("all")
        self.hm_group_var.set("")
        self._fill_result_controls(result)
        self.log("=== Done ===")
        self.nb.select(3)
        self.draw_results()

    def _kinds(self):
        for label, kinds in GROUP_SETS[self.method]:
            if label == self.gset_var.get():
                return kinds
        return GROUP_SETS[self.method][0][1]

    def _group_names(self):
        g, kinds = self.result.groups, self._kinds()
        names = [k for k, v in g.items() if kinds is None or v["kind"] in kinds]
        return names or list(g)

    def _get_peth(self):
        w = self.result.windows
        key = (self.align_var.get(), self.getf(self.pre_var, "pre"), self.getf(self.post_var, "post"),
               self.getf(self.bin_var, "bin"), self.result.params["merge_ms"])
        pe = self.pethes.get(self.method)
        if pe is None or getattr(pe, "_key", None) != key:
            pe = sa.compute_peth(self.result.det, self.result.groups, w, align=key[0], pre_s=key[1],
                                 post_s=key[2], bin_s=key[3], merge_ms=key[4])
            pe._key = key
            self.pethes[self.method] = pe
        return pe

    def draw_results(self):
        if self.result is None:
            return
        res, view, fig = self.result, self.view_var.get(), self.res_fig
        if view not in RESULT_VIEWS[self.method]:
            view = RESULT_VIEWS[self.method][0]
            self.view_var.set(view)
        if res.params["mode"] != "epochs" and view in EPOCH_VIEWS:
            self.log("Peri-event views need behaviour epochs: showing the rate bars instead.")
            view = V_BARS
            self.view_var.set(view)
        units, metric = SHOW[self.show_var.get()]
        if metric == "unit_rate_hz" and view != V_BARS:
            units, metric = "Hz", "rate_hz"
        names, kinds = self._group_names(), self._kinds()
        smooth = int(self.getf(self.smooth_var, "smooth"))
        segs = sa.segments_for_plot(res.windows) if res.params["mode"] == "epochs" else None
        if view == V_BARS:
            sp.plot_rate_bars(fig, res, metric, kinds or tuple(sorted({v["kind"] for v in res.groups.values()})))
        elif view == V_SCATTER:
            sp.plot_unit_label_scatter(fig, res, metric)
        elif view == V_PETH:
            sp.plot_peth(fig, self._get_peth(), names[:12], units, smooth)
        elif view == V_PETH_POP:
            unit_groups = [k for k, v in res.groups.items() if v["kind"] == "unit"]
            sp.plot_peth_population(fig, self._get_peth(), unit_groups, units, self.hm_label_var.get())
        elif view == V_RASTER:
            sp.plot_raster_peth(fig, res.det, res.groups, res.windows, self.hm_group_var.get(),
                                self.align_var.get(), self.getf(self.pre_var, "pre"), self.getf(self.post_var, "post"),
                                self.getf(self.bin_var, "bin"), self.hm_label_var.get(), smooth)
        elif view == V_PETH_HM:
            sp.plot_peth_heatmap(fig, self._get_peth(), self.hm_group_var.get(), units, self.hm_label_var.get())
        elif view == V_TIME:
            times = sa.group_event_times(res.det, res.groups, res.params["merge_ms"])
            sp.plot_timecourse(fig, res.det, times, names[:8], segs, self.getf(self.tc_bin_var, "bin"))
        elif view in (V_EPOCH_MUA, V_EPOCH_SU):
            sp.plot_epoch_heatmap(fig, res, metric, kinds)
        else:
            unit = self.hm_group_var.get()
            if unit not in res.det.names:
                raise ValueError("Choose a single unit in 'Group / unit'.")
            sp.plot_unit_summary(fig, res.det, unit, segs)
        self.res_canvas.draw_idle()

    def on_method_change(self):
        self._on_method_spikes()
        if hasattr(self, "pl_gset_cb"):
            self.pl_gset_cb["values"] = [g for g, _ in GROUP_SETS[self.method]]
            self.pl_gset_var.set(GROUP_SETS[self.method][0][0])
        self._extra_on_method_change()

    def _on_method_spikes(self):
        m = self.method
        if m == "mua":
            self.su_frame.pack_forget()
            self.mua_frame.pack(fill="both", expand=True)
            self.gf_su.pack_forget()
            self.gf_mua.pack(fill="x", padx=0)
            self.browser_btn.grid_remove()
        else:
            self.mua_frame.pack_forget()
            self.su_frame.pack(fill="both", expand=True)
            self.gf_mua.pack_forget()
            self.gf_su.pack(fill="x", padx=0)
            self.browser_btn.grid()
        self.view_cb["values"] = RESULT_VIEWS[m]
        self.view_var.set(RESULT_VIEWS[m][0])
        self.gset_cb["values"] = [g for g, _ in GROUP_SETS[m]]
        self.gset_var.set(GROUP_SETS[m][0][0])
        if self.mouse_dir is not None:
            self.out_var.set(str(self.mouse_dir / ("mua_analysis" if m == "mua" else "su_analysis")))
        if self.result is not None:
            self._fill_result_controls(self.result)
            self.draw_results()
        else:
            self.res_fig.clear()
            self.res_canvas.draw_idle()
            self.sum_tree.delete(*self.sum_tree.get_children())

    def _su_thresholds(self):
        thr = {"snr_min": self.getf(self.snr_var, "SNR"), "isi_viol_max": self.getf(self.isi_var, "ISI violations"),
               "presence_min": self.getf(self.pres_var, "Presence ratio"),
               "amp_cutoff_max": self.getf(self.ampc_var, "Amplitude cutoff")}
        return thr, self.getf(self.fsw_var, "FS width"), self.getf(self.fsr_var, "FS rate")

    def _su_current(self):
        region = self.su_region_var.get()
        if region not in self.su_sets:
            raise ValueError(f"No sorted units for '{region or '?'}': run the sorting or load a saved one.")
        return self.su_sets[region]

    def _sorting_kwargs(self):
        thr, fsw, fsr = self._su_thresholds()
        ms5 = {"scheme": self.su_scheme_var.get(), "detect_threshold": self.getf(self.su_thr_var, "Detect threshold"),
               "detect_sign": {"negative": -1, "positive": 1, "both": 0}[self.su_sign_var.get()],
               "npca_per_channel": int(self.getf(self.su_npca_var, "PCs per wire"))}
        adv = self.su_adv_var.get().strip()
        if adv:
            try:
                extra = json.loads(adv)
            except json.JSONDecodeError as e:
                raise ValueError(f"'Other parameters' is not valid JSON: {e}") from None
            if not isinstance(extra, dict):
                raise ValueError("'Other parameters' must be a JSON object, e.g. {\"snippet_T1\": 20}.")
            ms5.update(extra)
        channels = [c.strip() for c in self.su_chan_var.get().replace(";", ",").split(",") if c.strip()] or None
        n_ch = int(self.getf(self.su_nch_var, "Number of wires"))
        positions = ss.parse_positions(self.su_pos_var.get())
        need = len(channels) if channels else n_ch
        if len(positions) < need:
            raise ValueError(f"{need} wires will be sorted but only {len(positions)} positions are given.")
        return dict(n_channels=n_ch, channels=channels, whiten=self.su_whiten_var.get(), positions=positions,
                    ms5=ms5, auto_merge=self.su_merge_var.get(), thresholds=thr, fs_width_ms=fsw, fs_rate_hz=fsr)

    def run_sorting(self):
        self._need_mouse()
        region = self.su_region_var.get()
        if not region:
            raise ValueError("Choose the region to sort.")
        kw, mouse_dir = self._sorting_kwargs(), self.mouse_dir
        self.log(f"=== Spike sorting {region} on the ENTIRE recording (can take many minutes) ===")
        self.run_async(lambda: ss.run_sorting(mouse_dir, region, log=self.log, **kw), self._sorted)

    def load_saved_sorting(self, quiet=False):
        self._need_mouse()
        sets = ss.load_unit_sets(self.mouse_dir)
        if not sets:
            raise FileNotFoundError(f"No saved sorting in {ss.sorting_root(self.mouse_dir)}")
        for region, u in sets.items():
            self._sorted(u, quiet=True)
        self.log(f"Saved sorting loaded: {', '.join(sets)}")
        if not quiet:
            self.su_nb.select(1)
            self.plot_su_qc()

    def _sorted(self, uset, quiet=False):
        region = uset.params["region"]
        self.su_sets[region] = uset
        self.su_region_var.set(region)
        self._units_changed()
        self._fill_su_table(uset)
        if not quiet:
            self.nb.select(1)
            self.su_nb.select(1)
            self.su_view_var.set(SU_QC_VIEWS[0])
            self.plot_su_qc()

    def _units_changed(self):
        cur = [s.curated() for s in self.su_sets.values()]
        cur = [c for c in cur if c.names]
        self.units = ss.UnitSet.combine(cur) if cur else None
        self.results.pop("su", None)
        self.pethes.pop("su", None)
        n_all = sum(len(s.names) for s in self.su_sets.values())
        n_ok = len(self.units.names) if self.units else 0
        self.log(f"Single units: {n_ok} of {n_all} pass the criteria "
                 f"({', '.join(f'{r}: {len(s.passed_names)}/{len(s.names)}' for r, s in self.su_sets.items())})")
        if n_all and not n_ok:
            self.log("WARNING: no unit passes: relax the thresholds ('Apply thresholds').")

    def _fill_su_table(self, uset):
        self.su_tree.delete(*self.su_tree.get_children())
        self.su_unit_cb["values"] = uset.names if uset is not None else []
        if uset is None:
            return
        if uset.names and self.su_unit_var.get() not in uset.names:
            self.su_unit_var.set(uset.names[0])
        fmt = lambda v, f: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, f)
        for _, r in uset.table.iterrows():
            self.su_tree.insert("", "end", values=(
                r["unit"], r["best_channel"], f"{int(r['n_spikes']):,}", fmt(r["rate_hz"], ".2f"), fmt(r["snr"], ".2f"),
                fmt(r["isi_viol_frac"] * 100, ".2f"), fmt(r["presence_ratio"], ".2f"),
                fmt(r["amplitude_cutoff"], ".3f"), fmt(r["width_ms"], ".3f"), r["neuron_type"],
                "yes" if r["passed"] else "no", r["fail_reasons"]))

    def _region_changed(self):
        region = self.su_region_var.get()
        if region in self.su_sets:
            self._fill_su_table(self.su_sets[region])
            self.plot_su_qc()

    def apply_thresholds(self):
        self._need_mouse()
        if not self.su_sets:
            raise ValueError("Sort or load units first.")
        thr, fsw, fsr = self._su_thresholds()
        for region, s in self.su_sets.items():
            if s.params.get("manual"):
                self.log(f"{region}: curated by hand in Phy, thresholds not applied.")
                continue
            s.apply_curation(thr, fsw, fsr)
            ss.save_region(self.mouse_dir, s, self.log)
        self._units_changed()
        self._fill_su_table(self.su_sets.get(self.su_region_var.get()))
        self.plot_su_qc()

    def plot_su_qc(self):
        self._need_mouse()
        uset, view, fig = self._su_current(), self.su_view_var.get(), self.su_fig
        segs = self._qc_segments()
        if view == SU_QC_VIEWS[0]:
            sp.plot_unit_metrics(fig, uset, self._su_thresholds()[0])
        elif view == SU_QC_VIEWS[1]:
            sp.plot_unit_templates(fig, uset)
        elif view == SU_QC_VIEWS[2]:
            sp.plot_unit_similarity(fig, uset)
        elif view == SU_QC_VIEWS[3]:
            sp.plot_population_rates(fig, uset, segs)
        else:
            sp.plot_unit_summary(fig, uset, self.su_unit_var.get(), segs)
        self.su_canvas.draw_idle()

    def _unit_changed(self):
        self.su_view_var.set(SU_QC_VIEWS[4])
        self.plot_su_qc()

    def _step_unit(self, d):
        names = self._su_current().names
        if not names:
            return
        cur = self.su_unit_var.get()
        i = (names.index(cur) + d) % len(names) if cur in names else 0
        self.su_unit_var.set(names[i])
        self._unit_changed()

    def _tree_pick(self):
        sel = self.su_tree.selection()
        if sel:
            self.su_unit_var.set(self.su_tree.item(sel[0], "values")[0])
            self._unit_changed()

    def open_qc_browser(self):
        uset = self._su_current()
        if not uset.names:
            raise ValueError("No unit to show.")
        FigUnitBrowser(self, uset, self._qc_segments(), self.su_unit_var.get())

    def open_result_browser(self):
        if self.units is None:
            raise ValueError("No unit passed the criteria.")
        FigUnitBrowser(self, self.units, self._qc_segments(), self.hm_group_var.get())

    def report_pdf(self):
        uset = self._su_current()
        f = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile=f"{uset.mouse}_{uset.params['region']}_units.pdf",
                                         filetypes=[("PDF", "*.pdf")])
        if not f:
            return
        segs = self._qc_segments()
        self.run_async(lambda: sp.save_unit_report(uset, f, segs, log=self.log),
                       lambda p: self.log(f"Report saved to {p}"))

    def export_phy(self):
        self._need_mouse()
        uset = self._su_current()
        out = ss.phy_dir(self.mouse_dir, uset.params["region"])
        if out.exists() and not messagebox.askyesno(
                "Phy folder exists", f"{out}\nalready exists and will be overwritten (manual curation lost). Continue?"):
            return
        mouse_dir = self.mouse_dir
        self.run_async(lambda: ss.export_phy(mouse_dir, uset, log=self.log),
                       lambda p: messagebox.showinfo("Phy export", f"Written to\n{p}\n\nOpen params.py with Phy2, curate, "
                                                                     "save, then click 'Import from Phy'."))

    def import_phy(self):
        self._need_mouse()
        region = self.su_region_var.get()
        thr, fsw, fsr = self._su_thresholds()
        excl, mouse_dir = PHY_EXCLUDE[self.phy_excl_var.get()], self.mouse_dir
        self.run_async(lambda: ss.import_phy(mouse_dir, region, excl, thr, fsw, fsr, log=self.log), self._sorted)

    def browse_out(self):
        d = filedialog.askdirectory(title="Export folder")
        if d:
            self.out_var.set(d)

    def _apply_plot_mode(self):
        for s in self.slots:
            s.apply_mode()

    def _embed(self, parent, fig):
        def tab_name():
            try:
                return self.nb.tab(self.nb.select(), "text")
            except Exception:
                return "figure"
        slot = PlotSlot(parent, fig, self, self.plot_h, self.big_var.get, tab_name)
        slot.pack(fill="both", expand=True, padx=4, pady=4)
        self.slots.append(slot)
        self.fig_widgets.append(slot.canvas)
        return slot

    def _ask_export(self, title, show_spikes=False, spikes_text="Include every spike (long table)"):
        self._need_mouse()
        default = self._export_dir or (self.mouse_dir / "exports")
        dlg = ExportDialog(self, title, default, show_spikes, spikes_text)
        self.wait_window(dlg)
        if dlg.result:
            self._export_dir = dlg.result["folder"]
        return dlg.result

    def _export_async(self, opts, build):
        self.log("=== Export: tables, Excel file and images (a few minutes if many images) ===")
        self.run_async(lambda: build(opts), self._export_done)

    def _export_done(self, root):
        self.log(f"=== Export done: {root} ===")
        if messagebox.askyesno("Export finished", f"Everything was saved in:\n{root}\n\nOpen the folder now?"):
            open_folder(root)

    def export(self):
        res = self.result
        if res is None:
            raise ValueError("Run an analysis first.")
        opts = self._ask_export("Export spike results", show_spikes=True,
                                spikes_text="Include every spike / event (very long table, saved as CSV)")
        if not opts:
            return
        pe = self.peth
        if pe is None and res.params["mode"] == "epochs":
            try:
                pe = self._get_peth()
            except Exception as e:
                self.log(f"PETH not exported ({e})")
        segs = self._qc_segments()
        self._export_async(opts, lambda o: ex.export_spikes(
            res, o["folder"], pe, o["figures"], o["pdf"], o["spikes"], segments=segs, log=self.log))

    @staticmethod
    def _split(text: str) -> list[str]:
        return [c.strip() for c in text.replace(";", ",").split(",") if c.strip()]

    def _window_kwargs(self) -> dict:
        mode = self.mode_var.get()
        kw = dict(mode=mode,
                  interval=(self.getf(self.iv_start_var, "Start", True), self.getf(self.iv_end_var, "End", True)),
                  time_ref=TIME_REFS[self.iv_ref_var.get()], **self._epoch_kwargs())
        if mode == "epochs" and not kw["labels"]:
            raise ValueError("Select at least one label (page 3).")
        return kw

    def _band_rows(self, parent, defaults, n=4):
        vars_ = []
        items = list(defaults.items())
        for i in range(n):
            name, (lo, hi) = items[i] if i < len(items) else ("", ("", ""))
            vs = (tk.StringVar(value=name), tk.StringVar(value=str(lo)), tk.StringVar(value=str(hi)))
            vars_.append(vs)
            ttk.Entry(parent, textvariable=vs[0], width=14).grid(row=0, column=i * 4, padx=4, pady=3)
            ttk.Entry(parent, textvariable=vs[1], width=6).grid(row=0, column=i * 4 + 1)
            ttk.Label(parent, text="–").grid(row=0, column=i * 4 + 2)
            ttk.Entry(parent, textvariable=vs[2], width=6).grid(row=0, column=i * 4 + 3, padx=(0, 12))
        return vars_

    def _read_bands(self, vars_) -> dict:
        bands = {}
        for nv, lo, hi in vars_:
            name = nv.get().strip()
            if name:
                bands[name] = (self.getf(lo, f"{name} low"), self.getf(hi, f"{name} high"))
        if not bands:
            raise ValueError("Define at least one band.")
        return bands

    def _fill_tree(self, tree, rows):
        tree.delete(*tree.get_children())
        tree.tag_configure("odd", background=ui.C["log_bg"])
        for i, r in enumerate(rows):
            tree.insert("", "end", values=r, tags=("odd",) if i % 2 else ())

    def _build_lfp_tab(self):
        tab = self._new_tab(self.nb, "5. LFP power")
        ttk.Label(tab, style="Note.TLabel", justify="left", wraplength=1200, text=(
            "Band power / PSD of the LFP on EXACTLY the windows chosen on page 3 (whole recording, interval, or "
            "behaviour epochs — including 'starts at exploration start' epochs), so LFP power, spike rates and "
            "phase locking describe the same stretches of data.")).pack(anchor="w", padx=10, pady=(8, 2))
        self.lfp_info_var = tk.StringVar(value="No mouse loaded.")
        ttk.Label(tab, textvariable=self.lfp_info_var, style="Hint.TLabel").pack(anchor="w", padx=10)

        bf = ttk.LabelFrame(tab, text="Frequency bands (Hz, low ≤ f < high; empty name = skip)")
        bf.pack(fill="x", padx=8, pady=4)
        self.lfp_band_vars = self._band_rows(bf, la.DEFAULT_BANDS)

        spf = ttk.LabelFrame(tab, text="Spectral settings (Welch) and channels")
        spf.pack(fill="x", padx=8, pady=4)
        self.nperseg_var = tk.StringVar(value=str(la.DEFAULT_NPERSEG_S))
        self.tot_lo_var = tk.StringVar(value=str(la.DEFAULT_TOTAL_RANGE[0]))
        self.tot_hi_var = tk.StringVar(value=str(la.DEFAULT_TOTAL_RANGE[1]))
        self.line_on_var = tk.BooleanVar(value=True)
        self.line_hz_var = tk.StringVar(value=str(la.DEFAULT_LINE_HZ))
        self.chan_mode_var = tk.StringVar(value=list(CHANNEL_MODES)[1])
        self._entry(spf, "Welch window (s)", self.nperseg_var, 0, 0, width=7)
        self._entry(spf, "Relative power range: from", self.tot_lo_var, 0, 2, width=6)
        self._entry(spf, "to", self.tot_hi_var, 0, 4, width=6)
        ttk.Checkbutton(spf, text="Interpolate over mains noise at (Hz)", variable=self.line_on_var).grid(
            row=1, column=0, columnspan=3, sticky="w", padx=4, pady=3)
        ttk.Entry(spf, textvariable=self.line_hz_var, width=6).grid(row=1, column=3, sticky="w")
        self._combo(spf, self.chan_mode_var, list(CHANNEL_MODES), 1, 5, width=34)

        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run LFP analysis", self.run_lfp, action=True).pack(side="left")
        self.lfp_metric_var = tk.StringVar(value="Relative power")
        cb = ttk.Combobox(run, textvariable=self.lfp_metric_var, state="readonly", width=22,
                          values=["Relative power", "Absolute power (µV²)"])
        cb.pack(side="left", padx=10)
        cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_lfp)())
        self.lfp_psd_var = tk.StringVar(value=list(PSD_SCALES)[0])
        cb2 = ttk.Combobox(run, textvariable=self.lfp_psd_var, state="readonly", width=24, values=list(PSD_SCALES))
        cb2.pack(side="left", padx=4)
        cb2.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_lfp)())
        self._button(run, "Export results…", self.export_lfp, action=True).pack(side="left", padx=4)

        self.lfp_fig = Figure(figsize=(10, 5))
        self.lfp_canvas = self._embed(tab, self.lfp_fig)
        cols = ("label", "region", "band", "n_windows", "abs_mean", "rel_mean", "rel_sem", "peak_hz")
        self.lfp_tree = self._table(tab, cols, 6)
        self.lfp_tree.pack(fill="x", padx=6, pady=(0, 6))

    def run_lfp(self):
        self._need_mouse()
        wk = self._window_kwargs()
        bands = self._read_bands(self.lfp_band_vars)
        kw = dict(bands=bands, nperseg_s=self.getf(self.nperseg_var, "Welch window"),
                  total_range=(self.getf(self.tot_lo_var, "Relative range from"),
                               self.getf(self.tot_hi_var, "Relative range to")),
                  line_hz=self.getf(self.line_hz_var, "Mains Hz") if self.line_on_var.get() else None,
                  channel_mode=CHANNEL_MODES[self.chan_mode_var.get()], **wk)
        mouse_dir = self.mouse_dir
        self.log(f"=== LFP analysis: {mouse_dir.name} ({kw['mode']}, {kw['channel_mode']}) ===")
        self.run_async(lambda: [la.analyze_lfp_epochs(mouse_dir, log=self.log, **kw)], self._lfp_done)

    def _lfp_done(self, results):
        self.lfp_results = results
        self.lfp_summary = la.summarize(results)
        self.log("=== LFP done ===")
        self.nb.select(4)
        self.draw_lfp()

    def draw_lfp(self):
        if not self.lfp_results:
            return
        la.plot_results(self.lfp_fig, self.lfp_results, self.lfp_metric_var.get().startswith("Relative"),
                               PSD_SCALES[self.lfp_psd_var.get()])
        self.lfp_canvas.title_text = "lfp_power"
        self.lfp_canvas.draw_idle()
        self._fill_tree(self.lfp_tree, [
            (r["label"], r["region"], r["band"], int(r["n_windows"]), f"{r['abs_mean']:.4g}", f"{r['rel_mean']:.4f}",
             "" if np.isnan(r["rel_sem"]) else f"{r['rel_sem']:.4f}", f"{r['peak_hz_mean']:.1f}")
            for _, r in self.lfp_summary.iterrows()])

    def export_lfp(self):
        if not self.lfp_results:
            raise ValueError("Run the LFP analysis first.")
        opts = self._ask_export("Export LFP power")
        if opts:
            results, psd = self.lfp_results, PSD_SCALES[self.lfp_psd_var.get()]
            self._export_async(opts, lambda o: ex.export_lfp(results, o["folder"], o["figures"], o["pdf"], psd_scale=psd,
                                                             log=self.log))

    def _build_pl_tab(self):
        tab = self._new_tab(self.nb, "6. Phase locking")
        ttk.Label(tab, style="Note.TLabel", justify="left", wraplength=1250, text=(
            "Spikes (multiunit events or sorted units, as chosen in the top bar; detected / sorted ONCE on the entire "
            "recording) are related to the phase of the LFP band-passed and Hilbert-transformed on the ENTIRE "
            "recording. Epochs from page 3 only select which spikes are used. Use PPC (unbiased by spike count) to "
            "compare conditions; the surrogate test shifts the spike train in time against the LFP. Gamma locking "
            "of a region to its OWN LFP can be inflated by spike leakage: check the cross-region rows "
            "('relation' column). Plots 'Spikes on the cycle' show WHERE in the theta / gamma cycle the spikes fall "
            "(average, epoch by epoch, or on the real LFP of one epoch).")).pack(anchor="w", padx=10, pady=(8, 2))

        sf = ttk.LabelFrame(tab, text="Spikes and LFP")
        sf.pack(fill="x", padx=8, pady=4)
        self.pl_gset_var = tk.StringVar(value=GROUP_SETS["mua"][0][0])
        self.pl_lfp_var = tk.StringVar()
        ttk.Label(sf, text="Spike groups").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        self.pl_gset_cb = self._combo(sf, self.pl_gset_var, [g for g, _ in GROUP_SETS["mua"]], 0, 1, width=30)
        ttk.Label(sf, text="LFP sources (regions or channel names)").grid(row=0, column=2, sticky="e", padx=4)
        ttk.Entry(sf, textvariable=self.pl_lfp_var, width=28).grid(row=0, column=3, sticky="w", padx=4)
        ttk.Label(sf, style="Hint.TLabel", text="Excluded channels / units, custom groups and merge window: "
                                              "taken from page 3.").grid(row=1, column=0, columnspan=6, sticky="w", padx=4)

        bf = ttk.LabelFrame(tab, text="Frequency bands for the phase (Hz; empty name = skip)")
        bf.pack(fill="x", padx=8, pady=4)
        self.pl_band_vars = self._band_rows(bf, pl.DEFAULT_PL_BANDS)

        pf = ttk.LabelFrame(tab, text="Filter, selection and statistics")
        pf.pack(fill="x", padx=8, pady=4)
        self.pl_order_var = tk.StringVar(value=str(pl.DEFAULT_FILTER_ORDER))
        self.pl_notch_on_var = tk.BooleanVar(value=True)
        self.pl_notch_var = tk.StringVar(value=str(pl.DEFAULT_NOTCH_HZ))
        self.pl_amp_var = tk.StringVar(value=str(pl.DEFAULT_AMP_PERCENTILE))
        self.pl_minsp_var = tk.StringVar(value=str(pl.DEFAULT_MIN_SPIKES))
        self.pl_nsurr_var = tk.StringVar(value=str(pl.DEFAULT_N_SURR))
        self.pl_shift_var = tk.StringVar(value=str(pl.DEFAULT_MIN_SHIFT_S))
        self.pl_block_var = tk.StringVar(value=str(pl.DEFAULT_REP_BLOCK_S))
        self._entry(pf, "Filter order", self.pl_order_var, 0, 0, width=5)
        ttk.Checkbutton(pf, text="Notch at (Hz)", variable=self.pl_notch_on_var).grid(row=0, column=2, padx=4)
        ttk.Entry(pf, textvariable=self.pl_notch_var, width=6).grid(row=0, column=3, sticky="w")
        self._entry(pf, "Keep spikes when band amplitude ≥ percentile", self.pl_amp_var, 0, 4, width=5)
        self._entry(pf, "Min spikes (pooled)", self.pl_minsp_var, 1, 0, width=5)
        self._entry(pf, "Surrogates (0 = none)", self.pl_nsurr_var, 1, 2, width=5)
        self._entry(pf, "Min shift (s)", self.pl_shift_var, 1, 4, width=5)
        self._entry(pf, "Replicate block (s)", self.pl_block_var, 2, 0, width=5)
        self.pl_alpha_var = tk.StringVar(value="0.05")
        self.pl_minppc_var = tk.StringVar(value=str(pl.DEFAULT_MIN_PPC))
        self._entry(pf, "FDR level (q)", self.pl_alpha_var, 3, 0, width=5)
        self._entry(pf, "Min PPC to call it 'locked'", self.pl_minppc_var, 3, 2, width=6)
        ttk.Label(pf, style="Hint.TLabel", justify="left", text=(
            "ALL p-values of the run (groups x LFP x bands x labels) are corrected together (Benjamini-Hochberg, q). 'locked' = q below "
            "the FDR level AND PPC at least the minimum: with many spikes a tiny PPC can be significant but is not a meaningful "
            "coupling ('weak'). Stars in the figures = locked.")).grid(row=3, column=4, columnspan=6, sticky="w", padx=8)
        ttk.Label(pf, style="Hint.TLabel", text="Percentile 0 = every spike. Surrogates: 100 is quick, 500-1000 "
                                              "for final p-values.").grid(row=1, column=6, columnspan=4, sticky="w", padx=8)
        ttk.Label(pf, style="Hint.TLabel", justify="left", text=(
            "p-values are computed across EPOCHS (a window, or a block of this length inside a long window) when at least 8 "
            "have enough spikes, so a large spike count alone does not make locking 'significant'. Read the PPC and its 95% "
            "interval for the size of the effect.")).grid(row=2, column=2, columnspan=8, sticky="w", padx=8)

        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run phase locking", self.run_pl, action=True).pack(side="left")

        v = ttk.Frame(tab)
        v.pack(fill="x", padx=6)
        self.pl_view_var = tk.StringVar(value=PL_VIEWS[0])
        self.pl_metric_var = tk.StringVar(value=list(PL_METRICS)[0])
        self.pl_src_var, self.pl_band_var = tk.StringVar(), tk.StringVar()
        self.pl_group_var, self.pl_label_var = tk.StringVar(), tk.StringVar(value="all")
        self.pl_epoch_var, self.pl_off_var, self.pl_dur_var = tk.StringVar(value="1"), tk.StringVar(value="0"), tk.StringVar()
        ttk.Label(v, text="Plot").grid(row=0, column=0, padx=4)
        self._combo(v, self.pl_view_var, PL_VIEWS, 0, 1, width=34, cmd=self.draw_pl)
        ttk.Label(v, text="Metric").grid(row=0, column=2, padx=4)
        self._combo(v, self.pl_metric_var, list(PL_METRICS), 0, 3, width=30, cmd=self.draw_pl)
        ttk.Label(v, text="LFP").grid(row=0, column=4, padx=4)
        self.pl_src_cb = self._combo(v, self.pl_src_var, [], 0, 5, width=12, cmd=self.draw_pl)
        ttk.Label(v, text="Band").grid(row=1, column=0, padx=4)
        self.pl_band_cb = self._combo(v, self.pl_band_var, [], 1, 1, width=16, cmd=self.draw_pl)
        ttk.Label(v, text="Group / unit").grid(row=1, column=2, padx=4)
        self.pl_group_cb = self._combo(v, self.pl_group_var, [], 1, 3, width=16, cmd=self.draw_pl)
        ttk.Label(v, text="Label").grid(row=1, column=4, padx=4)
        self.pl_label_cb = self._combo(v, self.pl_label_var, ["all"], 1, 5, width=16, cmd=self.draw_pl)
        self._button(v, "Draw", self.draw_pl).grid(row=0, column=6, padx=8)
        self._button(v, "Export results…", self.export_pl, action=True).grid(row=1, column=6, padx=8)
        ex_f = ttk.Frame(tab)
        ex_f.pack(fill="x", padx=6, pady=(2, 0))
        ttk.Label(ex_f, style="Hint.TLabel", text="Only for 'Spikes on the real LFP':").pack(side="left", padx=4)
        for text, var, w in (("epoch number", self.pl_epoch_var, 5), ("start inside the epoch (s)", self.pl_off_var, 6),
                             ("seconds shown (empty = about 8 cycles)", self.pl_dur_var, 6)):
            ttk.Label(ex_f, text=text).pack(side="left", padx=(10, 2))
            e = ttk.Entry(ex_f, textvariable=var, width=w)
            e.pack(side="left")
            e.bind("<Return>", lambda ev: self.guard(self.draw_pl)())

        self.pl_fig = Figure(figsize=(10, 6))
        self.pl_canvas = self._embed(tab, self.pl_fig)
        cols = ("label", "group", "lfp", "relation", "band", "n_spikes", "ppc_best", "ppc_95%CI", "shape", "lock_phase_deg",
                "frac_near_peak", "p_used", "q_fdr", "p_source", "mvl", "p_rayleigh", "ppc_z", "p_shuffle")
        self.pl_tree = self._table(tab, cols, 7)
        self.pl_tree.pack(fill="x", padx=6, pady=(0, 6))

    def run_pl(self):
        src = self._need_src()
        groups = self._groups_from(self.pl_gset_var)
        wk = self._window_kwargs()
        kw = dict(
            merge_ms=self.getf(self.merge_var, "Merge window"), lfp_sources=pl.parse_tokens(self.pl_lfp_var.get()),
            bands=self._read_bands(self.pl_band_vars), filter_order=int(self.getf(self.pl_order_var, "Filter order")),
            notch_hz=self.getf(self.pl_notch_var, "Notch Hz") if self.pl_notch_on_var.get() else None,
            amp_percentile=self.getf(self.pl_amp_var, "Amplitude percentile"),
            min_spikes=int(self.getf(self.pl_minsp_var, "Min spikes")),
            n_surrogates=int(self.getf(self.pl_nsurr_var, "Surrogates")),
            min_shift_s=self.getf(self.pl_shift_var, "Min shift"),
            rep_block_s=self.getf(self.pl_block_var, "Replicate block"), alpha=self.getf(self.pl_alpha_var, "FDR level"),
            min_ppc=self.getf(self.pl_minppc_var, "Min PPC"), **wk)
        mouse_dir = self.mouse_dir
        self.log(f"=== Phase locking: {src.mouse} ({'multiunit' if self.method == 'mua' else 'single units'}, "
                 f"{len(groups)} groups, {wk['mode']}) ===")
        self.run_async(lambda: pl.run_phase_locking(mouse_dir, src, groups, log=self.log, **kw), self._pl_done)

    def _pl_done(self, res):
        self.pl_result = res
        st = res.stats
        self.pl_src_cb["values"] = list(res.lfp_sources)
        self.pl_band_cb["values"] = list(res.bands) + [ALL_BANDS]
        self.pl_group_cb["values"] = list(res.groups)
        self.pl_label_cb["values"] = ["all"] + sorted(st["label"].unique())
        if self.pl_src_var.get() not in res.lfp_sources:
            self.pl_src_var.set(list(res.lfp_sources)[0])
        if self.pl_band_var.get() not in list(res.bands) + [ALL_BANDS]:
            self.pl_band_var.set(list(res.bands)[0])
        if self.pl_group_var.get() not in res.groups:
            pref = [g for g, v in res.groups.items() if v["kind"] in ("region", "unit", "custom")]
            self.pl_group_var.set(pref[0] if pref else list(res.groups)[0])
        self.pl_label_var.set("all")
        self.log("=== Phase locking done ===")
        self.nb.select(5)
        self.draw_pl()

    def draw_pl(self):
        res = self.pl_result
        if res is None:
            return
        view, metric = self.pl_view_var.get(), PL_METRICS[self.pl_metric_var.get()]
        src, band_sel, group, label = (self.pl_src_var.get(), self.pl_band_var.get(), self.pl_group_var.get(),
                                       self.pl_label_var.get())
        band = list(res.bands)[0] if band_sel == ALL_BANDS else band_sel
        lab_one = sorted(res.stats["label"].unique())[0] if label == "all" else label
        if metric == "ppc_z" and res.params["n_surrogates"] == 0:
            self.log("No surrogates were run: showing PPC instead of its z-score.")
            metric = "ppc"
        fig = self.pl_fig
        if view == PL_VIEWS[0]:
            pl.plot_coupling_bars(fig, res, src, metric)
        elif view == PL_VIEWS[1]:
            pl.plot_phase_histograms(fig, res, group, src, bands=None if band_sel == ALL_BANDS else [band],
                                     labels=None if label == "all" else [label])
        elif view == PL_VIEWS[2]:
            pl.plot_coupling_heatmap(fig, res, src, metric, label=label)
        elif view == PL_VIEWS[3]:
            pl.plot_preferred_phase(fig, res, src, band, "ppc_best" if metric == "ppc_z" else metric,
                                    kinds=("unit",) if self.method == "su" else ("region", "custom"), label=label)
        elif view == PL_VIEWS[4]:
            pl.plot_wave_distribution(fig, res, group, src, bands=None if band_sel == ALL_BANDS else [band],
                                      labels=None if label == "all" else [label])
        elif view == PL_VIEWS[5]:
            pl.plot_wave_epochs(fig, res, group, src, band, lab_one)
        else:
            seg = pl.example_segment(res, group, src, band, lab_one, int(self.getf(self.pl_epoch_var, "Epoch number")),
                                     self.getf(self.pl_off_var, "Start inside the epoch"),
                                     self.getf(self.pl_dur_var, "Seconds shown", allow_empty=True))
            pl.plot_spikes_on_wave(fig, seg, group, src, band, lab_one, int(self.getf(self.pl_epoch_var, "Epoch")))
        self.pl_canvas.title_text = "_".join(str(x) for x in (view.split(":")[0], group, src, band_sel) if x).replace(" ", "-")
        self.pl_canvas.draw_idle()
        d = res.stats[res.stats["lfp_source"] == src]
        f = lambda v, fmt: "" if v is None or not np.isfinite(v) else format(v, fmt)
        def row(r):
            ci = f"{f(r['ppc_ci_lo'], '.4f')} .. {f(r['ppc_ci_hi'], '.4f')}" if np.isfinite(r["ppc_ci_lo"]) else ""
            pref = r["lock_phase_deg"] % 360 if np.isfinite(r["lock_phase_deg"]) else np.nan
            return (r["label"], r["group"], r["lfp_source"], r["relation"], r["band"], int(r["n_spikes"]), f(r["ppc_best"], ".4f"),
                    ci, r["shape"], f(pref, ".0f"), f(r["frac_near_mode"], ".2f"), f(r["p_used"], ".3g"), f(r["q_fdr"], ".3g"), r["p_source"],
                    f(r["mvl"], ".3f"), f(r["rayleigh_p"], ".3g"), f(r["ppc_z"], ".2f"), f(r["ppc_p_surr"], ".3g"))
        self._fill_tree(self.pl_tree, [row(r) for _, r in d.iterrows()])

    def export_pl(self):
        if self.pl_result is None:
            raise ValueError("Run the phase locking first.")
        opts = self._ask_export("Export phase locking", show_spikes=True,
                                spikes_text="Include every spike with its phase (long table, saved as CSV)")
        if opts:
            res = self.pl_result
            self._export_async(opts, lambda o: ex.export_phase_locking(
                res, o["folder"], o["figures"], o["pdf"], o["spikes"], log=self.log))

    def _build_extra_tabs(self):
        self.cfc_result = self.spec_result = self.acg_result = self.pop_result = None
        self._extra_gsets = []
        self._build_cfc_tab()
        self._build_spec_tab()
        self._build_acg_tab()
        self._build_pop_tab()
        self.dlc = self.track = self.spa_result = None
        self._build_track_tab()
        self._build_spatial_tab()
        self.traj_result = None
        self._build_traj_tab()
        self._build_group_tab()

    def _reset_extra(self):
        self.cfc_result = self.spec_result = self.acg_result = self.pop_result = None
        self.track = self.spa_result = self.traj_result = None
        for t in ("traj_tree", "cfc_tree", "spec_tree", "acg_tree", "pop_tree", "trk_tree", "spa_tree"):
            if hasattr(self, t):
                getattr(self, t).delete(*getattr(self, t).get_children())

    def _extra_on_method_change(self):
        for var, cb in getattr(self, "_extra_gsets", []):
            cb["values"] = [g for g, _ in GROUP_SETS[self.method]]
            var.set(GROUP_SETS[self.method][0][0])

    def _spike_set_row(self, parent, row=0):
        var = tk.StringVar(value=GROUP_SETS[self.method][0][0])
        ttk.Label(parent, text="Spike groups").grid(row=row, column=0, sticky="w", padx=4, pady=3)
        cb = self._combo(parent, var, [g for g, _ in GROUP_SETS[self.method]], row, 1, width=30)
        self._extra_gsets.append((var, cb))
        return var

    def _groups_from(self, gset_var) -> dict:
        kinds = dict(GROUP_SETS[self.method])[gset_var.get()]
        if self.method == "mua":
            custom = sa.parse_custom_groups(self.custom_var.get(), self.det.channels) or None
            groups = sa.build_groups(self.det.channels, self.det.regions, custom, self._split(self.excl_var.get()))
        else:
            groups = ss.build_unit_groups(self.units, self._split(self.excl_units_var.get()), self.celltype_var.get())
        if kinds is not None:
            groups = {k: v for k, v in groups.items() if v["kind"] in kinds} or groups
        return groups

    def _note(self, tab, text):
        ttk.Label(tab, style="Note.TLabel", justify="left", wraplength=1100, text=text).pack(fill="x", padx=4, pady=(0, 10))

    def _plot_area(self, tab, attr, cols, height=6):
        fig = Figure(figsize=(10, 6))
        setattr(self, f"{attr}_fig", fig)
        setattr(self, f"{attr}_canvas", self._embed(tab, fig))
        tree = self._table(tab, cols, height)
        tree.pack(fill="x", padx=6, pady=(0, 6))
        setattr(self, f"{attr}_tree", tree)

    def _show(self, attr, name):
        c = getattr(self, f"{attr}_canvas")
        c.title_text = name.replace(" ", "-")
        c.draw_idle()

    @staticmethod
    def _f(v, fmt):
        return "" if v is None or not np.isfinite(v) else format(v, fmt)

    def _opt(self, var, name):
        return self.getf(var, name, allow_empty=True)

    def _build_cfc_tab(self):
        tab = self._new_tab(self.nb, "7. Cross-frequency coupling")
        self._note(tab, (
            "Does the AMPLITUDE of a fast rhythm (gamma) depend on the PHASE of a slow one (theta)? Both bands are filtered on "
            "the ENTIRE LFP; the epochs of page 3 only choose which samples are used. MI (modulation index) is small by "
            "nature: read it with its z-score / p against a shifted amplitude. The fast band should start above about "
            "2 x the top of the slow band."))
        self.cfc_lfp_var = tk.StringVar()
        f = ttk.LabelFrame(tab, text="LFP and bands (Hz; empty name = skip)")
        f.pack(fill="x", padx=8, pady=4)
        ttk.Label(f, text="LFP sources (regions or channel names)").grid(row=0, column=0, padx=4, sticky="w")
        ttk.Entry(f, textvariable=self.cfc_lfp_var, width=28).grid(row=0, column=1, sticky="w")
        ph = ttk.Frame(f)
        ph.grid(row=1, column=0, columnspan=8, sticky="w")
        ttk.Label(ph, text="Slow band (phase)").grid(row=0, column=100, padx=4)
        self.cfc_ph_vars = self._band_rows(ph, ea.DEFAULT_CFC_PHASE_BANDS, n=2)
        am = ttk.Frame(f)
        am.grid(row=2, column=0, columnspan=8, sticky="w")
        self.cfc_amp_vars = self._band_rows(am, ea.DEFAULT_CFC_AMP_BANDS, n=3)
        ttk.Label(f, text="Fast bands (amplitude) in the row above").grid(row=3, column=0, columnspan=3, sticky="w", padx=4)
        s = ttk.LabelFrame(tab, text="Settings")
        s.pack(fill="x", padx=8, pady=4)
        self.cfc_order = tk.StringVar(value="4")
        self.cfc_notch_on, self.cfc_notch = tk.BooleanVar(value=True), tk.StringVar(value="50")
        self.cfc_bins = tk.StringVar(value=str(ea.DEFAULT_CFC_BINS))
        self.cfc_nsurr, self.cfc_shift = tk.StringVar(value="100"), tk.StringVar(value="10")
        self.cfc_minep = tk.StringVar(value="2")
        self.cfc_como = tk.BooleanVar(value=True)
        self._entry(s, "Filter order", self.cfc_order, 0, 0, width=5)
        ttk.Checkbutton(s, text="Notch at (Hz)", variable=self.cfc_notch_on).grid(row=0, column=2, padx=4)
        ttk.Entry(s, textvariable=self.cfc_notch, width=6).grid(row=0, column=3, sticky="w")
        self._entry(s, "Phase bins", self.cfc_bins, 0, 4, width=5)
        self._entry(s, "Shifts (0 = none)", self.cfc_nsurr, 1, 0, width=5)
        self._entry(s, "Min shift (s)", self.cfc_shift, 1, 2, width=5)
        self._entry(s, "Min epoch length for a per-epoch MI (s)", self.cfc_minep, 1, 4, width=5)
        ttk.Checkbutton(s, text="Also compute the comodulogram (slower)", variable=self.cfc_como).grid(
            row=2, column=0, columnspan=4, sticky="w", padx=4)
        self.cfc_alt = tk.BooleanVar(value=True)
        ttk.Checkbutton(s, text="Also compute the alternative views (amplitude by phase and frequency; amplitude around slow-wave peaks)",
                        variable=self.cfc_alt).grid(row=3, column=0, columnspan=6, sticky="w", padx=4)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run cross-frequency coupling", self.run_cfc, action=True).pack(side="left")
        self.cfc_view = tk.StringVar(value=CFC_VIEWS[0])
        self.cfc_src, self.cfc_pb, self.cfc_ab = tk.StringVar(), tk.StringVar(), tk.StringVar()
        for var, vals, w, attr in ((self.cfc_view, CFC_VIEWS, 30, None), (self.cfc_src, [], 10, "cfc_src_cb"),
                                   (self.cfc_pb, [], 10, "cfc_pb_cb"), (self.cfc_ab, [], 12, "cfc_ab_cb")):
            cb = ttk.Combobox(run, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=4)
            cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_cfc)())
            if attr:
                setattr(self, attr, cb)
        self._button(run, "Export results…", self.export_cfc, action=True).pack(side="left", padx=8)
        ttk.Label(run, style="Hint.TLabel", text="(LFP source · slow band · fast band for the cycle plot)").pack(side="left")
        self._plot_area(tab, "cfc", ("label", "lfp", "slow", "fast", "MI", "MI_z", "p_shift", "pref_phase", "MVL_norm",
                                     "epochs_ok"))

    def run_cfc(self):
        self._need_mouse()
        wk = self._window_kwargs()
        kw = dict(lfp_sources=pl.parse_tokens(self.cfc_lfp_var.get()), phase_bands=self._read_bands(self.cfc_ph_vars),
                  amp_bands=self._read_bands(self.cfc_amp_vars), filter_order=int(self.getf(self.cfc_order, "Filter order")),
                  notch_hz=self.getf(self.cfc_notch, "Notch Hz") if self.cfc_notch_on.get() else None,
                  n_bins=int(self.getf(self.cfc_bins, "Phase bins")), n_surrogates=int(self.getf(self.cfc_nsurr, "Shifts")),
                  min_shift_s=self.getf(self.cfc_shift, "Min shift"), min_epoch_s=self.getf(self.cfc_minep, "Min epoch"),
                  comodulogram=self.cfc_como.get(), alternatives=self.cfc_alt.get(), **wk)
        md = self.mouse_dir
        self.log(f"=== Cross-frequency coupling: {md.name} ({wk['mode']}) ===")
        self.run_async(lambda: ea.run_cfc(md, log=self.log, **kw), self._cfc_done)

    def _cfc_done(self, res):
        self.cfc_result = res
        self.cfc_src_cb["values"] = list(res.sources)
        self.cfc_pb_cb["values"] = list(res.phase_bands)
        self.cfc_ab_cb["values"] = list(res.amp_bands)
        for var, vals in ((self.cfc_src, list(res.sources)), (self.cfc_pb, list(res.phase_bands)), (self.cfc_ab, list(res.amp_bands))):
            if var.get() not in vals:
                var.set(vals[0])
        self.log("=== Cross-frequency coupling done ===")
        self.nb.select(6)
        self.draw_cfc()

    def draw_cfc(self):
        res = self.cfc_result
        if res is None:
            return
        v, s = self.cfc_view.get(), self.cfc_src.get()
        if v == CFC_VIEWS[0]:
            ea.plot_cfc_mi(self.cfc_fig, res, s)
        elif v == CFC_VIEWS[1]:
            ea.plot_cfc_profile(self.cfc_fig, res, s, self.cfc_pb.get(), self.cfc_ab.get())
        elif v == CFC_VIEWS[2]:
            ea.plot_comodulogram(self.cfc_fig, res, s)
        elif v == CFC_VIEWS[3]:
            ea.plot_cfc_phasefreq(self.cfc_fig, res, s)
        else:
            ea.plot_cfc_triggered(self.cfc_fig, res, s, self.cfc_pb.get() or None)
        self._show("cfc", f"cfc_{v.split('(')[0]}_{s}")
        f = self._f
        self._fill_tree(self.cfc_tree, [
            (r["label"], r["lfp_source"], r["phase_band"], r["amp_band"], f(r["mi"], ".5f"), f(r["mi_z"], ".2f"),
             f(r["mi_p_surr"], ".3g"), f(r["pref_phase_deg"], ".0f"), f(r["mvl_norm"], ".3f"), int(r["n_epochs_valid"]))
            for _, r in res.stats[res.stats["lfp_source"] == s].iterrows()])

    def export_cfc(self):
        if self.cfc_result is None:
            raise ValueError("Run the cross-frequency coupling first.")
        opts = self._ask_export("Export cross-frequency coupling")
        if opts:
            res = self.cfc_result
            self._export_async(opts, lambda o: ex.export_cfc(res, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_spec_tab(self):
        tab = self._new_tab(self.nb, "8. Spectrogram")
        self._note(tab, (
            "LFP power over time and frequency around every behaviour segment (needs 'behaviour epochs' on page 3). The LFP is "
            "notch-filtered on the ENTIRE recording; each segment is then cut out with the time you ask before / after its "
            "start (or end, or centre). dB and % are relative to the SAME segment's baseline window. Segments without enough "
            "recording before / after are skipped (the log says how many). A shorter window gives better time but coarser "
            "frequency resolution (resolution = 1 / window)."))
        f = ttk.LabelFrame(tab, text="Alignment and spectral settings")
        f.pack(fill="x", padx=8, pady=4)
        self.spec_lfp = tk.StringVar()
        self.spec_align = tk.StringVar(value=list(ALIGNS)[0])
        self.spec_pre, self.spec_post = tk.StringVar(value="5"), tk.StringVar(value="10")
        self.spec_win, self.spec_step = tk.StringVar(value="1"), tk.StringVar(value="0.1")
        self.spec_fmin, self.spec_fmax = tk.StringVar(value="1"), tk.StringVar(value="100")
        self.spec_notch_on, self.spec_notch = tk.BooleanVar(value=True), tk.StringVar(value="50")
        self.spec_b0, self.spec_b1 = tk.StringVar(), tk.StringVar()
        self.spec_r0, self.spec_r1 = tk.StringVar(), tk.StringVar()
        ttk.Label(f, text="LFP sources").grid(row=0, column=0, padx=4, sticky="w")
        ttk.Entry(f, textvariable=self.spec_lfp, width=20).grid(row=0, column=1, sticky="w")
        ttk.Label(f, text="Align to").grid(row=0, column=2, padx=4)
        self._combo(f, self.spec_align, list(ALIGNS), 0, 3, width=22)
        self._entry(f, "Seconds before", self.spec_pre, 0, 4, width=5)
        self._entry(f, "after", self.spec_post, 0, 6, width=5)
        self._entry(f, "Window (s)", self.spec_win, 1, 0, width=5)
        self._entry(f, "Step (s)", self.spec_step, 1, 2, width=5)
        self._entry(f, "Frequencies from (Hz)", self.spec_fmin, 1, 4, width=5)
        self._entry(f, "to", self.spec_fmax, 1, 6, width=5)
        ttk.Checkbutton(f, text="Notch at (Hz)", variable=self.spec_notch_on).grid(row=1, column=8, padx=4)
        ttk.Entry(f, textvariable=self.spec_notch, width=6).grid(row=1, column=9)
        self._entry(f, "Baseline window from (s)", self.spec_b0, 2, 0, width=5)
        self._entry(f, "to", self.spec_b1, 2, 2, width=5)
        self._entry(f, "Response window from (s)", self.spec_r0, 2, 4, width=5)
        self._entry(f, "to", self.spec_r1, 2, 6, width=5)
        ttk.Label(f, style="Hint.TLabel", text="Empty = baseline: all the time before 0, response: 0 to 'after'.").grid(
            row=3, column=0, columnspan=8, sticky="w", padx=4)
        bf = ttk.LabelFrame(tab, text="Bands for the band-power plots and statistics (Hz; empty name = skip)")
        bf.pack(fill="x", padx=8, pady=4)
        self.spec_band_vars = self._band_rows(bf, la.DEFAULT_BANDS)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run spectrogram", self.run_spec, action=True).pack(side="left")
        self.spec_view, self.spec_src = tk.StringVar(value=SPEC_VIEWS[0]), tk.StringVar()
        for var, vals, w, attr in ((self.spec_view, SPEC_VIEWS, 32, None), (self.spec_src, [], 10, "spec_src_cb")):
            cb = ttk.Combobox(run, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=6)
            cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_spec)())
            if attr:
                setattr(self, attr, cb)
        self._button(run, "Export results…", self.export_spec, action=True).pack(side="left", padx=8)
        self._plot_area(tab, "spec", ("label", "lfp", "band", "epochs", "change_dB", "SEM_dB", "change_%", "p_ttest", "p_wilcoxon"))

    def run_spec(self):
        self._need_mouse()
        wk = self._window_kwargs()
        b0, b1 = self._opt(self.spec_b0, "Baseline from"), self._opt(self.spec_b1, "Baseline to")
        r0, r1 = self._opt(self.spec_r0, "Response from"), self._opt(self.spec_r1, "Response to")
        pre = self.getf(self.spec_pre, "Before")
        kw = dict(lfp_sources=pl.parse_tokens(self.spec_lfp.get()), align=ALIGNS[self.spec_align.get()], pre_s=pre,
                  post_s=self.getf(self.spec_post, "After"), win_s=self.getf(self.spec_win, "Window"),
                  step_s=self.getf(self.spec_step, "Step"), fmin=self.getf(self.spec_fmin, "Frequency from"),
                  fmax=self.getf(self.spec_fmax, "Frequency to"),
                  notch_hz=self.getf(self.spec_notch, "Notch Hz") if self.spec_notch_on.get() else None,
                  bands=self._read_bands(self.spec_band_vars),
                  baseline=(b0, b1) if b0 is not None and b1 is not None else None,
                  response=(r0, r1) if r0 is not None and r1 is not None else None, **wk)
        md = self.mouse_dir
        self.log(f"=== Spectrogram: {md.name} (aligned to {kw['align']}) ===")
        self.run_async(lambda: ea.run_spectrogram(md, log=self.log, **kw), self._spec_done)

    def _spec_done(self, res):
        self.spec_result = res
        self.spec_src_cb["values"] = list(res.sources)
        if self.spec_src.get() not in res.sources:
            self.spec_src.set(list(res.sources)[0])
        self.log("=== Spectrogram done ===")
        self.nb.select(7)
        self.draw_spec()

    def draw_spec(self):
        res = self.spec_result
        if res is None:
            return
        v, s, fig = self.spec_view.get(), self.spec_src.get(), self.spec_fig
        if v == SPEC_VIEWS[0]:
            ea.plot_spectrogram(fig, res, s, "db")
        elif v == SPEC_VIEWS[1]:
            ea.plot_spectrogram(fig, res, s, "pct")
        elif v == SPEC_VIEWS[2]:
            ea.plot_spectrogram(fig, res, s, "abs")
        elif v == SPEC_VIEWS[3]:
            ea.plot_band_timecourse(fig, res, s, mode="db")
        elif v == SPEC_VIEWS[4]:
            ea.plot_band_timecourse(fig, res, s, mode="abs")
        else:
            ea.plot_band_change(fig, res, s)
        self._show("spec", f"spectrogram_{v.split('(')[0]}_{s}")
        f = self._f
        self._fill_tree(self.spec_tree, [
            (r["label"], r["lfp_source"], r["band"], int(r["n_epochs"]), f(r["change_db_mean"], ".2f"), f(r["change_db_sem"], ".2f"),
             f(r["change_pct_mean"], ".1f"), f(r["p_ttest"], ".3g"), f(r["p_wilcoxon"], ".3g"))
            for _, r in res.summary[res.summary["lfp_source"] == s].iterrows()])

    def export_spec(self):
        if self.spec_result is None:
            raise ValueError("Run the spectrogram first.")
        opts = self._ask_export("Export spectrogram")
        if opts:
            res = self.spec_result
            self._export_async(opts, lambda o: ex.export_spectrogram(res, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_acg_tab(self):
        tab = self._new_tab(self.nb, "9. Autocorrelogram / bursts")
        self._note(tab, (
            "Autocorrelogram (ACG) and bursting of every unit / group, from the spikes inside the epochs of page 3 (pairs of spikes "
            "are only counted inside the same epoch). Bursting: share of spikes with a neighbour closer than the burst limit, burst "
            "index of Royer, ISI CV / CV2. Theta rhythmicity of the spikes: theta index and peak of the ACG spectrum. For multiunit "
            "groups short intervals are normal (several neurons); look at single units to speak about bursting cells."))
        f = ttk.LabelFrame(tab, text="Settings")
        f.pack(fill="x", padx=8, pady=4)
        self.acg_gset = self._spike_set_row(f, 0)
        self.acg_vars = {k: tk.StringVar(value=str(v)) for k, v in dict(
            fine_max=50, fine_bin=1, wide_max=500, wide_bin=5, burst=6, refr=2, minsp=100, minep=20, th0=5, th1=10).items()}
        a = self.acg_vars
        self._entry(f, "Fine ACG ± (ms)", a["fine_max"], 1, 0, width=5)
        self._entry(f, "bin (ms)", a["fine_bin"], 1, 2, width=5)
        self._entry(f, "Wide ACG ± (ms)", a["wide_max"], 1, 4, width=5)
        self._entry(f, "bin (ms)", a["wide_bin"], 1, 6, width=5)
        self._entry(f, "Burst: interval below (ms)", a["burst"], 2, 0, width=5)
        self._entry(f, "Refractory limit (ms)", a["refr"], 2, 2, width=5)
        self._entry(f, "Min spikes (pooled)", a["minsp"], 2, 4, width=5)
        self._entry(f, "Min spikes per epoch", a["minep"], 2, 6, width=5)
        self._entry(f, "Theta band from (Hz)", a["th0"], 3, 0, width=5)
        self._entry(f, "to", a["th1"], 3, 2, width=5)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run autocorrelogram / bursting", self.run_acg, action=True).pack(side="left")
        self.acg_view, self.acg_group = tk.StringVar(value=ACG_VIEWS[0]), tk.StringVar(value="all")
        for var, vals, w, attr in ((self.acg_view, ACG_VIEWS, 32, None), (self.acg_group, ["all"], 16, "acg_group_cb")):
            cb = ttk.Combobox(run, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=6)
            cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_acg)())
            if attr:
                setattr(self, attr, cb)
        self._button(run, "Export results…", self.export_acg, action=True).pack(side="left", padx=8)
        ttk.Label(run, style="Hint.TLabel", text="(group: only for the autocorrelogram views)").pack(side="left")
        self._plot_area(tab, "acg", ("label", "group", "spikes", "rate_Hz", "burst_frac", "Royer_BI", "ISI_CV2", "refr_viol",
                                     "theta_index", "theta_peak_Hz"), 7)

    def run_acg(self):
        src = self._need_src()
        groups = self._groups_from(self.acg_gset)
        wk = self._window_kwargs()
        a, g = self.acg_vars, self.getf
        kw = dict(merge_ms=g(self.merge_var, "Merge window"), fine_max_ms=g(a["fine_max"], "Fine range"),
                  fine_bin_ms=g(a["fine_bin"], "Fine bin"), wide_max_ms=g(a["wide_max"], "Wide range"),
                  wide_bin_ms=g(a["wide_bin"], "Wide bin"), burst_isi_ms=g(a["burst"], "Burst limit"),
                  refractory_ms=g(a["refr"], "Refractory"), min_spikes=int(g(a["minsp"], "Min spikes")),
                  min_spikes_epoch=int(g(a["minep"], "Min spikes per epoch")),
                  theta_band=(g(a["th0"], "Theta from"), g(a["th1"], "Theta to")), **wk)
        md = self.mouse_dir
        self.log(f"=== Autocorrelogram / bursting: {src.mouse} ({len(groups)} groups, {wk['mode']}) ===")
        self.run_async(lambda: ea.run_acg(md, src, groups, log=self.log, **kw), self._acg_done)

    def _acg_done(self, res):
        self.acg_result = res
        self.acg_group_cb["values"] = ["all"] + list(res.groups)
        if self.acg_group.get() not in ["all"] + list(res.groups):
            self.acg_group.set("all")
        self.log("=== Autocorrelogram / bursting done ===")
        self.nb.select(8)
        self.draw_acg()

    def draw_acg(self):
        res = self.acg_result
        if res is None:
            return
        v, gsel, fig = self.acg_view.get(), self.acg_group.get(), self.acg_fig
        if v == ACG_VIEWS[0]:
            ea.plot_burst_metrics(fig, res)
        elif v == ACG_VIEWS[1]:
            ea.plot_burst_metrics(fig, res, ("rate_hz", "burst_rate_hz", "refr_viol", "theta_psd_ratio"))
        else:
            ea.plot_acg(fig, res, None if gsel == "all" else [gsel], "fine" if v == ACG_VIEWS[2] else "wide", max_groups=16)
        self._show("acg", f"acg_{v.split('(')[0]}_{gsel}")
        f = self._f
        st = res.stats
        self._fill_tree(self.acg_tree, [
            (r["label"], r["group"], int(r["n_spikes"]), f(r["rate_hz"], ".2f"), f(r["burst_frac"], ".3f"), f(r["royer_bi"], ".2f"),
             f(r["isi_cv2"], ".2f"), f(r["refr_viol"], ".3f"), f(r["theta_index"], ".3f"), f(r["theta_peak_hz"], ".1f"))
            for _, r in st.iterrows()])

    def export_acg(self):
        if self.acg_result is None:
            raise ValueError("Run the autocorrelogram / bursting analysis first.")
        opts = self._ask_export("Export autocorrelogram / bursting")
        if opts:
            res = self.acg_result
            self._export_async(opts, lambda o: ex.export_acg(res, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_track_tab(self):
        tab = self._new_tab(self.nb, "11. Tracking (DeepLabCut)")
        self._note(tab, (
            "Reads the DeepLabCut csv (one row per video frame), cuts it at the LED frame (the video fps and LED frame are the ones "
            "of page 3, so the tracking uses the same clock as the ephys: t = 0 at the LED), removes low-likelihood points and "
            "tracking jumps, fills short gaps, smooths, converts pixels to cm (from the arena size you type) and computes speed and "
            "head direction. Head vector = from the middle of the 'from' parts (e.g. the ears) to the 'to' part (the nose). "
            "Head direction: 0° = right in the video, 90° = up. IMPORTANT: if the mouse did not visit the whole arena, type the "
            "pixel coordinates of the walls (bounds), otherwise the scale is taken from the tracked extent."))
        f = ttk.LabelFrame(tab, text="Tracking file (DeepLabCut csv, or one column per coordinate: nose_x, nose_y, ...)")
        f.pack(fill="x", padx=8, pady=4)
        self.dlc_var = tk.StringVar()
        ttk.Entry(f, textvariable=self.dlc_var, width=80).grid(row=0, column=0, columnspan=4, sticky="we", padx=4, pady=3)
        self._button(f, "Browse…", self.browse_dlc).grid(row=0, column=4, padx=4)
        self._button(f, "Read file", self.read_dlc_file).grid(row=0, column=5, padx=4)
        self.dlc_info_var = tk.StringVar(value="No file read.")
        ttk.Label(f, textvariable=self.dlc_info_var, style="Hint.TLabel").grid(row=1, column=0, columnspan=6, sticky="w", padx=4)
        g = ttk.LabelFrame(tab, text="Body parts, arena and cleaning")
        g.pack(fill="x", padx=8, pady=4)
        v = self.trk_vars = {k: tk.StringVar(value=str(x)) for k, x in dict(
            pos="", hf1="", hf2="(none)", ht1="", ht2="(none)", w=60, h=60, bx0="", bx1="", by0="", by1="", border="", lik=spa.DEFAULT_LIK_THR,
            gap=spa.DEFAULT_MAX_GAP_S, sm=spa.DEFAULT_SMOOTH_S, vmax=spa.DEFAULT_MAX_SPEED, hmin=spa.DEFAULT_MIN_HEAD_CM).items()}
        self.trk_cbs = []
        for r_, (lab, key) in enumerate((("Follow body part", "pos"), ("Head vector from", "hf1"), ("… and (optional)", "hf2"),
                                         ("Head vector to", "ht1"), ("… and (optional)", "ht2"))):
            ttk.Label(g, text=lab).grid(row=r_ % 3, column=(r_ // 3) * 2, sticky="w", padx=4, pady=3)
            cb = self._combo(g, v[key], [], r_ % 3, (r_ // 3) * 2 + 1, width=16)
            self.trk_cbs.append((key, cb))
        self._entry(g, "Arena width (cm)", v["w"], 0, 4, width=6)
        self._entry(g, "Arena height (cm)", v["h"], 1, 4, width=6)
        ttk.Label(g, text="Walls in the video, px (optional): x from / to, y from / to").grid(row=2, column=4, columnspan=2, sticky="w", padx=4)
        for i, k in enumerate(("bx0", "bx1", "by0", "by1")):
            ttk.Entry(g, textvariable=v[k], width=6).grid(row=2, column=6 + i, padx=2)
        ttk.Label(g, text="Border (px): x,y; x,y; …").grid(row=4, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(g, textvariable=v["border"], width=60).grid(row=4, column=1, columnspan=5, sticky="we", padx=4)
        self._button(g, "Draw border…", self.draw_border).grid(row=4, column=6, columnspan=2, padx=4)
        self._button(g, "Clear", lambda: v["border"].set("")).grid(row=4, column=8, padx=2)
        ttk.Label(g, style="Hint.TLabel", text="points outside the border are discarded (and the border defines the arena if no walls are typed)").grid(
            row=5, column=0, columnspan=9, sticky="w", padx=4)
        self._entry(g, "Min likelihood", v["lik"], 3, 0, width=6)
        self._entry(g, "Fill gaps up to (s)", v["gap"], 3, 2, width=6)
        self._entry(g, "Smoothing σ (s)", v["sm"], 3, 4, width=6)
        self._entry(g, "Max speed (cm/s)", v["vmax"], 3, 6, width=6)
        self._entry(g, "Min head vector (cm)", v["hmin"], 3, 8, width=6)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Process tracking", self.run_tracking, action=True).pack(side="left")
        self.trk_view = tk.StringVar(value=TRACK_VIEWS[0])
        cb = ttk.Combobox(run, textvariable=self.trk_view, values=TRACK_VIEWS, state="readonly", width=28)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_tracking)())
        self.trk_t0 = tk.StringVar(value="0")
        ttk.Label(run, text="Time course from (s)").pack(side="left", padx=(8, 2))
        ttk.Entry(run, textvariable=self.trk_t0, width=7).pack(side="left")
        self._button(run, "Redraw", self.draw_tracking).pack(side="left", padx=4)
        self._button(run, "Export tracking…", self.export_tracking, action=True).pack(side="left", padx=8)
        self._plot_area(tab, "trk", ("body_part", "likelihood_ok_%", "jumps_removed", "valid_%", "longest_gap_s"), 7)

    def draw_border(self):
        d = getattr(self, "dlc", None)
        if d is None:
            self.read_dlc_file()
            d = self.dlc
        part = self.trk_vars["pos"].get() or next(iter(d.parts))
        p = d.parts[part]
        ok = (p["lik"] >= self.getf(self.trk_vars["lik"], "Min likelihood")) & np.isfinite(p["x"]) & np.isfinite(p["y"])
        x, y = p["x"][ok], p["y"][ok]
        step = max(1, len(x) // 20000)
        win = tk.Toplevel(self)
        win.title("Arena border: left click = add a corner, right click = remove the last one")
        fig = Figure(figsize=(7, 7))
        ax = fig.add_subplot(111)
        ax.scatter(x[::step], y[::step], s=1, color="0.4")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{part}: all points with likelihood above the threshold", fontsize=9)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        pts = spa.parse_border(self.trk_vars["border"].get()) or []
        line, = ax.plot([], [], "r.-")

        def refresh():
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            line.set_data(xs + xs[:1], ys + ys[:1])
            canvas.draw_idle()

        def click(e):
            if e.inaxes is not ax:
                return
            if e.button == 1:
                pts.append((round(float(e.xdata), 1), round(float(e.ydata), 1)))
            elif e.button == 3 and pts:
                pts.pop()
            refresh()

        def done():
            self.trk_vars["border"].set("; ".join(f"{a:g},{b:g}" for a, b in pts))
            win.destroy()

        canvas.mpl_connect("button_press_event", click)
        ttk.Button(win, text="Use this border", command=done).pack(pady=4)
        refresh()

    def browse_dlc(self):
        init = str(self.mouse_dir) if getattr(self, "mouse_dir", None) else None
        p = filedialog.askopenfilename(title="Tracking csv", initialdir=init, filetypes=[("csv", "*.csv"), ("all", "*.*")])
        if p:
            self.dlc_var.set(p)
            self.read_dlc_file()

    def read_dlc_file(self):
        p = self.dlc_var.get().strip()
        if not p:
            self._need_mouse()
            found = spa.find_dlc_csv(self.mouse_dir)
            if found is None:
                raise ValueError("Select the tracking csv (Browse…).")
            p = str(found)
            self.dlc_var.set(p)
        d = spa.read_tracking(p)
        self.dlc = d
        guess = spa.guess_parts(d.names)
        opts = d.names
        for key, cb in self.trk_cbs:
            cb["values"] = opts if key in ("pos", "hf1", "ht1") else ["(none)"] + opts
        v = self.trk_vars
        v["pos"].set(guess["position"])
        hf = guess["head_from"] + ["(none)"]
        v["hf1"].set(hf[0] if hf[0] != "(none)" else opts[0])
        v["hf2"].set(hf[1] if len(hf) > 1 else "(none)")
        v["ht1"].set(guess["head_to"][0])
        v["ht2"].set("(none)")
        self.dlc_info_var.set(f"{Path(p).name}: {len(d.frames)} frames ({len(d.frames) / self.getf(self.fps_var, 'fps') / 60:.2f} min at "
                              f"{self.fps_var.get()} fps), body parts: {', '.join(d.names)}; model {d.model}")
        self.log(f"Tracking file read: {p}")

    def run_tracking(self):
        d = getattr(self, "dlc", None)
        if d is None:
            self.read_dlc_file()
            d = self.dlc
        v, g = self.trk_vars, self.getf
        pick = lambda *ks: [v[k].get() for k in ks if v[k].get() not in ("", "(none)")]
        bounds = [g(v[k], k, True) for k in ("bx0", "bx1", "by0", "by1")]
        if any(b is not None for b in bounds) and any(b is None for b in bounds):
            raise ValueError("Type all four wall coordinates (or none).")
        led = self._led_frame()
        if led is None:
            self.log("WARNING: no LED frame on page 1: the csv will NOT be cut.")
        kw = dict(fps=g(self.fps_var, "fps"), led_frame=led, position_part=v["pos"].get(), head_from=pick("hf1", "hf2"),
                  head_to=pick("ht1", "ht2"), arena_w_cm=g(v["w"], "Arena width", True), arena_h_cm=g(v["h"], "Arena height", True),
                  bounds_px=None if bounds[0] is None else bounds, border_px=spa.parse_border(v["border"].get()), lik_thr=g(v["lik"], "Min likelihood"),
                  max_gap_s=g(v["gap"], "Gap"), smooth_s=g(v["sm"], "Smoothing"), hd_smooth_s=g(v["sm"], "Smoothing"),
                  max_speed_cm_s=g(v["vmax"], "Max speed"), min_head_cm=g(v["hmin"], "Min head vector"),
                  mouse=self.mouse_dir.name if getattr(self, "mouse_dir", None) else "")
        if led is not None and getattr(self, "mouse_dir", None):
            kw["clock"] = core.load_video_clock(self.mouse_dir, kw["fps"], led, log=self.log)
        if self.mode_var.get() == "interval":
            kw["t_range"] = spa.interval_to_t_range((g(self.iv_start_var, "Start", True), g(self.iv_end_var, "End", True)),
                                                    TIME_REFS[self.iv_ref_var.get()], led, kw["fps"], kw.get("clock"))
            self.log(f"Tracking restricted to the interval of page 3: {kw['t_range']} s since the LED")
        self.log("=== Tracking ===")
        self.run_async(lambda: spa.process_tracking(d, log=self.log, **kw), self._tracking_done)

    def _tracking_done(self, tr):
        self.track = tr
        self.spa_result = None
        for w in tr.warnings:
            self.log("WARNING: " + w)
        self.log("=== Tracking done ===")
        self.nb.select(10)
        self.draw_tracking()

    def draw_tracking(self):
        tr = getattr(self, "track", None)
        if tr is None:
            return
        v = self.trk_view.get()
        if v == TRACK_VIEWS[0]:
            spa.plot_trajectory(self.trk_fig, tr)
        elif v == TRACK_VIEWS[1]:
            spa.plot_head_direction(self.trk_fig, tr)
        else:
            spa.plot_kinematics(self.trk_fig, tr, self.getf(self.trk_t0, "Time", True) or None, 120.0)
        self._show("trk", f"tracking_{v.split(' ')[0]}")
        self._fill_tree(self.trk_tree, [(r["body_part"], f"{r['pct_likelihood_ok']:.1f}", int(r["n_jumps_removed"]),
                                         f"{r['pct_valid_after_interp']:.1f}", f"{r['longest_gap_s']:.2f}") for _, r in tr.qc.iterrows()])

    def export_tracking(self):
        tr = getattr(self, "track", None)
        if tr is None:
            raise ValueError("Process the tracking first.")
        opts = self._ask_export("Export tracking")
        if opts:
            self._export_async(opts, lambda o: ex.export_tracking(tr, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_spatial_tab(self):
        tab = self._new_tab(self.nb, "12. Spatial firing")
        self._note(tab, (
            "Place cells and head direction cells. Needs the tracking (page 11) and spikes. Uses the windows of page 3 (whole "
            "recording, interval, or behaviour epochs), only frames with a valid position and speed above the minimum. PLACE: "
            "rate map = spikes / time spent, both smoothed; spatial information (bits/spike), sparsity, fields, split-half stability. "
            "HEAD DIRECTION: tuning curve, preferred direction, MVL of the tuning curve. Significance: the spike train is shifted in "
            "time against the behaviour (spike count and bursting kept). For a sorted unit this is a real cell-level analysis; a "
            "multiunit group mixes neurons and will rarely look like a single place cell."))
        f = ttk.LabelFrame(tab, text="Settings")
        f.pack(fill="x", padx=8, pady=4)
        self.spa_gset = self._spike_set_row(f, 0)
        self.spa_vars = {k: tk.StringVar(value=str(x)) for k, x in dict(
            bin=spa.DEFAULT_BIN_CM, sm=spa.DEFAULT_SMOOTH_CM, occ=spa.DEFAULT_MIN_OCC_S, spd=spa.DEFAULT_SPEED_MIN,
            hbin=spa.DEFAULT_HD_BIN, hsm=spa.DEFAULT_HD_SMOOTH, minsp=spa.DEFAULT_MIN_SPIKES, nsur=spa.DEFAULT_N_SURR,
            shift=spa.DEFAULT_MIN_SHIFT_S, alpha=spa.DEFAULT_ALPHA, peak=spa.DEFAULT_MIN_PEAK_HZ, blk=spa.DEFAULT_STAB_BLOCK_S,
            dbin=spa.DEFAULT_DECODE_BIN_S).items()}
        s = self.spa_vars
        self._entry(f, "Bin (cm)", s["bin"], 1, 0, width=5)
        self._entry(f, "Smoothing σ (cm)", s["sm"], 1, 2, width=5)
        self._entry(f, "Min time in a bin (s)", s["occ"], 1, 4, width=5)
        self._entry(f, "Min speed (cm/s)", s["spd"], 1, 6, width=5)
        self._entry(f, "Direction bin (°)", s["hbin"], 2, 0, width=5)
        self._entry(f, "Direction smoothing σ (°)", s["hsm"], 2, 2, width=5)
        self._entry(f, "Min spikes", s["minsp"], 2, 4, width=5)
        self._entry(f, "Shuffles", s["nsur"], 2, 6, width=5)
        self._entry(f, "Min shift (s)", s["shift"], 3, 0, width=5)
        self._entry(f, "FDR level (q)", s["alpha"], 3, 2, width=5)
        self._entry(f, "Place cell: min peak rate (Hz)", s["peak"], 3, 4, width=5)
        self._entry(f, "Stability / CV block (s)", s["blk"], 3, 6, width=5)
        self._entry(f, "Decoding bin (s)", s["dbin"], 4, 0, width=5)
        self.spa_place, self.spa_hd, self.spa_dec = tk.BooleanVar(value=True), tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Place analysis", variable=self.spa_place).grid(row=4, column=2, columnspan=2, sticky="w", padx=4)
        ttk.Checkbutton(f, text="Head direction analysis", variable=self.spa_hd).grid(row=4, column=4, columnspan=2, sticky="w", padx=4)
        ttk.Checkbutton(f, text="Population decoding (>= 5 units)", variable=self.spa_dec).grid(row=4, column=6, columnspan=3, sticky="w", padx=4)
        ttk.Label(f, style="Hint.TLabel", justify="left", text=(
            "Place cell = spatial information (shuffle p, FDR-corrected over the units of the label) AND split-half stability (shuffle p) AND "
            "peak rate. Head direction cell = MVL of the tuning curve (FDR) AND stable tuning. With U units the smallest FDR-corrected p needs "
            "at least U / q shuffles (e.g. 20 units, q = 0.05: 400). Stability blocks are also used to cross-validate the decoder.")).grid(
            row=5, column=0, columnspan=10, sticky="w", padx=4)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run spatial analysis", self.run_spatial, action=True).pack(side="left")
        self.spa_view, self.spa_label, self.spa_group = tk.StringVar(value=SPATIAL_VIEWS[0]), tk.StringVar(), tk.StringVar()
        for var, vals, w, attr in ((self.spa_view, SPATIAL_VIEWS, 30, None), (self.spa_label, [], 14, "spa_label_cb"),
                                   (self.spa_group, [], 16, "spa_group_cb")):
            cb = ttk.Combobox(run, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=6)
            cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_spatial)())
            if attr:
                setattr(self, attr, cb)
        self._button(run, "Export results…", self.export_spatial, action=True).pack(side="left", padx=8)
        ttk.Label(run, style="Hint.TLabel", text="(label and group: for the maps and single-unit views)").pack(side="left")
        run2 = ttk.Frame(tab)
        run2.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(run2, text="Rate maps:").pack(side="left")
        self.spa_scale = tk.StringVar(value=list(spa.RATE_SCALES)[0])
        cb = ttk.Combobox(run2, textvariable=self.spa_scale, values=list(spa.RATE_SCALES), state="readonly", width=40)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_spatial)())
        self._plot_area(tab, "spa", ("label", "group", "cell_type", "spikes", "rate_Hz", "peak_Hz", "info_b/sp", "q_info", "sparsity",
                                     "stab_r", "p_stab", "MVL", "pref_dir", "q_MVL", "speed_r"), 8)

    def run_spatial(self):
        tr = getattr(self, "track", None)
        if tr is None:
            raise ValueError("Process the tracking first (page 11).")
        src = self._need_src()
        groups = self._groups_from(self.spa_gset)
        wk = self._window_kwargs()
        s, g = self.spa_vars, self.getf
        if not (self.spa_place.get() or self.spa_hd.get()):
            raise ValueError("Choose place and / or head direction analysis.")
        kw = dict(merge_ms=g(self.merge_var, "Merge window"), bin_cm=g(s["bin"], "Bin"), smooth_cm=g(s["sm"], "Smoothing"),
                  min_occ_s=g(s["occ"], "Min time"), speed_min_cm_s=g(s["spd"], "Min speed"), hd_bin_deg=g(s["hbin"], "Direction bin"),
                  hd_smooth_deg=g(s["hsm"], "Direction smoothing"), min_spikes=int(g(s["minsp"], "Min spikes")),
                  n_surrogates=int(g(s["nsur"], "Shuffles")), min_shift_s=g(s["shift"], "Min shift"),
                  alpha=g(s["alpha"], "FDR level"), min_peak_hz=g(s["peak"], "Min peak rate"), stab_block_s=g(s["blk"], "Stability block"),
                  decode_bin_s=g(s["dbin"], "Decoding bin"), do_decode=self.spa_dec.get(),
                  do_place=self.spa_place.get(), do_hd=self.spa_hd.get(), **wk)
        md = self.mouse_dir
        self.log(f"=== Spatial firing: {src.mouse} ({len(groups)} groups, {wk['mode']}) ===")
        self.run_async(lambda: spa.run_spatial(md, src, groups, tr, log=self.log, **kw), self._spatial_done)

    def _spatial_done(self, res):
        self.spa_result = res
        labs = sorted(res.stats["label"].unique())
        self.spa_label_cb["values"] = labs
        self.spa_group_cb["values"] = list(res.groups)
        if self.spa_label.get() not in labs:
            self.spa_label.set(labs[0])
        if self.spa_group.get() not in res.groups:
            self.spa_group.set(next(iter(res.groups)))
        self.log("=== Spatial firing done ===")
        self.nb.select(11)
        self.draw_spatial()

    def draw_spatial(self):
        res = getattr(self, "spa_result", None)
        if res is None:
            return
        v, lab, grp, fig = self.spa_view.get(), self.spa_label.get(), self.spa_group.get(), self.spa_fig
        if v == SPATIAL_VIEWS[0]:
            spa.plot_rate_maps(fig, res, lab, scale=self.spa_scale.get())
        elif v == SPATIAL_VIEWS[1]:
            spa.plot_hd_tuning(fig, res, lab)
        elif v == SPATIAL_VIEWS[2]:
            spa.plot_spatial_metrics(fig, res, "place")
        elif v == SPATIAL_VIEWS[3]:
            spa.plot_spatial_metrics(fig, res, "hd")
        elif v == SPATIAL_VIEWS[4]:
            spa.plot_spatial_metrics(fig, res, "place", by="region")
        elif v == SPATIAL_VIEWS[5]:
            spa.plot_spatial_metrics(fig, res, "hd", by="region")
        elif v == SPATIAL_VIEWS[6]:
            spa.plot_place_unit(fig, res, grp, lab, scale=self.spa_scale.get())
        elif v == SPATIAL_VIEWS[7]:
            spa.plot_hd_unit(fig, res, grp, lab)
        elif v == SPATIAL_VIEWS[8]:
            spa.plot_remapping(fig, res)
        else:
            spa.plot_decoding(fig, res, lab)
        self._show("spa", f"spatial_{v.split(':')[0].split(' ')[0]}_{lab}")
        f = self._f
        rows = []
        for _, r in res.stats.iterrows():
            rows.append((r["label"], r["group"], r.get("cell_type", ""), int(r["n_spikes_place"]), f(r.get("mean_rate_hz"), ".2f"), f(r.get("peak_rate_hz"), ".1f"),
                         f(r.get("info_bits_spike"), ".3f"), f(r.get("info_q"), ".3g"), f(r.get("sparsity"), ".2f"), f(r.get("stability"), ".2f"),
                         f(r.get("stab_p_surr"), ".3g"), f(r.get("mvl"), ".3f"), f(r.get("pref_dir_deg"), ".0f"), f(r.get("mvl_q"), ".3g"),
                         f(r.get("speed_score"), ".2f")))
        self._fill_tree(self.spa_tree, rows)

    def export_spatial(self):
        res = getattr(self, "spa_result", None)
        if res is None:
            raise ValueError("Run the spatial analysis first.")
        opts = self._ask_export("Export spatial firing")
        if opts:
            self._export_async(opts, lambda o: ex.export_spatial(res, o["folder"], o["figures"], o["pdf"], log=self.log, rate_scale=self.spa_scale.get()))

    def _build_group_tab(self):
        tab = self._new_tab(self.nb, "14. Group analysis")
        self._note(tab, (
            "Several mice. Master folder = one folder per mouse (a, b, c ...), each containing the exports made with this suite "
            "(folders '<recording>_<analysis>_<date>' with 'for_coding'). The exports are merged into ONE dataset (columns mouse, "
            "group, label = epoch label are added) and analysed with the MOUSE as unit: units / channels / windows are averaged "
            "inside each mouse first. Tests: group vs group per label, label vs label paired by mouse, group x label, against "
            "chance/reference; permutation p on mouse means, BH-FDR per metric. Behaviour (distance, speed, time moving, centre, "
            "coverage, turning) comes from the tracking export, per epoch label when epochs are present in the other exports. "
            "Group names: edit the table below ('mouse,group' per line) or put a groups.csv in the master folder."))
        f = ttk.LabelFrame(tab, text="Master folder")
        f.pack(fill="x", padx=8, pady=4)
        self.grp_dir = tk.StringVar()
        ttk.Entry(f, textvariable=self.grp_dir, width=70).grid(row=0, column=0, padx=4, pady=3, sticky="w")
        self._button(f, "Browse…", self.grp_browse).grid(row=0, column=1, padx=4)
        self._button(f, "Scan folder", self.grp_scan, action=True).grid(row=0, column=2, padx=4)
        self.grp_which = tk.StringVar(value="latest export of each analysis")
        ttk.Combobox(f, textvariable=self.grp_which, state="readonly", width=34,
                     values=["latest export of each analysis", "all exports (adds a 'variant' column)"]).grid(row=0, column=3, padx=4)
        ttk.Label(f, text="Mouse -> group (one 'mouse,group' per line)").grid(row=1, column=0, sticky="w", padx=4)
        self.grp_text = tk.Text(f, height=5, width=40)
        self.grp_text.grid(row=2, column=0, sticky="w", padx=4, pady=2)
        self.grp_info = tk.StringVar(value="No folder scanned.")
        ttk.Label(f, textvariable=self.grp_info, style="Hint.TLabel", justify="left", wraplength=700).grid(row=2, column=1, columnspan=3, sticky="w", padx=8)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Merge and analyse", self.grp_run, action=True).pack(side="left")
        self.grp_view = tk.StringVar(value="Overview (effect sizes)")
        self.grp_view_cb = ttk.Combobox(run, textvariable=self.grp_view, values=["Overview (effect sizes)"], state="readonly", width=60)
        self.grp_view_cb.pack(side="left", padx=6)
        self.grp_view_cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.grp_draw)())
        self._button(run, "Export dataset + results…", self.grp_export, action=True).pack(side="left", padx=8)
        self._plot_area(tab, "grp", ("test", "group A", "group B", "label A", "label B", "n A", "n B", "mean A", "mean B", "effect", "p", "q_FDR"), 8)

    def grp_browse(self):
        d = filedialog.askdirectory(title="Master folder (contains one folder per mouse)")
        if d:
            self.grp_dir.set(d)
            self.guard(self.grp_scan)()

    def _grp_groups(self):
        out = {}
        for line in self.grp_text.get("1.0", "end").splitlines():
            if "," in line:
                m, g = (x.strip() for x in line.split(",", 1))
                if m and g:
                    out[m] = g
        return out

    def grp_scan(self):
        d = self.grp_dir.get().strip()
        if not d or not Path(d).is_dir():
            raise ValueError("Choose the master folder.")
        idx = grp.find_exports(d)
        if idx.empty:
            raise ValueError("No exports found: each mouse folder must contain the export folders of this suite.")
        mice = sorted(idx["mouse"].unique())
        known = {**{m: "all" for m in mice}, **grp.read_groups_file(d), **self._grp_groups()}
        self.grp_text.delete("1.0", "end")
        self.grp_text.insert("1.0", "\n".join(f"{m},{known.get(m, 'all')}" for m in mice))
        summ = idx.groupby("mouse")["analysis"].agg(lambda s: ", ".join(sorted(set(s))))
        self.grp_info.set("\n".join(f"{m}: {a}" for m, a in summ.items()))
        self.log(f"Found {len(idx)} exports in {len(mice)} mice.")

    def grp_run(self):
        d = self.grp_dir.get().strip()
        if not d or not Path(d).is_dir():
            raise ValueError("Choose the master folder.")
        groups = self._grp_groups()
        which = "all" if self.grp_which.get().startswith("all") else "latest"
        self.log("=== Group analysis ===")
        self.run_async(lambda: grp.analyse(grp.collect(d, groups, which, log=self.log), log=self.log), self._grp_done)

    def _grp_done(self, res):
        self.grp_result = res
        vals = ["Overview (effect sizes)"] + [f"{k}: {t}" for k, t in res.titles.items()]
        if ("spatial_firing", "place_maps") in res.col.tables:
            vals += [GRP_MAPS_NORM, GRP_MAPS_RAW]
        if ("lfp_power", "spectra_mean") in res.col.tables:
            vals.append(GRP_SPECTRA)
        self.grp_view_cb["values"] = vals
        self.grp_view.set(vals[0])
        for w in res.warnings[:15]:
            self.log("  ! " + w)
        self.log("=== Group analysis done ===")
        self.nb.select(13)
        self.grp_draw()

    def grp_draw(self):
        res = getattr(self, "grp_result", None)
        if res is None:
            return
        v, fig = self.grp_view.get(), self.grp_fig
        mid = None
        if v.startswith("Overview"):
            grp.plot_overview(fig, res)
        elif v in (GRP_MAPS_NORM, GRP_MAPS_RAW):
            grp.plot_group_place_maps(fig, res, "norm" if v == GRP_MAPS_NORM else "raw")
        elif v == GRP_SPECTRA:
            grp.plot_group_spectra(fig, res)
        else:
            mid = v.split(":")[0]
            grp.plot_metric(fig, res, mid)
        self._show("grp", f"group_{mid or 'overview'}")
        t = res.tests
        rows = []
        if t is not None and len(t):
            sub = t if mid is None else t[t["metric"] == mid]
            f = self._f
            for _, r in sub.head(400).iterrows():
                rows.append((r["test"], r["mouse_group_a"], r["mouse_group_b"], r["label_a"], r["label_b"], int(r["n_a"]), int(r["n_b"]),
                             f(r["mean_a"], ".4g"), f(r["mean_b"], ".4g"), f(r["effect"], ".2f"), f(r["p"], ".3g"), f(r["q_fdr"], ".3g")))
        self._fill_tree(self.grp_tree, rows)

    def grp_export(self):
        res = getattr(self, "grp_result", None)
        if res is None:
            raise ValueError("Run the group analysis first.")
        opts = self._ask_export("Export group dataset and analysis")
        if opts:
            self._export_async(opts, lambda o: ex.export_group(res, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_traj_tab(self):
        tab = self._new_tab(self.nb, "13. Neural trajectories")
        self._note(tab, (
            "Population activity as a path in a low-dimensional space, and how it relates to behaviour. CYCLE-LOCKED: the population response in the phase of an LFP oscillation (e.g. theta) is a loop in PC space; loops of successive stages "
            "(parts of the epoch, or running-speed classes) are stacked (helical) or on top of each other (elliptical); tangling, divergence, subspace "
            "overlap and response distance, each with an odd/even-cycle noise floor. The other views use continuous trajectories. Spikes of the chosen units are "
            "binned, smoothed, square-rooted and z-scored; PCA is fitted on all analysed bins of all labels (one shared space). Uses the "
            "windows of page 3. The tracking (page 11) is optional: with it the trajectory is coloured by speed / position / head direction "
            "and behaviour is decoded from the population with blocked cross-validation (null: behaviour shifted in time). Single sorted "
            "units are strongly recommended (at least 3, better 10+). Leading components often follow speed or arousal: check the "
            "'Neural vs running speed' and 'speed-matched' results before interpreting a difference between labels."))
        f = ttk.LabelFrame(tab, text="Settings")
        f.pack(fill="x", padx=8, pady=4)
        self.traj_gset = self._spike_set_row(f, 0)
        self.traj_vars = {k: tk.StringVar(value=str(x)) for k, x in dict(
            bin=tj.DEFAULT_BIN_S, sm=tj.DEFAULT_SMOOTH_S, minhz=tj.DEFAULT_MIN_RATE_HZ, var=tj.DEFAULT_VAR_TARGET, dims="",
            minb=tj.DEFAULT_MIN_EPOCH_BINS, nsh=tj.DEFAULT_N_SHUFFLE, blk=tj.DEFAULT_CV_BLOCK_S, lag=tj.DEFAULT_MAX_LAG_S,
            pre=2.0, post=8.0).items()}
        v = self.traj_vars
        self._entry(f, "Bin (s)", v["bin"], 1, 0, width=5)
        self._entry(f, "Smoothing σ (s)", v["sm"], 1, 2, width=5)
        self._entry(f, "Min rate (Hz)", v["minhz"], 1, 4, width=5)
        self._entry(f, "Variance target", v["var"], 1, 6, width=5)
        self._entry(f, "Components (empty = auto)", v["dims"], 2, 0, width=5)
        self._entry(f, "Min bins per epoch", v["minb"], 2, 2, width=5)
        self._entry(f, "Shuffles", v["nsh"], 2, 4, width=5)
        self._entry(f, "CV block (s)", v["blk"], 2, 6, width=5)
        self._entry(f, "Max lag (s)", v["lag"], 3, 0, width=5)
        self._entry(f, "Aligned: before (s)", v["pre"], 3, 2, width=5)
        self._entry(f, "after (s)", v["post"], 3, 4, width=5)
        self.traj_cyc = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Cycle-locked trajectories", variable=self.traj_cyc).grid(row=4, column=0, columnspan=3, sticky="w", padx=4)
        self.traj_cvars = {k: tk.StringVar(value=str(x)) for k, x in dict(src="", lo=6.0, hi=10.0, ns=5, nph=24, soft=1.0, minc=30).items()}
        c = self.traj_cvars
        self._entry(f, "LFP source", c["src"], 5, 0, width=8)
        self._entry(f, "Cycle band low (Hz)", c["lo"], 5, 2, width=5)
        self._entry(f, "high (Hz)", c["hi"], 5, 4, width=5)
        self._entry(f, "Stages", c["ns"], 5, 6, width=5)
        self._entry(f, "Phase bins", c["nph"], 6, 0, width=5)
        self._entry(f, "Soft-norm (Hz)", c["soft"], 6, 2, width=5)
        self._entry(f, "Min cycles / stage", c["minc"], 6, 4, width=5)
        self.traj_stage = tk.StringVar(value="auto")
        ttk.Label(f, text="Stages by").grid(row=6, column=6, sticky="e")
        ttk.Combobox(f, textvariable=self.traj_stage, values=["auto", "epoch_time", "time", "speed"], state="readonly", width=10).grid(row=6, column=7, sticky="w", padx=4)
        ttk.Label(f, style="Hint.TLabel", justify="left", text=(
            "Cycle = one cycle of the LFP band (trough to trough). Stages = consecutive parts of each epoch (epoch_time), of the recording (time) or "
            "running-speed classes (speed). Spikes are put in phase bins; every (label, stage) is one loop in PC space.")).grid(row=7, column=0, columnspan=10, sticky="w", padx=4)
        self.traj_align = tk.StringVar(value="start")
        ttk.Label(f, text="Align to").grid(row=3, column=6, sticky="e")
        ttk.Combobox(f, textvariable=self.traj_align, values=["start", "end", "center"], state="readonly", width=8).grid(row=3, column=7, sticky="w", padx=4)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run trajectories", self.run_traj, action=True).pack(side="left")
        self.traj_view = tk.StringVar(value=TRAJ_VIEWS[0])
        cb = ttk.Combobox(run, textvariable=self.traj_view, values=TRAJ_VIEWS, state="readonly", width=40)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_traj)())
        self._button(run, "Export results…", self.export_traj, action=True).pack(side="left", padx=8)
        self._plot_area(tab, "traj", ("label", "epoch", "start_s", "bins", "neural_speed", "path_len/s", "dispersion", "tangling", "run_speed"), 6)

    def run_traj(self):
        src = self._need_src()
        groups = self._groups_from(self.traj_gset)
        wk = self._window_kwargs()
        v, g = self.traj_vars, self.getf
        dims = v["dims"].get().strip()
        kw = dict(merge_ms=g(self.merge_var, "Merge window"), bin_s=g(v["bin"], "Bin"), smooth_s=g(v["sm"], "Smoothing"),
                  min_rate_hz=g(v["minhz"], "Min rate"), var_target=g(v["var"], "Variance target"), n_dims=int(dims) if dims else None,
                  min_epoch_bins=int(g(v["minb"], "Min bins")), n_shuffle=int(g(v["nsh"], "Shuffles")), cv_block_s=g(v["blk"], "CV block"),
                  max_lag_s=g(v["lag"], "Max lag"), cycles=self.traj_cyc.get(), lfp_source=self.traj_cvars["src"].get().strip(),
                  cycle_band=(g(self.traj_cvars["lo"], "Band low"), g(self.traj_cvars["hi"], "Band high")),
                  n_stages=int(g(self.traj_cvars["ns"], "Stages")),
                  n_phase=int(g(self.traj_cvars["nph"], "Phase bins")), soft_norm_hz=g(self.traj_cvars["soft"], "Soft-norm"),
                  min_cycles_stage=int(g(self.traj_cvars["minc"], "Min cycles")), stage_by=self.traj_stage.get(),
                  pre_s=g(v["pre"], "Before"), post_s=g(v["post"], "After"), align=self.traj_align.get(), **wk)
        tr, md = getattr(self, "track", None), self.mouse_dir
        self.log(f"=== Neural trajectories: {src.mouse} ({len(groups)} groups, {wk['mode']}, tracking {'yes' if tr is not None else 'no'}) ===")
        self.run_async(lambda: tj.run_trajectories(md, src, groups, tr, log=self.log, **kw), self._traj_done)

    def _traj_done(self, res):
        self.traj_result = res
        self.log("=== Neural trajectories done ===")
        self.nb.select(12)
        self.draw_traj()

    def draw_traj(self):
        res = getattr(self, "traj_result", None)
        if res is None:
            return
        v, fig = self.traj_view.get(), self.traj_fig
        if v == TRAJ_VIEWS[0]:
            tj.plot_cycles(fig, res)
        elif v == TRAJ_VIEWS[1]:
            tj.plot_cycle_metrics(fig, res)
        elif v == TRAJ_VIEWS[2]:
            tj.plot_space(fig, res)
        elif v in TRAJ_VIEWS[3:7]:
            tj.plot_space(fig, res, ("speed", "x", "y", "hd")[TRAJ_VIEWS.index(v) - 3])
        elif v == TRAJ_VIEWS[7]:
            tj.plot_aligned(fig, res)
        elif v == TRAJ_VIEWS[8]:
            tj.plot_geometry(fig, res)
        else:
            tj.plot_behaviour(fig, res)
        self._show("traj", f"trajectories_{v.split(':')[0].split(' ')[0]}")
        f, rows = self._f, []
        for _, r in res.geometry.iterrows():
            rows.append((r["label"], int(r["epoch"]), f(r["start_s"], ".0f"), int(r["n_bins"]), f(r["neural_speed"], ".2f"),
                         f(r["path_length_per_s"], ".2f"), f(r["dispersion"], ".2f"), f(r["tangling"], ".1f"), f(r.get("running_speed_cm_s"), ".1f")))
        self._fill_tree(self.traj_tree, rows)

    def export_traj(self):
        res = getattr(self, "traj_result", None)
        if res is None:
            raise ValueError("Run the trajectories first.")
        opts = self._ask_export("Export neural trajectories")
        if opts:
            self._export_async(opts, lambda o: ex.export_trajectories(res, o["folder"], o["figures"], o["pdf"], log=self.log))

    def _build_pop_tab(self):
        tab = self._new_tab(self.nb, "10. Population / decoder")
        self._note(tab, (
            "Does the population of units (or multiunit groups) differ between behaviour labels? (needs 'behaviour epochs' and at "
            "least two labels on page 3.) Population vector = firing rate of every unit in an epoch. (1) Similarity of the vectors "
            "of the epochs with a permutation test; (2) a decoder (cross-validated: an epoch is never in both training and test) "
            "with balanced accuracy, AUC and a test against shuffled labels, and the weight of every unit; (3) decoding over time "
            "around the start / end of the segments. With few epochs the decoder is unstable: look at the permutation p, not only "
            "at the accuracy. Choose single units (top bar) for a real population analysis."))
        f = ttk.LabelFrame(tab, text="Population and decoder")
        f.pack(fill="x", padx=8, pady=4)
        self.pop_gset = self._spike_set_row(f, 0)
        self.pop_vars = {k: tk.StringVar(value=str(v)) for k, v in dict(
            bin="", minrate=0.05, folds=5, perm=200, pre=5, post=10, tbin=0.5, smooth=1, permt=50).items()}
        p = self.pop_vars
        self.pop_model = tk.StringVar(value=list(ea.MODELS)[0])
        self.pop_time = tk.BooleanVar(value=True)
        self.pop_align = tk.StringVar(value=list(ALIGNS)[0])
        ttk.Label(f, text="Classifier").grid(row=0, column=2, padx=4)
        self._combo(f, self.pop_model, list(ea.MODELS), 0, 3, width=22)
        self._entry(f, "Time bin inside epochs (s, empty = whole epoch)", p["bin"], 1, 0, width=5)
        self._entry(f, "Drop units below (Hz)", p["minrate"], 1, 4, width=5)
        self._entry(f, "Folds", p["folds"], 2, 0, width=5)
        self._entry(f, "Shuffles (p-value)", p["perm"], 2, 2, width=5)
        ttk.Checkbutton(f, text="Decoding over time", variable=self.pop_time).grid(row=3, column=0, sticky="w", padx=4)
        ttk.Label(f, text="align to").grid(row=3, column=1, sticky="e")
        self._combo(f, self.pop_align, list(ALIGNS), 3, 2, width=22)
        self._entry(f, "before (s)", p["pre"], 3, 4, width=5)
        self._entry(f, "after (s)", p["post"], 3, 6, width=5)
        self._entry(f, "bin (s)", p["tbin"], 4, 0, width=5)
        self._entry(f, "smooth over bins", p["smooth"], 4, 2, width=5)
        self._entry(f, "shuffles per bin", p["permt"], 4, 4, width=5)
        run = ttk.Frame(tab)
        run.pack(fill="x", padx=8, pady=6)
        self._button(run, "Run population / decoder", self.run_pop, action=True).pack(side="left")
        self.pop_view = tk.StringVar(value=POP_VIEWS[0])
        cb = ttk.Combobox(run, textvariable=self.pop_view, values=POP_VIEWS, state="readonly", width=26)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.guard(self.draw_pop)())
        self._button(run, "Export results…", self.export_pop, action=True).pack(side="left", padx=8)
        self.pop_info = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.pop_info, style="Info.TLabel", wraplength=1250, justify="left").pack(anchor="w", padx=10)
        self._plot_area(tab, "pop", ("unit", "region", "weight", "|weight|", "mean_rate_Hz"), 7)

    def run_pop(self):
        src = self._need_src()
        groups = self._groups_from(self.pop_gset)
        wk = self._window_kwargs()
        p, g = self.pop_vars, self.getf
        binv = self._opt(p["bin"], "Time bin")
        kw = dict(merge_ms=g(self.merge_var, "Merge window"), bin_s=binv, min_rate_hz=g(p["minrate"], "Min rate"),
                  model=ea.MODELS[self.pop_model.get()], n_folds=int(g(p["folds"], "Folds")), n_perm=int(g(p["perm"], "Shuffles")),
                  time_resolved=self.pop_time.get(), align=ALIGNS[self.pop_align.get()], pre_s=g(p["pre"], "Before"),
                  post_s=g(p["post"], "After"), tbin_s=g(p["tbin"], "Bin"), tsmooth_bins=int(g(p["smooth"], "Smooth")),
                  n_perm_time=int(g(p["permt"], "Shuffles per bin")), **wk)
        md = self.mouse_dir
        self.log(f"=== Population / decoder: {src.mouse} ({len(groups)} groups) ===")
        self.run_async(lambda: ea.run_population(md, src, groups, log=self.log, **kw), self._pop_done)

    def _pop_done(self, res):
        self.pop_result = res
        d, pv = res.decoder, res.pv_stats
        auc = f", AUC {d['auc']:.2f}" if np.isfinite(d["auc"]) else ""
        self.pop_info.set(f"Decoder: balanced accuracy {d['balanced_accuracy']:.2f} (chance {d['chance_balanced']:.2f}{auc}), "
                          f"permutation p = {d['p_perm']:.3f}  |  population vectors: within − between label correlation = "
                          f"{pv['within_minus_between']:.2f}, p = {pv['p_perm']:.3f}  |  {d['n_units']} units, {d['n_epochs']} epochs")
        self.log("=== Population / decoder done ===")
        self.nb.select(9)
        self.draw_pop()

    def draw_pop(self):
        res = self.pop_result
        if res is None:
            return
        v = self.pop_view.get()
        {POP_VIEWS[0]: ea.plot_pv_matrix, POP_VIEWS[1]: ea.plot_decoder, POP_VIEWS[2]: ea.plot_time_decoding, POP_VIEWS[3]: ea.plot_pca}[v](self.pop_fig, res)
        self._show("pop", f"population_{v}")
        f = self._f
        self._fill_tree(self.pop_tree, [
            (r["unit"], r["region"], f(r["weight"], ".3f"), f(r["abs_weight"], ".3f"), f(r["mean_rate_hz"], ".2f"))
            for _, r in res.weights.sort_values("abs_weight", ascending=False).iterrows()])

    def export_pop(self):
        if self.pop_result is None:
            raise ValueError("Run the population / decoder analysis first.")
        opts = self._ask_export("Export population / decoder")
        if opts:
            res = self.pop_result
            self._export_async(opts, lambda o: ex.export_population(res, o["folder"], o["figures"], o["pdf"], log=self.log))


def main():
    Suite().mainloop()


if __name__ == "__main__":
    main()

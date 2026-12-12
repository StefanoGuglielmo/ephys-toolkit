"""Visual theme and window chrome shared by the two Tk applications."""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

C = {
    "bg": "#FFFFFF", "canvas": "#EEF0F5", "border": "#E1E4EC", "border_strong": "#C9CEDA",
    "text": "#1B2033", "muted": "#5E6679", "faint": "#8A92A6", "hover": "#F3F4F8", "pressed": "#E8EAF2",
    "accent": "#4A57D6", "accent_hover": "#3D49BF", "accent_soft": "#ECEEFD", "accent_text": "#2F3AA6",
    "amber": "#F2A93B", "amber_soft": "#FFF5E3", "amber_text": "#8A5A06",
    "ok": "#2E9E6B", "err": "#D64545",
    "ink": "#161A2B", "ink_2": "#1F2438", "ink_active": "#2B3150", "ink_text": "#D3D7E4", "ink_muted": "#7E87A3",
    "log_bg": "#F7F8FB",
}

UI_FAMILIES = ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Ubuntu", "Cantarell", "DejaVu Sans")
HEAD_FAMILIES = ("Segoe UI Semibold", "SF Pro Display", "Helvetica Neue", "Inter", "Ubuntu", "DejaVu Sans")
MONO_FAMILIES = ("Cascadia Mono", "Consolas", "SF Mono", "Menlo", "Ubuntu Mono", "DejaVu Sans Mono")
BASE_SIZE = 10
# name: (size relative to the base, weight, family set)
FONTS = {"EphysTitle": (7, "bold", HEAD_FAMILIES), "EphysCard": (0, "bold", HEAD_FAMILIES),
         "EphysSmall": (-1, "normal", UI_FAMILIES), "EphysSmallBold": (-2, "bold", UI_FAMILIES),
         "EphysBrand": (3, "bold", HEAD_FAMILIES), "EphysMono": (-1, "normal", MONO_FAMILIES),
         "EphysNav": (0, "normal", UI_FAMILIES)}
_KEEP: dict = {}
TK_FONTS = ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont", "TkSmallCaptionFont",
            "TkIconFont", "TkTooltipFont")


def _pick(root, families):
    available = {f.lower() for f in tkfont.families(root)}
    return next((f for f in families if f.lower() in available), None)


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def _paint(root, size: int, shape, sub: int = 4) -> tk.PhotoImage:
    """Anti-aliased image: shape(x, y) returns a hex colour or None at sub-pixel (x, y) in [0, size); white elsewhere."""
    img = tk.PhotoImage(master=root, width=size, height=size)
    white = (255, 255, 255)
    rows = []
    for py in range(size):
        row = []
        for px in range(size):
            acc = [0, 0, 0]
            for sy in range(sub):
                for sx in range(sub):
                    c = shape(px + (sx + 0.5) / sub, py + (sy + 0.5) / sub)
                    rgb = _hex(c) if c else white
                    acc = [a + v for a, v in zip(acc, rgb)]
            row.append("#%02x%02x%02x" % tuple(int(a / sub ** 2) for a in acc))
        rows.append("{" + " ".join(row) + "}")
    img.put(" ".join(rows))
    return img


def _indicators(root, size: int) -> dict:
    r_box = size * 0.22
    lw = max(1.0, size / 16)
    m = 1.0

    def in_rounded(x, y, x0, y0, x1, y1, r):
        cx, cy = min(max(x, x0 + r), x1 - r), min(max(y, y0 + r), y1 - r)
        return (x - cx) ** 2 + (y - cy) ** 2 <= r * r

    def box(fill, border, check=None):
        def f(x, y):
            if not in_rounded(x, y, m, m, size - m, size - m, r_box):
                return None
            if check and _near_check(x, y):
                return check
            inner = in_rounded(x, y, m + lw, m + lw, size - m - lw, size - m - lw, max(r_box - lw, 0.5))
            return fill if inner else border
        return f

    pts = [(0.27 * size, 0.52 * size), (0.43 * size, 0.68 * size), (0.74 * size, 0.33 * size)]

    def _near_check(x, y):
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            dx, dy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
            if (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2 <= (size * 0.075) ** 2:
                return True
        return False

    def circle(ring, fill, dot=None):
        c, R = size / 2, size / 2 - m

        def f(x, y):
            d2 = (x - c) ** 2 + (y - c) ** 2
            if d2 > R * R:
                return None
            if dot and d2 <= (size * 0.2) ** 2:
                return dot
            return fill if d2 <= (R - lw) ** 2 else ring
        return f

    return {"check_off": _paint(root, size, box(C["bg"], C["border_strong"])),
            "check_hover": _paint(root, size, box(C["bg"], C["accent"])),
            "check_on": _paint(root, size, box(C["accent"], C["accent"], "#FFFFFF")),
            "check_dis": _paint(root, size, box(C["hover"], C["border"])),
            "radio_off": _paint(root, size, circle(C["border_strong"], C["bg"])),
            "radio_hover": _paint(root, size, circle(C["accent"], C["bg"])),
            "radio_on": _paint(root, size, circle(C["accent"], C["bg"], C["accent"])),
            "radio_dis": _paint(root, size, circle(C["border"], C["hover"]))}


def apply(root: tk.Misc) -> None:
    ui = _pick(root, UI_FAMILIES)
    for name in TK_FONTS:
        try:
            f = tkfont.nametofont(name)
            f.configure(size=BASE_SIZE, **({"family": ui} if ui else {}))
        except tk.TclError:
            pass
    mono = _pick(root, MONO_FAMILIES)
    try:
        tkfont.nametofont("TkFixedFont").configure(size=BASE_SIZE - 1, **({"family": mono} if mono else {}))
    except tk.TclError:
        pass
    for name, (rel, weight, fams) in FONTS.items():
        fam = _pick(root, fams) or ui
        kw = {"size": BASE_SIZE + rel, "weight": weight, **({"family": fam} if fam else {})}
        try:
            tkfont.nametofont(name).configure(**kw)
        except tk.TclError:
            _KEEP[name] = tkfont.Font(root, name=name, **kw)

    root.configure(background=C["bg"])
    for pattern, value in (("*Canvas.background", C["bg"]), ("*Canvas.highlightThickness", 0),
                           ("*Text.background", C["bg"]), ("*Text.foreground", C["text"]),
                           ("*Text.selectBackground", C["accent_soft"]), ("*Text.selectForeground", C["text"]),
                           ("*Text.insertBackground", C["text"]), ("*Text.relief", "flat"),
                           ("*Text.highlightThickness", 1), ("*Text.highlightColor", C["accent"]),
                           ("*Text.highlightBackground", C["border"]),
                           ("*Listbox.background", C["bg"]), ("*Listbox.foreground", C["text"]),
                           ("*Listbox.selectBackground", C["accent_soft"]), ("*Listbox.selectForeground", C["accent_text"]),
                           ("*Listbox.relief", "flat"), ("*Listbox.highlightThickness", 1),
                           ("*Listbox.highlightColor", C["accent"]), ("*Listbox.highlightBackground", C["border"]),
                           ("*Listbox.activeStyle", "none"),
                           ("*TCombobox*Listbox.background", C["bg"]), ("*TCombobox*Listbox.selectBackground", C["accent_soft"]),
                           ("*TCombobox*Listbox.selectForeground", C["accent_text"]), ("*TCombobox*Listbox.font", "TkDefaultFont"),
                           ("*Menu.background", C["bg"]), ("*Menu.foreground", C["text"]),
                           ("*Menu.activeBackground", C["accent_soft"]), ("*Menu.activeForeground", C["accent_text"]),
                           ("*Menu.relief", "flat"), ("*Menu.borderWidth", 1), ("*Toplevel.background", C["bg"])):
        root.option_add(pattern, value)

    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=C["bg"], foreground=C["text"], bordercolor=C["border"], lightcolor=C["bg"],
                darkcolor=C["bg"], troughcolor=C["canvas"], focuscolor=C["accent"], selectbackground=C["accent_soft"],
                selectforeground=C["accent_text"], insertcolor=C["text"], font="TkDefaultFont")
    s.map(".", foreground=[("disabled", C["faint"])])
    s.configure("TFrame", background=C["bg"])
    s.configure("TLabel", background=C["bg"], foreground=C["text"])
    s.configure("Hint.TLabel", foreground=C["muted"], font="EphysSmall")
    s.configure("Info.TLabel", foreground=C["accent_text"])
    s.configure("Note.TLabel", background=C["amber_soft"], foreground=C["amber_text"], padding=(12, 8))
    s.configure("PageTitle.TLabel", font="EphysTitle", foreground=C["text"])
    s.configure("PageSub.TLabel", foreground=C["muted"])
    s.configure("Status.TLabel", foreground=C["muted"], font="EphysSmall")

    s.configure("TLabelframe", background=C["bg"], bordercolor=C["border"], lightcolor=C["border"],
                darkcolor=C["border"], relief="solid", borderwidth=1, padding=(12, 6, 12, 10))
    s.configure("TLabelframe.Label", background=C["bg"], foreground=C["accent_text"], font="EphysCard")

    s.configure("TButton", background=C["bg"], foreground=C["text"], bordercolor=C["border_strong"],
                lightcolor=C["bg"], darkcolor=C["bg"], padding=(12, 4), relief="solid", borderwidth=1, focuscolor=C["bg"])
    s.map("TButton", background=[("disabled", C["bg"]), ("pressed", C["pressed"]), ("active", C["hover"])],
          bordercolor=[("focus", C["accent"]), ("active", C["faint"])],
          lightcolor=[("pressed", C["pressed"]), ("active", C["hover"])], darkcolor=[("pressed", C["pressed"]), ("active", C["hover"])])
    s.configure("Accent.TButton", background=C["accent"], foreground="#FFFFFF", bordercolor=C["accent"],
                lightcolor=C["accent"], darkcolor=C["accent"], font="EphysCard", focuscolor=C["accent"])
    s.map("Accent.TButton", background=[("disabled", "#B9BFEA"), ("pressed", C["accent_text"]), ("active", C["accent_hover"])],
          foreground=[("disabled", "#FFFFFF")], bordercolor=[("disabled", "#B9BFEA"), ("active", C["accent_hover"])],
          lightcolor=[("disabled", "#B9BFEA"), ("active", C["accent_hover"])], darkcolor=[("disabled", "#B9BFEA"), ("active", C["accent_hover"])])
    s.configure("Tool.TButton", padding=(8, 2), font="EphysSmall")

    for w in ("TEntry", "TCombobox", "TSpinbox"):
        s.configure(w, fieldbackground=C["bg"], background=C["bg"], bordercolor=C["border_strong"], lightcolor=C["bg"],
                    darkcolor=C["bg"], padding=(6, 3), arrowcolor=C["muted"], arrowsize=13)
        s.map(w, bordercolor=[("focus", C["accent"]), ("hover", C["faint"])], lightcolor=[("focus", C["accent"])],
              fieldbackground=[("readonly", C["bg"]), ("disabled", C["hover"])],
              selectbackground=[("readonly", C["bg"])], selectforeground=[("readonly", C["text"])],
              background=[("active", C["bg"]), ("pressed", C["bg"])])

    size = max(13, int(round(tkfont.nametofont("TkDefaultFont").metrics("linespace") * 0.78)))
    img = _KEEP.setdefault(f"indicators{size}", _indicators(root, size))
    for w, kind in (("TCheckbutton", "check"), ("TRadiobutton", "radio")):
        el = f"Ephys.{kind}.indicator"
        if el not in s.element_names():
            s.element_create(el, "image", img[f"{kind}_off"], ("disabled", img[f"{kind}_dis"]),
                             ("selected", img[f"{kind}_on"]), ("active", img[f"{kind}_hover"]), sticky="", padding=0)
        base = "Checkbutton" if kind == "check" else "Radiobutton"
        s.layout(w, [(f"{base}.padding", {"sticky": "nswe", "children": [
            (el, {"side": "left", "sticky": ""}),
            (f"{base}.focus", {"side": "left", "sticky": "w", "children": [(f"{base}.label", {"sticky": "nswe"})]})]})])
        s.configure(w, background=C["bg"], foreground=C["text"], focuscolor=C["bg"], padding=(0, 2, 0, 2))
        s.configure(f"{base}.label", padding=(6, 0, 0, 0))
        s.map(w, background=[("active", C["bg"])])
    s.configure("Segment.TRadiobutton", background=C["bg"], foreground=C["muted"], padding=(12, 4), relief="flat",
                borderwidth=0, font="EphysSmallBold", anchor="center")
    s.layout("Segment.TRadiobutton", [("Radiobutton.padding", {"sticky": "nswe", "children": [
        ("Radiobutton.label", {"sticky": "nswe"})]})])
    s.map("Segment.TRadiobutton", background=[("selected", C["accent"]), ("active", C["hover"])],
          foreground=[("selected", "#FFFFFF"), ("active", C["text"])])
    s.configure("Segment.TFrame", background=C["bg"], bordercolor=C["border_strong"], relief="solid", borderwidth=1)

    s.configure("Treeview", background=C["bg"], fieldbackground=C["bg"], foreground=C["text"], bordercolor=C["border"],
                lightcolor=C["border"], darkcolor=C["border"], rowheight=24)
    s.map("Treeview", background=[("selected", C["accent_soft"])], foreground=[("selected", C["accent_text"])])
    s.configure("Treeview.Heading", background=C["hover"], foreground=C["muted"], font="EphysSmallBold",
                bordercolor=C["border"], lightcolor=C["hover"], darkcolor=C["hover"], relief="flat", padding=(6, 5))
    s.map("Treeview.Heading", background=[("active", C["pressed"])])

    for o in ("Vertical", "Horizontal"):
        s.configure(f"{o}.TScrollbar", background="#D3D7E1", troughcolor=C["bg"], bordercolor=C["bg"],
                    lightcolor="#D3D7E1", darkcolor="#D3D7E1", arrowcolor=C["faint"], gripcount=0, arrowsize=11)
        s.map(f"{o}.TScrollbar", background=[("active", C["faint"])], lightcolor=[("active", C["faint"])],
              darkcolor=[("active", C["faint"])])
    s.configure("TProgressbar", background=C["amber"], troughcolor=C["hover"], bordercolor=C["hover"],
                lightcolor=C["amber"], darkcolor=C["amber"], thickness=4)
    s.configure("Idle.Horizontal.TProgressbar", background=C["bg"], troughcolor=C["bg"], bordercolor=C["bg"],
                lightcolor=C["bg"], darkcolor=C["bg"], thickness=4)
    s.configure("TSeparator", background=C["border"])
    s.configure("TPanedwindow", background=C["border"])
    s.configure("Sash", sashthickness=6, gripcount=0, background=C["border"], lightcolor=C["border"], bordercolor=C["border"])

    s.configure("TNotebook", background=C["bg"], bordercolor=C["border"], tabmargins=(0, 4, 0, 0))
    s.configure("TNotebook.Tab", background=C["bg"], foreground=C["muted"], bordercolor=C["border"],
                lightcolor=C["bg"], padding=(14, 6))
    s.map("TNotebook.Tab", background=[("selected", C["bg"]), ("active", C["hover"])],
          foreground=[("selected", C["accent_text"])], lightcolor=[("selected", C["accent"])])

    s.configure("TMenubutton", background=C["bg"], foreground=C["text"], bordercolor=C["border_strong"],
                lightcolor=C["bg"], darkcolor=C["bg"], padding=(10, 4), arrowcolor=C["muted"], relief="solid")
    s.map("TMenubutton", background=[("active", C["hover"])])

    s.configure("Top.TFrame", background=C["bg"])
    s.configure("Log.TFrame", background=C["log_bg"])
    s.configure("Log.TLabel", background=C["log_bg"], foreground=C["muted"], font="EphysSmallBold")
    s.configure("LogStatus.TLabel", background=C["log_bg"], foreground=C["faint"], font="EphysSmall")
    s.configure("Log.TButton", background=C["log_bg"], bordercolor=C["log_bg"], lightcolor=C["log_bg"],
                darkcolor=C["log_bg"], padding=(8, 1), font="EphysSmall", foreground=C["muted"])
    s.map("Log.TButton", background=[("active", C["pressed"])], bordercolor=[("active", C["pressed"])])


def set_busy(pbar, busy: bool) -> None:
    if busy:
        pbar.configure(style="Horizontal.TProgressbar")
        pbar.start(12)
    else:
        pbar.stop()
        pbar.configure(style="Idle.Horizontal.TProgressbar")


def zoom_fonts(root, delta: int) -> int:
    for name in (*TK_FONTS, "TkFixedFont", *FONTS):
        try:
            f = tkfont.nametofont(name)
        except tk.TclError:
            continue
        size = f.cget("size")
        f.configure(size=max(6, size + delta) if size > 0 else min(-6, size - delta))
    size = abs(tkfont.nametofont("TkDefaultFont").cget("size"))
    ttk.Style(root).configure("Treeview", rowheight=int(size * 2.3) + 2)
    return size


def fit_window(root, width: int, height: int) -> None:
    root.update_idletasks()
    k = max(1.0, float(root.tk.call("tk", "scaling")) / (96 / 72))
    width, height = int(width * k), int(height * k)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(width, sw - 40), min(height, sh - 90)
    root.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 2 - 20, 0)}")
    if (w < width or h < height) and sys.platform.startswith("win"):
        root.state("zoomed")


def _brand_mark(parent, size=28):
    c = tk.Canvas(parent, width=size, height=size, background=C["ink"], highlightthickness=0)
    c.create_oval(1, 1, size - 1, size - 1, fill=C["ink_active"], outline="")
    s = size / 28.0
    pts = [4, 16, 9, 16, 11, 15, 13, 6, 15, 22, 17, 13, 19, 16, 24, 16]
    c.create_line(*[v * s for v in pts], fill=C["amber"], width=max(1.5, 2 * s), capstyle="round", joinstyle="round")
    return c


class Shell:
    """Dark sidebar (brand + navigation), top bar, and a resizable body/log split."""

    def __init__(self, root, title: str, subtitle: str):
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        self.sidebar = tk.Frame(root, background=C["ink"], width=int(float(root.tk.call("tk", "scaling")) * 190))
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.sidebar.grid_propagate(False)
        self.sidebar.pack_propagate(False)
        brand = tk.Frame(self.sidebar, background=C["ink"])
        brand.pack(fill="x", padx=16, pady=(18, 14))
        _brand_mark(brand).pack(side="left")
        txt = tk.Frame(brand, background=C["ink"])
        txt.pack(side="left", padx=10)
        tk.Label(txt, text=title, font="EphysBrand", fg="#FFFFFF", bg=C["ink"]).pack(anchor="w")
        tk.Label(txt, text=subtitle, font="EphysSmall", fg=C["ink_muted"], bg=C["ink"]).pack(anchor="w")
        tk.Frame(self.sidebar, background=C["ink_2"], height=1).pack(fill="x", padx=12)
        self.nav = tk.Frame(self.sidebar, background=C["ink"])
        self.nav.pack(fill="both", expand=True, pady=(6, 0))
        self.footer = tk.Frame(self.sidebar, background=C["ink"])
        self.footer.pack(fill="x", side="bottom", padx=16, pady=12)

        main = ttk.Frame(root)
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)
        self.topbar = ttk.Frame(main, style="Top.TFrame", padding=(20, 12, 20, 10))
        self.topbar.grid(row=0, column=0, sticky="ew")
        ttk.Separator(main).grid(row=1, column=0, sticky="ew")
        self.paned = ttk.Panedwindow(main, orient="vertical")
        self.paned.grid(row=2, column=0, sticky="nsew")
        self.body = ttk.Frame(self.paned)
        self.paned.add(self.body, weight=5)
        self.log = LogPanel(self.paned)
        self.paned.add(self.log, weight=1)
        self.log.paned = self.paned

    def footer_text(self, text):
        tk.Label(self.footer, text=text, font="EphysSmall", fg=C["ink_muted"], bg=C["ink"], justify="left",
                 wraplength=int(float(self.footer.tk.call("tk", "scaling")) * 160)).pack(anchor="w")


class LogPanel(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, style="Log.TFrame")
        self.paned = None
        head = ttk.Frame(self, style="Log.TFrame", padding=(20, 6, 12, 4))
        head.pack(fill="x")
        ttk.Label(head, text="LOG", style="Log.TLabel").pack(side="left")
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(head, textvariable=self.status, style="LogStatus.TLabel").pack(side="left", padx=12, fill="x", expand=True)
        self.toggle_btn = ttk.Button(head, text="Hide", style="Log.TButton", command=self.toggle)
        self.toggle_btn.pack(side="right")
        ttk.Button(head, text="Clear", style="Log.TButton", command=self.clear).pack(side="right", padx=4)
        self.box = ttk.Frame(self, style="Log.TFrame", padding=(20, 0, 8, 10))
        self.box.pack(fill="both", expand=True)
        self.text = tk.Text(self.box, height=5, state="disabled", wrap="word", font="EphysMono", background=C["log_bg"],
                            highlightthickness=0, borderwidth=0, padx=2, pady=2, foreground="#3A4157")
        sb = ttk.Scrollbar(self.box, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        for tag, color in (("error", C["err"]), ("warning", C["amber_text"]), ("head", C["accent_text"])):
            self.text.tag_configure(tag, foreground=color)
        self._open = True

    def append(self, msg: str):
        up = msg.lstrip().upper()
        tag = "error" if up.startswith(("ERROR", "TRACEBACK")) else "warning" if up.startswith("WARNING") \
            else "head" if msg.startswith("===") else ""
        self.text.configure(state="normal")
        self.text.insert("end", msg + "\n", tag)
        self.text.see("end")
        self.text.configure(state="disabled")
        last = msg.strip().splitlines()[-1] if msg.strip() else ""
        self.status.set(last[:180])

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def toggle(self):
        self._open = not self._open
        if self._open:
            self.box.pack(fill="both", expand=True)
        else:
            self.box.pack_forget()
        self.toggle_btn.configure(text="Hide" if self._open else "Show")
        if self.paned is not None:
            self.after_idle(lambda: self.paned.sashpos(0, self.paned.winfo_height() - self.winfo_reqheight() - 6))


class _NavItem(tk.Frame):
    def __init__(self, master, num: str, label: str, command):
        super().__init__(master, background=C["ink"], cursor="hand2")
        self.command, self.selected = command, False
        self.bar = tk.Frame(self, width=3, background=C["ink"])
        self.bar.pack(side="left", fill="y")
        self.num = tk.Label(self, text=num, width=3, anchor="e", font="EphysSmall", fg=C["ink_muted"], bg=C["ink"])
        self.num.pack(side="left", padx=(8, 6), pady=5)
        self.lab = tk.Label(self, text=label, anchor="w", font="EphysNav", fg=C["ink_text"], bg=C["ink"])
        self.lab.pack(side="left", fill="x", expand=True, pady=5)
        for w in (self, self.num, self.lab, self.bar):
            w.bind("<Button-1>", lambda e: self.command())
            w.bind("<Enter>", lambda e: self._paint(hover=True))
            w.bind("<Leave>", lambda e: self._paint())

    def set_selected(self, on: bool):
        self.selected = on
        self._paint()

    def _paint(self, hover=False):
        bg = C["ink_active"] if self.selected else (C["ink_2"] if hover else C["ink"])
        for w in (self, self.num, self.lab):
            w.configure(background=bg)
        self.bar.configure(background=C["amber"] if self.selected else bg)
        self.lab.configure(fg="#FFFFFF" if self.selected else C["ink_text"])
        self.num.configure(fg=C["amber"] if self.selected else C["ink_muted"])


class SideNav(ttk.Frame):
    """Pages with sidebar navigation. Implements the part of the ttk.Notebook interface the applications use
    (add, select, tab, index)."""

    def __init__(self, master, nav_parent, sections: dict | None = None, labels: dict | None = None,
                 subtitles: dict | None = None):
        super().__init__(master)
        self.nav_parent, self.sections = nav_parent, sections or {}
        self.labels, self.subtitles = labels or {}, subtitles or {}
        self.pages, self.texts, self.items = [], [], []
        self.current = None
        self.bind_all("<Control-Next>", lambda e: self._step(1), add="+")
        self.bind_all("<Control-Prior>", lambda e: self._step(-1), add="+")

    @staticmethod
    def split(text: str) -> tuple[str, str]:
        num, _, label = text.partition(". ")
        return (num, label) if num.isdigit() else ("", text)

    def add(self, page, text: str = ""):
        num, label = self.split(text)
        key = int(num) if num else len(self.pages) + 1
        if key in self.sections:
            tk.Label(self.nav_parent, text=self.sections[key].upper(), font="EphysSmallBold", fg=C["ink_muted"],
                     bg=C["ink"], anchor="w").pack(fill="x", padx=22, pady=(14 if self.pages else 8, 4))
        i = len(self.pages)
        item = _NavItem(self.nav_parent, num, self.labels.get(key, label), lambda i=i: self.select(i))
        item.pack(fill="x", padx=8)
        self.pages.append(page)
        self.texts.append(text)
        self.items.append(item)
        if self.current is None:
            self.select(0)

    def subtitle(self, text: str) -> str:
        num, _ = self.split(text)
        return self.subtitles.get(int(num), "") if num else ""

    def title(self, text: str) -> str:
        num, label = self.split(text)
        return self.labels.get(int(num), label) if num else label

    def _index(self, tab_id) -> int:
        if isinstance(tab_id, int):
            return tab_id
        for i, p in enumerate(self.pages):
            if p is tab_id or str(p) == str(tab_id):
                return i
        raise tk.TclError(f"no page {tab_id!r}")

    def index(self, tab_id="current"):
        return self.current if tab_id == "current" else self._index(tab_id)

    def select(self, tab_id=None):
        if tab_id is None:
            return "" if self.current is None else str(self.pages[self.current])
        i = self._index(tab_id)
        if self.current is not None:
            self.pages[self.current].pack_forget()
            self.items[self.current].set_selected(False)
        self.current = i
        self.pages[i].pack(fill="both", expand=True)
        self.items[i].set_selected(True)
        self.event_generate("<<NotebookTabChanged>>")
        return None

    def tab(self, tab_id, option=None):
        text = self.texts[self._index(tab_id)]
        return text if option == "text" else {"text": text}

    def tabs(self):
        return [str(p) for p in self.pages]

    def _step(self, d):
        if self.pages and self.winfo_viewable():
            self.select((self.current + d) % len(self.pages))


def page_header(parent, title: str, subtitle: str = ""):
    head = ttk.Frame(parent)
    head.pack(fill="x", padx=4, pady=(2, 10))
    ttk.Label(head, text=title, style="PageTitle.TLabel").pack(anchor="w")
    if subtitle:
        ttk.Label(head, text=subtitle, style="PageSub.TLabel", wraplength=1000, justify="left").pack(anchor="w", pady=(2, 0))
    return head


def segmented(parent, variable, options: dict, command=None):
    """Radio buttons drawn as a segmented control. options: value -> label."""
    box = ttk.Frame(parent, style="Segment.TFrame", padding=2)
    for value, text in options.items():
        ttk.Radiobutton(box, text=text, value=value, variable=variable, style="Segment.TRadiobutton",
                        command=command).pack(side="left")
    return box

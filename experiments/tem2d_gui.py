"""Option window for the 2D TEM workflow (exitwave/tem.py).

1. Choose the instrument/model (detector M, grid n, K, Delta f range, nu), the distribution of the training
   exit waves and its parameters, the anchor and the number of certified training iterations.
2. "Generate data & train": M x M defocus images of the training waves -> anchors -> Algorithm 6.1 from Phi = I
   (runs in the background; "Stop" ends training after the current step).
3. "New test image": a NEW exit wave from any distribution/seed -> its M x M images -> reconstruction with the
   trained Phi and with Phi = I.  Repeat as often as you like.
Evaluation (tabs on the right):
   "Training evaluation"   error of every training image (exit wave or re-simulated TEM images), trained Phi vs
                           Phi = I; hover a dot for its values.
   "Test image comparison" generated vs reconstructed TEM image (defocus slider), exit-wave amplitude and phase,
                           differences, and the errors as numbers.
Every training run and test is recorded in results/tem2d_gui_<session>.json; the figures are written as SVG to
results/figures/ ("Save SVG" saves the current view, e.g. after moving the defocus slider).
"Getting started" (top left): hover for the steps as a numbered list, click for the full guide.
Explanations: the "?" buttons, the buttons above the figures and the Help menu open in-depth explanations
(how errors and noise are computed, the filter, nu, training log, ...); texts in experiments/tem2d_help.py.

Run from the repo root:   python experiments/tem2d_gui.py
"""
import json
import pathlib
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exitwave.problems import KINDS_2D
from exitwave.tem import (GB, NOISE_MODELS, NU_TESTED, TEMConfig, TEMExperiment, check_nu, mem_estimate,
                          noise_label, shrinkage_label)
from exitwave.figures import training_errors_scene, comparison_scene, comparison_panel_for_width, to_svg
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tem2d_help import GETTING_STARTED_TIP, ORDER, TOPICS

torch.set_default_dtype(torch.float64)

DESCRIPTIONS = {
    "gaussian": "i.i.d. complex normal CN(0,1) coefficients",
    "uniform_phase": "|coefficient| = 1, phase uniform",
    "uniform_box": "Re, Im ~ U[-1, 1]",
    "student_t3": "Re, Im ~ Student-t(3), heavy tails",
    "sparse_identity": "CN(0,1), fraction 'sparsity' non-zero (sparse for Phi = I)",
    "sparse_dict": "Phi0 z, z sparse; hidden unitary Phi0 from 'hidden Phi0 seed'",
    "weak_phase_object": "exp(i * phase * smooth field); anchor auto = flat + GS500",
}
REGULARISERS = {                 # regulariser implied by the shrinkage (the shrinkage is its proximal map); z = Phi^H psi
    False: "regulariser (Chapters 1\u20135): \u03bb\u2016z\u2016\u2081 + \u03c1/2 \u2016z \u2212 z\u2070\u2016\u00b2",
    True: "regulariser (Chapter 6): (1+\u03c4\u03c1)/\u03c4 \u03a3 \u03c6_\u03ba(z\u1d62) + \u03c1/2 \u2016z \u2212 z\u2070\u2016\u00b2",
}
PANEL = 180                      # image panel size in the window (pixels)
PANEL_SVG = 300                  # ... and in the exported SVG
ZOOMS = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6)     # image-size steps of the test figure (x PANEL)
TEST_POOL = 1024                 # test images kept at up to 1024 x 1024 (average-pooled) for zooming in
ANCHOR = {"start": "w", "middle": "center", "end": "e"}


def total_ram_bytes():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (f, ctypes.c_ulonglong) for f in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                  "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                  "ullAvailExtendedVirtual")]
        s = MS()
        s.dwLength = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullTotalPhys
    except (AttributeError, OSError):
        import os
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def draw_scene(canvas, scene, refs):
    """Render an exitwave.figures scene on a Tk canvas (same primitives as the SVG); dots get hover tooltips."""
    canvas.delete("all")
    refs.clear()
    canvas.configure(scrollregion=(0, 0, scene["width"], scene["height"]))
    for it in scene["items"]:
        k = it[0]
        if k == "rect":
            _, x, y, w, h, fill, stroke = it
            canvas.create_rectangle(x, y, x + w, y + h, fill=fill, outline=stroke or "")
        elif k == "line":
            _, x1, y1, x2, y2, col, w = it
            canvas.create_line(x1, y1, x2, y2, fill=col, width=w)
        elif k == "circle":
            _, cx, cy, r, fill, stroke, sw, tip = it
            i = canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=fill, outline=stroke, width=sw)
            if tip:                                        # hit target larger than the mark
                hit = canvas.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, outline="", fill="")
                for item in (i, hit):
                    canvas.tag_bind(item, "<Enter>", lambda e, t=tip, x=cx, y=cy: _tip(canvas, t, x, y))
                    canvas.tag_bind(item, "<Leave>", lambda e: canvas.delete("tip"))
        elif k == "text":
            _, x, y, s, size, col, anchor, bold, angle = it
            canvas.create_text(x, y, text=s, fill=col, anchor=ANCHOR[anchor], angle=angle,
                               font=("Segoe UI", -round(size), "bold" if bold else "normal"))
        elif k == "image":
            _, x, y, w, h, b64 = it
            img = tk.PhotoImage(data=b64)
            refs.append(img)                               # Tk does not keep a reference
            canvas.create_image(x, y, image=img, anchor="nw")


class HelpWindow:
    """One help window: topic list on the left, formatted explanation on the right (texts: tem2d_help.py)."""

    def __init__(self, root):
        self.root, self.win = root, None

    def show(self, key="overview"):
        if self.win is None or not self.win.winfo_exists():
            self._build()
        self.win.deiconify()
        self.win.lift()
        i = ORDER.index(key) if key in ORDER else 0
        self.lst.selection_clear(0, "end")
        self.lst.selection_set(i)
        self.lst.see(i)
        self._render(ORDER[i])

    def _build(self):
        w = self.win = tk.Toplevel(self.root)
        w.title("Help - exit-wave DEQ")
        w.geometry("1120x680")
        self.lst = tk.Listbox(w, width=46, exportselection=False, font=("Segoe UI", 10), activestyle="none")
        for k in ORDER:
            self.lst.insert("end", TOPICS[k][0])
        self.lst.grid(row=0, column=0, sticky="ns", padx=(8, 4), pady=8)
        self.lst.bind("<<ListboxSelect>>", lambda e: self.lst.curselection() and
                      self._render(ORDER[self.lst.curselection()[0]]))
        self.txt = tk.Text(w, wrap="word", padx=14, pady=10, font=("Segoe UI", 10), relief="flat",
                           background="#ffffff", foreground="#191919")
        sb = ttk.Scrollbar(w, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.grid(row=0, column=1, sticky="nsew", pady=8)
        sb.grid(row=0, column=2, sticky="ns", pady=8, padx=(0, 8))
        w.columnconfigure(1, weight=1)
        w.rowconfigure(0, weight=1)
        t = self.txt
        t.tag_configure("h1", font=("Segoe UI", 15, "bold"), spacing1=6, spacing3=6)
        t.tag_configure("h2", font=("Segoe UI", 11, "bold"), spacing1=10, spacing3=3)
        t.tag_configure("code", font=("Consolas", 10), background="#f3f3f3", lmargin1=24, lmargin2=24)
        t.tag_configure("bullet", lmargin1=10, lmargin2=24, spacing1=2)
        t.tag_configure("body", spacing1=2)

    def _render(self, key):
        t = self.txt
        t.configure(state="normal")
        t.delete("1.0", "end")
        prev = None                                        # style of the previous line, to join wrapped lines
        for line in TOPICS[key][1].splitlines():
            if line.startswith("# "):
                style, s = "h1", line[2:]
            elif line.startswith("## "):
                style, s = "h2", line[3:]
            elif line.startswith("    "):
                style, s = "code", line[4:]
            elif line.startswith("- "):
                style, s = "bullet", "\u2022 " + line[2:]
            elif line.startswith("  ") and prev == "bullet":   # continuation of a bullet: same paragraph
                t.delete("end-2c")
                t.insert("end", " " + line.strip() + "\n", "bullet")
                continue
            elif line.strip() and prev == "body":               # continuation of a paragraph
                t.delete("end-2c")
                t.insert("end", " " + line + "\n", "body")
                continue
            else:
                style, s = "body", line
            t.insert("end", s + "\n", style)
            prev = style if line.strip() else None
        t.configure(state="disabled")
        t.yview_moveto(0)


class StepsTooltip:
    """Hover tooltip of a widget with a numbered list (shown after a short delay, hidden on leave or click)."""

    def __init__(self, widget, title, steps, footer="", delay=250, wrap=430):
        self.w, self.title, self.steps, self.footer, self.delay, self.wrap = widget, title, steps, footer, delay, wrap
        self.tw = self.job = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def _schedule(self, _=None):
        self._cancel()
        self.job = self.w.after(self.delay, self.show)

    def _cancel(self):
        if self.job is not None:
            self.w.after_cancel(self.job)
            self.job = None

    def show(self):
        self._cancel()
        if self.tw is not None:
            return
        tw = self.tw = tk.Toplevel(self.w)
        tw.wm_overrideredirect(True)
        tw.attributes("-topmost", True)
        fr = tk.Frame(tw, background="#ffffff", highlightthickness=1, highlightbackground="#c2c2c2", padx=12, pady=10)
        fr.pack()
        bg = dict(background="#ffffff", foreground="#191919")
        tk.Label(fr, text=self.title, font=("Segoe UI", 11, "bold"), **bg).grid(row=0, column=0, columnspan=2,
                                                                               sticky="w", pady=(0, 6))
        for i, s in enumerate(self.steps, 1):
            tk.Label(fr, text=f"{i}.", font=("Segoe UI", 10, "bold"), **bg).grid(row=i, column=0, sticky="ne",
                                                                                 padx=(0, 6), pady=2)
            tk.Label(fr, text=s, font=("Segoe UI", 10), wraplength=self.wrap, justify="left", **bg).grid(
                row=i, column=1, sticky="w", pady=2)
        if self.footer:
            tk.Label(fr, text=self.footer, font=("Segoe UI", 9), background="#ffffff", foreground="#666666").grid(
                row=len(self.steps) + 1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        tw.update_idletasks()
        x = self.w.winfo_rootx()
        y = self.w.winfo_rooty() + self.w.winfo_height() + 4
        x = max(0, min(x, self.w.winfo_screenwidth() - tw.winfo_reqwidth() - 4))
        if y + tw.winfo_reqheight() > self.w.winfo_screenheight():      # no room below: show above
            y = max(0, self.w.winfo_rooty() - tw.winfo_reqheight() - 4)
        tw.wm_geometry(f"+{x}+{y}")

    def hide(self, _=None):
        self._cancel()
        if self.tw is not None:
            self.tw.destroy()
            self.tw = None


def _tip(canvas, text, x, y):
    canvas.delete("tip")
    t = canvas.create_text(x + 12, y - 12, text=text, anchor="sw", tags="tip", fill="#191919",
                           font=("Segoe UI", -12))
    x0, y0, x1, y1 = canvas.bbox(t)
    if x1 > float(canvas.cget("scrollregion").split()[2]) - 4:   # keep inside the plot
        canvas.move(t, -(x1 - x0) - 24, 0)
        x0, y0, x1, y1 = canvas.bbox(t)
    r = canvas.create_rectangle(x0 - 6, y0 - 4, x1 + 6, y1 + 4, fill="#ffffff", outline="#c2c2c2", tags="tip")
    canvas.tag_lower(r, t)


class App:
    def __init__(self, root):
        self.root, self.q, self.ex, self.stop_ev = root, queue.Queue(), None, threading.Event()
        self.session = time.strftime("%Y%m%d_%H%M%S")
        self.refs = {"train": [], "test": []}
        self.last_test, self.n_tests = None, 0
        self.zoom, self.fit, self._jobs = 1.0, True, {}
        root.title("Exit-wave DEQ - 2D TEM reconstruction")
        self.v = {}
        self.helpwin = HelpWindow(root)
        menu = tk.Menu(root)
        hm = tk.Menu(menu, tearoff=0)
        for k in ORDER:
            hm.add_command(label=TOPICS[k][0], command=lambda k=k: self.helpwin.show(k))
        menu.add_cascade(label="Help", menu=hm)
        root.configure(menu=menu)
        ttk.Style(root).configure("Help.TButton", padding=(0, 0), width=2)
        left = ttk.Frame(root, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(root, padding=8)
        right.grid(row=0, column=1, sticky="nsew")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        top = ttk.Frame(left)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        gs = ttk.Button(top, text="\u25b6 Getting started", command=lambda: self.helpwin.show("start"))
        gs.grid(row=0, column=0, sticky="w")
        ttk.Label(top, text="hover for the steps, click for details", foreground="#666").grid(
            row=0, column=1, sticky="w", padx=(8, 0))
        self.start_tip = StepsTooltip(gs, "Getting started: what to do", GETTING_STARTED_TIP,
                                      footer="Click the button for the full guide (also Help \u2192 Getting started).")
        controls = ttk.Frame(left)
        controls.grid(row=1, column=0, sticky="nsew")
        self._controls(controls)
        self._views(right)
        self._update_n()
        self._freeze_layout()                            # initial size from the widgets, then fixed
        self.root.after(300, self._freeze_layout)        # again once the window is on screen (real sizes)
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _help_btn(self, parent, key):
        """Small '?' button that opens the explanation of `key` (tem2d_help.TOPICS)."""
        return ttk.Button(parent, text="?", style="Help.TButton", command=lambda: self.helpwin.show(key))

    def _field(self, parent, row, label, name, default, widget="entry", values=None, width=10, help=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=1)
        if help:
            self._help_btn(parent, help).grid(row=row, column=2, padx=(4, 0))
        var = tk.StringVar(value=str(default))
        if widget == "combo":
            w = ttk.Combobox(parent, textvariable=var, values=values, width=width + 10, state="readonly")
        elif widget == "spin":
            w = ttk.Spinbox(parent, textvariable=var, from_=values[0], to=values[1], width=width)
        else:
            w = ttk.Entry(parent, textvariable=var, width=width)
        w.grid(row=row, column=1, sticky="w", pady=1)
        self.v[name] = var
        return w

    def _noise_row(self, parent, row, prefix):
        """One compact row: noise model, level, band-limit filter.  Level unit follows the model."""
        lbl = ttk.Label(parent, text="noise")
        lbl.grid(row=row, column=0, sticky="w", pady=1)
        fr = ttk.Frame(parent)
        fr.grid(row=row, column=1, sticky="w")
        model, level, filt = tk.StringVar(value="none"), tk.StringVar(value="0"), tk.BooleanVar(value=True)
        ttk.Combobox(fr, textvariable=model, values=list(NOISE_MODELS), width=8, state="readonly").grid(row=0, column=0)
        ttk.Entry(fr, textvariable=level, width=7).grid(row=0, column=1, padx=4)
        ttk.Checkbutton(fr, text="filter", variable=filt).grid(row=0, column=2)
        self._help_btn(parent, "noise").grid(row=row, column=2, padx=(4, 0))     # noise models, numbers, filter
        self.v[prefix + "noise"], self.v[prefix + "noise_level"], self.v[prefix + "noise_filter"] = model, level, filt

        def on_model(*_):
            mdl = model.get()
            lbl.configure(text={"poisson": "noise: e\u207b/pixel", "gaussian": "noise: \u03c3/mean"}.get(mdl, "noise"))
            try:
                cur = float(level.get())
            except ValueError:
                cur = 0.0
            if mdl == "poisson" and cur < 1:
                level.set("100")
            elif mdl == "gaussian" and cur >= 1:
                level.set("0.01")
        model.trace_add("write", on_model)

    def _noise(self, prefix):
        v = self.v
        model, level = v[prefix + "noise"].get(), float(v[prefix + "noise_level"].get())
        if model != "none" and level <= 0:
            raise ValueError("noise level must be > 0 (Poisson: dose in electrons per pixel; Gaussian: sigma/mean)")
        return model, level, bool(v[prefix + "noise_filter"].get())

    def _controls(self, f):
        d = TEMConfig()
        g = ttk.LabelFrame(f, text="Instrument / model (shared by training and test)", padding=6)
        g.grid(row=0, column=0, sticky="ew")
        self._field(g, 0, "detector M x M", "M", d.M, "combo", [512, 1024, 2048], help="overview")
        self.n_box = self._field(g, 1, "grid n x n (N = n^2 nodes)", "n", d.n, "combo", [], help="grid")
        self._field(g, 2, "defocus images K", "K", d.K, "spin", (2, 32))
        self._field(g, 3, "defocus range: dfmax", "dfmax", d.dfmax, help="defocus")
        self._field(g, 4, "nu (lambda = nu rho)", "nu", d.nu, help="bias")
        self._field(g, 5, "shrinkage", "shrinkage", shrinkage_label(d.smooth), "combo",
                    [shrinkage_label(True), shrinkage_label(False)], help="shrinkage")
        self.reg_lbl = ttk.Label(g, text="", foreground="#555", wraplength=340, justify="left")
        self.reg_lbl.grid(row=6, column=0, columnspan=2, sticky="w")     # regulariser implied by the choice
        self.mem_lbl = ttk.Label(g, text="", foreground="#555")
        self.mem_lbl.grid(row=7, column=0, columnspan=2, sticky="w")

        g = ttk.LabelFrame(f, text="Training data", padding=6)
        g.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self._field(g, 0, "distribution", "train_kind", d.train_kind, "combo", list(KINDS_2D), help="distributions")
        self.train_desc = ttk.Label(g, text="", foreground="#555", wraplength=300)
        self.train_desc.grid(row=1, column=0, columnspan=2, sticky="w")
        self._field(g, 2, "samples", "train_samples", d.train_samples, "spin", (1, 256))
        self._field(g, 3, "seed", "train_seed", d.train_seed)
        self._field(g, 4, "training iterations", "iters", d.iters, "spin", (0, 1000), help="training")
        self._noise_row(g, 5, "train_")

        g = ttk.LabelFrame(f, text="Distribution parameters (training and test)", padding=6)
        g.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self._field(g, 0, "sparsity (sparse_*)", "sparsity", d.sparsity)
        self._field(g, 1, "phase strength (weak phase)", "phase", d.phase)
        self._field(g, 2, "hidden Phi0 seed (sparse_dict)", "dict_seed", d.dict_seed)

        g = ttk.LabelFrame(f, text="Anchor psi0 (data only, Phi-free)", padding=6)
        g.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self._field(g, 0, "start", "anchor", d.anchor, "combo", ["auto", "spectral_opt", "spectral", "flat"],
                    help="anchor")
        self._field(g, 1, "GS iterations (0 = auto)", "gs_iters", d.gs_iters)

        b = ttk.Frame(f, padding=(0, 8))
        b.grid(row=4, column=0, sticky="ew")
        self.train_btn = ttk.Button(b, text="Generate data & train", command=self.on_train)
        self.train_btn.grid(row=0, column=0, padx=(0, 6))
        self.stop_btn = ttk.Button(b, text="Stop", command=self.stop_ev.set, state="disabled")
        self.stop_btn.grid(row=0, column=1)

        g = ttk.LabelFrame(f, text="Test image for the trained model", padding=6)
        g.grid(row=5, column=0, sticky="ew")
        self._field(g, 0, "distribution", "test_kind", d.train_kind, "combo", list(KINDS_2D), help="distributions")
        self.test_desc = ttk.Label(g, text="", foreground="#555", wraplength=300)
        self.test_desc.grid(row=1, column=0, columnspan=2, sticky="w")
        self._field(g, 2, "seed", "test_seed", 1000)
        self._field(g, 3, "defocus range (empty = training)", "test_dfmax", "", help="defocus")
        self._noise_row(g, 4, "test_")
        self.test_btn = ttk.Button(g, text="New test image & reconstruct", command=self.on_test, state="disabled")
        self.test_btn.grid(row=5, column=0, columnspan=2, pady=(6, 0), sticky="w")

        self.model_lbl = tk.Label(f, text="model: not trained yet", foreground="#225", wraplength=320, height=4,
                                  anchor="nw", justify="left")   # fixed height: the controls do not move
        self.model_lbl.grid(row=6, column=0, sticky="w", pady=(8, 0))

        for name in ("M", "K"):
            self.v[name].trace_add("write", lambda *_: self._update_n())
        for name in ("n", "train_samples"):
            self.v[name].trace_add("write", lambda *_: self._update_mem())
        self.v["shrinkage"].trace_add("write", lambda *_: self._describe())
        self.v["train_kind"].trace_add("write", lambda *_: self._describe())
        self.v["test_kind"].trace_add("write", lambda *_: self._describe())
        self._describe()

    def _views(self, f):
        # figures (top) and log (bottom) in a split pane: drag the divider to resize; extra window space goes to
        # the figures only, so the log never grows on its own
        pw = tk.PanedWindow(f, orient="vertical", sashwidth=8, sashrelief="raised", borderwidth=0,
                            background="#d9d9d9", opaqueresize=True)
        pw.grid(row=0, column=0, sticky="nsew")
        f.rowconfigure(0, weight=1)
        f.columnconfigure(0, weight=1)
        self.panes = pw
        nb = ttk.Notebook(pw)
        pw.add(nb, stretch="always", minsize=260)
        self.nb = nb
        # --- tab 1: error of every training image
        t1 = ttk.Frame(nb, padding=4)
        nb.add(t1, text="Training evaluation")
        bar = ttk.Frame(t1)
        bar.grid(row=0, column=0, sticky="w")
        ttk.Label(bar, text="error measure:").grid(row=0, column=0, padx=(0, 6))
        self.metric = tk.StringVar(value="wave")
        for i, (val, lab) in enumerate((("wave", "exit wave (vs. ground truth)"),
                                        ("image", "TEM images (re-simulated vs. generated)"))):
            ttk.Radiobutton(bar, text=lab, value=val, variable=self.metric,
                            command=self._draw_training).grid(row=0, column=1 + i, padx=4)
        ttk.Button(bar, text="Save SVG", command=lambda: self._export("train")).grid(row=0, column=3, padx=(16, 0))
        ttk.Button(bar, text="How is the error computed?", command=lambda: self.helpwin.show("errors")).grid(
            row=0, column=4, padx=(8, 0))
        self.cv_train = tk.Canvas(t1, width=780, height=420, background="#ffffff", highlightthickness=0)
        self.cv_train.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        t1.rowconfigure(1, weight=1)
        t1.columnconfigure(0, weight=1)
        self.cv_train.create_text(390, 200, text="Train a model to see the error of every training image.",
                                  fill="#666666", font=("Segoe UI", -13))
        self.cv_train.bind("<Configure>", lambda e: self._later("train", self._draw_training))   # chart fits the tab
        # --- tab 2: generated vs reconstructed test image
        t2 = ttk.Frame(nb, padding=4)
        nb.add(t2, text="Test image comparison")
        bar = ttk.Frame(t2)
        bar.grid(row=0, column=0, sticky="w")
        self.j_scale = tk.Scale(bar, from_=1, to=8, orient="horizontal", label="TEM image: defocus j",
                                length=260, command=lambda *_: self._later("test", self._draw_test, 60))
        self.j_scale.grid(row=0, column=0)
        ttk.Button(bar, text="Save SVG", command=lambda: self._export("test")).grid(row=0, column=1, padx=16)
        ttk.Button(bar, text="How to read this figure", command=lambda: self.helpwin.show("test_figure")).grid(
            row=0, column=2)
        ttk.Button(bar, text="Errors", command=lambda: self.helpwin.show("errors")).grid(row=0, column=3, padx=4)
        ttk.Button(bar, text="Noise", command=lambda: self.helpwin.show("noise")).grid(row=0, column=4)
        zb = ttk.Frame(t2)
        zb.grid(row=1, column=0, sticky="w", pady=(2, 0))
        ttk.Label(zb, text="image size:").grid(row=0, column=0, padx=(0, 4))
        ttk.Button(zb, text="\u2212", width=3, command=lambda: self._zoom_step(-1)).grid(row=0, column=1)
        self.zoom_lbl = ttk.Label(zb, text="fit", width=11, anchor="center")
        self.zoom_lbl.grid(row=0, column=2)
        ttk.Button(zb, text="+", width=3, command=lambda: self._zoom_step(+1)).grid(row=0, column=3)
        ttk.Button(zb, text="Fit width", command=self._zoom_fit).grid(row=0, column=4, padx=(8, 0))
        ttk.Label(zb, text="(or Ctrl + mouse wheel;  Shift + wheel scrolls sideways)", foreground="#666").grid(
            row=0, column=5, padx=(10, 0))
        wrap = ttk.Frame(t2)
        wrap.grid(row=2, column=0, sticky="nsew")
        t2.rowconfigure(2, weight=1)
        t2.columnconfigure(0, weight=1)
        self.cv_test = tk.Canvas(wrap, width=640, height=470, background="#ffffff", highlightthickness=0)
        sb = ttk.Scrollbar(wrap, command=self.cv_test.yview)
        sbx = ttk.Scrollbar(wrap, orient="horizontal", command=self.cv_test.xview)
        self.cv_test.configure(yscrollcommand=sb.set, xscrollcommand=sbx.set)
        self.cv_test.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        sbx.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        cv = self.cv_test
        cv.bind("<MouseWheel>", lambda e: cv.yview_scroll(-e.delta // 120, "units"))
        cv.bind("<Shift-MouseWheel>", lambda e: cv.xview_scroll(-e.delta // 120, "units"))
        cv.bind("<Control-MouseWheel>", lambda e: self._zoom_step(1 if e.delta > 0 else -1))
        cv.bind("<Configure>", lambda e: self.fit and self._later("test", self._draw_test))   # fit follows width
        cv.create_text(320, 200, text="Generate a test image to compare it with its reconstruction.",
                       fill="#666666", font=("Segoe UI", -13))

        lf = ttk.LabelFrame(pw, text="Log  (drag the grey divider above to resize)", padding=4)
        pw.add(lf, stretch="never", minsize=70)
        self.log_txt = tk.Text(lf, height=8, width=110, font=("Consolas", 9), state="disabled", wrap="word")
        sb = ttk.Scrollbar(lf, command=self.log_txt.yview)
        self.log_txt.configure(yscrollcommand=sb.set)
        self.log_txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        lf.rowconfigure(0, weight=1)
        lf.columnconfigure(0, weight=1)

    # ------------------------------------------------------------------ helpers
    def _describe(self):
        self.reg_lbl.configure(text=REGULARISERS[self.v["shrinkage"].get() == shrinkage_label(True)])
        self.train_desc.configure(text=DESCRIPTIONS.get(self.v["train_kind"].get(), ""))
        self.test_desc.configure(text=DESCRIPTIONS.get(self.v["test_kind"].get(), ""))

    def _update_n(self):
        try:
            M = int(self.v["M"].get())
        except ValueError:
            return
        vals = [n for n in (16, 32, 64, 128, 256) if M % n == 0]
        self.n_box.configure(values=vals)
        if self.v["n"].get() not in map(str, vals):
            self.v["n"].set("64")
        self._update_mem()

    def _update_mem(self):
        try:
            n, M, K, B = (int(self.v[k].get()) for k in ("n", "M", "K", "train_samples"))
        except ValueError:
            return
        est = mem_estimate(n, M, K, B, True)
        ram = total_ram_bytes()
        self.mem_lbl.configure(text=f"N = {n * n}, Phi = {16 * n ** 4 / GB:.2f} GB, est. peak (training) "
                                    f"{est / GB:.1f} GB of {ram / GB:.0f} GB RAM",
                               foreground="#a00" if est > 0.8 * ram else "#555")

    def config(self):
        v = self.v
        noise, level, filt = self._noise("train_")
        cfg = TEMConfig(M=int(v["M"].get()), n=int(v["n"].get()), K=int(v["K"].get()),
                        dfmax=float(v["dfmax"].get()), nu=float(v["nu"].get()),
                        smooth=v["shrinkage"].get() == shrinkage_label(True), train_kind=v["train_kind"].get(),
                        train_samples=int(v["train_samples"].get()), train_seed=int(v["train_seed"].get()),
                        sparsity=float(v["sparsity"].get()), phase=float(v["phase"].get()),
                        dict_seed=int(v["dict_seed"].get()), anchor=v["anchor"].get(),
                        gs_iters=int(v["gs_iters"].get()), iters=int(v["iters"].get()),
                        noise=noise, noise_level=level, noise_filter=filt)
        if cfg.M % cfg.n:
            raise ValueError("n must divide M")
        if not (0 < cfg.sparsity <= 1):
            raise ValueError("sparsity must be in (0, 1]")
        check_nu(cfg.nu)
        return cfg

    def log(self, msg):                                   # thread-safe
        self.q.put(("log", msg))

    def _append(self, msg):
        """Read-only, scrollable log.  Follows new lines only while you are at the bottom, so scrolling up to read
        older lines is not interrupted."""
        t = self.log_txt
        at_end = t.yview()[1] >= 0.999
        t.configure(state="normal")
        t.insert("end", time.strftime("%H:%M:%S  ") + msg + "\n")
        t.configure(state="disabled")
        if at_end:
            t.see("end")

    def _later(self, key, fn, ms=120):
        """Run fn once after ms (re-scheduling cancels the pending call): smooth resizing, slider and zoom."""
        job = self._jobs.pop(key, None)
        if job is not None:
            self.root.after_cancel(job)
        self._jobs[key] = self.root.after(ms, fn)

    def _freeze_layout(self):
        """Fix the window size and the figure/log split at their current values.  Tk otherwise resizes the
        window whenever a widget asks for more room (e.g. a longer model description) and hands the extra space
        to the panes; now sizes change only when the user resizes the window or drags the divider."""
        r = self.root
        r.update_idletasks()
        if not r.winfo_ismapped():                       # 1st call: window size from the widgets, capped by screen
            w = min(r.winfo_reqwidth(), r.winfo_screenwidth() - 40)
            h = min(r.winfo_reqheight(), r.winfo_screenheight() - 80)
            r.geometry(f"{w}x{h}")
            r.minsize(900, 560)
            return
        nb, lf = (r.nametowidget(str(p)) for p in self.panes.panes())   # 2nd call: explicit split
        total = self.panes.winfo_height()
        log_h = min(lf.winfo_reqheight(), max(110, total // 3))          # ~8 lines, at most a third
        self.panes.paneconfigure(lf, height=log_h)
        self.panes.paneconfigure(nb, height=max(260, total - log_h - int(self.panes.cget("sashwidth"))))
        r.geometry(f"{r.winfo_width()}x{r.winfo_height()}")

    # ------------------------------------------------------------------ zoom of the test figure
    def _fit_zoom(self):
        """Zoom at which the three image columns fill the visible width to the right of the text column."""
        z = comparison_panel_for_width(self.cv_test.winfo_width()) / PANEL
        return min(max(z, ZOOMS[0]), ZOOMS[-1])

    def _set_zoom(self, z):
        """Fixed image size (leaves 'Fit width' mode)."""
        z = min(max(z, ZOOMS[0]), ZOOMS[-1])
        if not self.fit and abs(z - self.zoom) < 1e-9:
            return
        self.fit, self.zoom = False, z
        self.zoom_lbl.configure(text=f"{100 * z:.0f} %")
        self._later("test", self._draw_test, 60)

    def _zoom_step(self, d):
        cur = self._fit_zoom() if self.fit else self.zoom
        if d > 0:
            self._set_zoom(next((z for z in ZOOMS if z > cur + 1e-9), ZOOMS[-1]))
        else:
            self._set_zoom(next((z for z in reversed(ZOOMS) if z < cur - 1e-9), ZOOMS[0]))

    def _zoom_fit(self):
        """'Fit width' mode (default): the panels follow the visible width, also when the window is resized."""
        self.fit = True
        self._later("test", self._draw_test, 60)

    def _busy(self, on, training=False):
        self.train_btn.configure(state="disabled" if on else "normal")
        self.test_btn.configure(state="disabled" if on or self.ex is None else "normal")
        self.stop_btn.configure(state="normal" if on and training else "disabled")

    def _run(self, fn, done, training=False):
        self._busy(True, training)

        def work():
            try:
                self.q.put(("done", done, fn()))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                if item[0] == "log":
                    self._append(item[1])
                elif item[0] == "call":                   # UI update from the worker, job still running
                    item[1](item[2])
                elif item[0] == "done":
                    self._busy(False)
                    item[1](item[2])
                else:
                    self._busy(False)
                    self._append("ERROR\n" + item[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _save(self):
        (ROOT / "results").mkdir(exist_ok=True)
        path = ROOT / "results" / f"tem2d_gui_{self.session}.json"
        rep = self.ex.report()
        rep["previous_runs"] = getattr(self, "previous", [])
        json.dump(rep, open(path, "w"), indent=1)
        return path.relative_to(ROOT)

    # ------------------------------------------------------------------ actions
    def on_train(self):
        try:
            cfg = self.config()
        except ValueError as e:
            messagebox.showerror("Invalid option", str(e))
            return
        est = mem_estimate(cfg.n, cfg.M, cfg.K, cfg.train_samples, cfg.iters > 0)
        if est > 0.8 * total_ram_bytes() and not messagebox.askyesno(
                "Memory", f"Estimated peak {est / GB:.1f} GB is close to or above the RAM. Continue?"):
            return
        if cfg.nu > NU_TESTED and not messagebox.askyesno(
                "nu outside the tested range",
                f"nu = {cfg.nu:g} is above the tested range (nu <= {NU_TESTED:g}). The shrinkage bias grows with "
                f"nu: measured exit-wave error on exact data at nu = 0.1 is ~27 % for Gaussian waves, ~9 % for "
                f"sparse waves. "
                f"Larger values are untested. Continue?"):
            return
        if cfg.train_kind == "weak_phase_object" and cfg.anchor not in ("auto", "flat"):
            self._append("note: spectral anchors fail for weak phase objects (findings §8); use auto/flat")
        if self.ex is not None:                           # keep the record of the previous model
            self.previous = getattr(self, "previous", []) + [self.ex.report()]
        self.stop_ev.clear()
        self._append(f"=== training: {cfg}")

        def job():
            ex = TEMExperiment(cfg, log=self.log)
            ex.generate_training()
            self.ex = ex
            ex.fit(stop=self.stop_ev.is_set)
            return ex

        self.ex = None
        self._run(job, self._trained, training=True)

    def _trained(self, ex):
        c, s = ex.cfg, ex.summary
        self.model_lbl.configure(text=f"model: n={c.n} (N={ex.N}), M={c.M}, K={c.K}, dfmax={c.dfmax}, nu={c.nu}, "
                                      f"{shrinkage_label(c.smooth)}; "
                                      f"trained on {c.train_samples} x {c.train_kind} (seed {c.train_seed}), "
                                      f"{s['steps']} certified steps; train error {s['layer_err_I']:.4f} -> "
                                      f"{s['layer_err_Phi']:.4f}")
        self._append(f"saved {self._save()}")
        self.nb.select(0)
        self._draw_training()
        for metric in ("wave", "image"):                  # both measures as files
            self._append(f"saved {self._write_svg(self._training_scene(metric), f'training_{metric}')}")

    def on_test(self):
        if self.ex is None:
            return
        try:
            kind, seed = self.v["test_kind"].get(), int(self.v["test_seed"].get())
            sp, ph = float(self.v["sparsity"].get()), float(self.v["phase"].get())
            anchor, gs = self.v["anchor"].get(), int(self.v["gs_iters"].get())
            noise, level, filt = self._noise("test_")
            txt = self.v["test_dfmax"].get().strip()
            dfmax = float(txt) if txt else None
            if dfmax is not None and dfmax < 0:
                raise ValueError("test defocus range must be >= 0 (empty = training range)")
        except ValueError as e:
            messagebox.showerror("Invalid option", str(e))
            return
        ex = self.ex
        dfnote = "same as training" if dfmax is None else f"test dfmax={dfmax:g}"
        self._append(f"=== test image: {kind}, seed {seed} (model n={ex.cfg.n}, K={ex.cfg.K}, training dfmax="
                     f"{ex.cfg.dfmax}, {dfnote}; instrument fields changed since training are ignored)")
        self._run(lambda: ex.test(kind, seed, sparsity=sp, phase=ph, anchor=anchor, gs_iters=gs,
                                  noise=noise, noise_level=level, noise_filter=filt, dfmax=dfmax, pool=TEST_POOL),
                  self._tested)

    def _tested(self, out):
        self.last_test, self.last_tag = out, self._model_tag()
        self.n_tests += 1
        K = len(out[0]["dfs"])
        self.j_scale.configure(to=K)
        self.j_scale.set(K)                               # largest defocus: most contrast
        self.nb.select(1)
        self._draw_test()
        self._append(f"saved {self._save()}")
        self._append(f"saved {self._write_svg(self._test_scene(PANEL_SVG), f'test{self.n_tests}_j{K}')}")

    # ------------------------------------------------------------------ figures
    def _model_tag(self):
        c = self.ex.cfg
        nz = "" if c.noise == "none" else f" ({noise_label(c.noise, c.noise_level, c.noise_filter)})"
        return (f"model: {c.train_samples} \u00d7 {c.train_kind}{nz}, {len(self.ex.hist)} steps, n = {c.n}, "
                f"K = {c.K}, \u0394f \u2208 [0, {c.dfmax:g}], \u03bd = {c.nu}, {shrinkage_label(c.smooth)}")

    def _training_scene(self, metric, width=780, height=420):
        return training_errors_scene(self.ex.summary["per_sample"], metric, model=self._model_tag(),
                                     width=width, height=height)

    def _test_scene(self, P):
        res, waves, images = self.last_test
        j = min(int(self.j_scale.get()), len(res["dfs"])) - 1
        return comparison_scene(res, waves, images, j, P=P, model=self.last_tag)

    def _draw_training(self):
        """The chart is laid out for the current size of its tab (redrawn when the tab is resized)."""
        if self.ex is None or "per_sample" not in self.ex.summary:
            return
        cv = self.cv_train
        w, h = max(cv.winfo_width(), 560), max(cv.winfo_height(), 320)
        draw_scene(cv, self._training_scene(self.metric.get(), w, h), self.refs["train"])

    def _draw_test(self):
        """Panels of PANEL x zoom pixels, re-rendered from the data (not a blurred enlargement); the scroll
        position is kept."""
        if self.last_test is None:
            return
        cv = self.cv_test
        if self.fit:
            self.zoom = self._fit_zoom()
            self.zoom_lbl.configure(text=f"fit ({100 * self.zoom:.0f} %)")
        xf, yf = cv.xview()[0], cv.yview()[0]
        draw_scene(cv, self._test_scene(round(PANEL * self.zoom)), self.refs["test"])
        cv.xview_moveto(xf)
        cv.yview_moveto(yf)

    def _write_svg(self, scene, name):
        d = ROOT / "results" / "figures"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"tem2d_gui_{self.session}_{name}.svg"
        path.write_text(to_svg(scene), encoding="utf-8")
        return path.relative_to(ROOT)

    def _export(self, which):
        if which == "train" and self.ex is not None and "per_sample" in self.ex.summary:
            m = self.metric.get()
            self._append(f"saved {self._write_svg(self._training_scene(m), f'training_{m}')}")
        elif which == "test" and self.last_test is not None:
            j = int(self.j_scale.get())
            P = max(PANEL_SVG, round(PANEL * self.zoom))      # a zoomed-in view keeps its resolution in the file
            self._append(f"saved {self._write_svg(self._test_scene(P), f'test{self.n_tests}_j{j}')}")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

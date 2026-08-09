"""MD Analyzer - Tkinter Desktop Application."""
from __future__ import annotations
import sys, os, threading, io, tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ── Force single-threaded BLAS/MKL — MUST be set BEFORE numpy import ──
# On Windows, MKL's internal threading conflicts with Python threads
# (e.g. ComputeThread), causing hard crashes (access violation) during
# FFT / linear algebra in background threads.
for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# ── PyInstaller onefile: add MEIPASS to Windows DLL search path ──
# This is needed so scipy .pyd files can find libblas/libcblas/liblapack
if hasattr(sys, "_MEIPASS"):
    os.add_dll_directory(sys._MEIPASS)

import numpy as np

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.font_manager as fm
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'SimHei', 'Microsoft YaHei', 'DejaVu Serif']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'

from core.state import AppState
from core.loader import load_universe, get_axis_limits
from core.density import compute_density
from analyzers.rdf.engine import compute as rdf_compute
from analyzers.rdf.ui import render_summary as rdf_summary, build_export_data as rdf_export
from analyzers.msd.engine import compute as msd_compute
from analyzers.msd.ui import render_summary as msd_summary, build_export_data as msd_export
from analyzers.hbond.engine import compute as hb_compute
from analyzers.hbond.ui import render_summary as hb_summary, build_export_data as hb_export
from analyzers.interface_energy.engine import compute as ie_compute, check_lammps
from analyzers.interface_energy.ui import render_summary as ie_summary, build_export_data as ie_export
from analyzers.spectral_heatflux.engine import compute as shf_compute
from analyzers.spectral_heatflux.ui import render_summary as shf_summary, build_export_data as shf_export
from analyzers.vdos.engine import compute_vdos as vd_compute
from analyzers.vdos.ui import render_summary as vd_summary, build_export_data as vd_export
from analyzers.ppr.engine import compute_ppr as pr_compute
from analyzers.ppr.ui import render_summary as pr_summary, build_export_data as pr_export
from core.exporter import build_download_buffer, save_config as cfg_save, load_config as cfg_load


class ComputeThread(threading.Thread):
    def __init__(self, state, compute_fn, ns_key, on_progress, on_done, on_error):
        super().__init__(daemon=True)
        self.state = state; self.compute_fn = compute_fn; self.ns_key = ns_key
        self.on_progress = on_progress; self.on_done = on_done; self.on_error = on_error
        self._pause_event = threading.Event()
        self._pause_event.set()  # initially not paused
        self._kill_event = threading.Event()

    def pause(self):
        self._pause_event.clear()

    def resume(self):
        self._pause_event.set()

    def kill(self):
        self._kill_event.set()
        self.resume()  # unpause so the thread can check kill_event and exit

    def run(self):
        # Share events with engine via state namespace
        ns = getattr(self.state, self.ns_key)
        ns["_pause_event"] = self._pause_event
        ns["_kill_event"] = self._kill_event
        try:
            results = self.compute_fn(self.state)
            if self._kill_event.is_set():
                self.on_error("已终止")
            else:
                self.on_done(results)
        except Exception as e:
            self.on_error(str(e))
        finally:
            ns.pop("_pause_event", None)
            ns.pop("_kill_event", None)


class App:
    """MD Analyzer: left sidebar = universal; right = tabbed plots + per-tab settings."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("MD 分析器")
        self.root.geometry("1450x900")
        self.root.minsize(1050, 680)

        self.state = AppState()
        self.results = {}
        self._tasks = []            # multi-task list
        self._task_counter = 0       # auto-increment task ID
        self._active_task_id = None  # currently running task ID
        self._compute_thread = None
        self._poll_id = None
        self._slider_lo = 0.0; self._slider_hi = 1.0; self._slider_lock = False
        self._density_frame_start = 0; self._density_frame_end = 0
        self._plot_style = tk.StringVar(value="o-")
        self._legend_loc = tk.StringVar(value="best")
        self._legend_x = tk.DoubleVar(value=0.0)
        self._legend_y = tk.DoubleVar(value=0.0)
        self._legend_use_anchor = tk.BooleanVar(value=False)

        self._build_menu()
        self._build_ui()

    def mainloop(self):
        self.root.mainloop()

    # ═══════════════════════════════════════
    # Menu
    # ═══════════════════════════════════════
    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="加载配置...", command=self._load_config)
        file_menu.add_command(label="保存配置...", command=self._save_config)
        file_menu.add_separator()
        file_menu.add_command(label="导出数据...", command=self._export_data)

        export_img_menu = tk.Menu(file_menu, tearoff=0)
        export_img_menu.add_command(label="密度分布图", command=lambda: self._export_plot("density"))
        export_img_menu.add_command(label="g(r) 图", command=lambda: self._export_plot("gr"))
        export_img_menu.add_command(label="CN(r) 图", command=lambda: self._export_plot("cn"))
        export_img_menu.add_command(label="MSD 图", command=lambda: self._export_plot("msd"))
        export_img_menu.add_command(label="HB 图", command=lambda: self._export_plot("hb"))
        file_menu.add_cascade(label="导出图片", menu=export_img_menu)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.destroy)
        menubar.add_cascade(label="文件", menu=file_menu)

    # ═══════════════════════════════════════
    # Scrollable helper
    # ═══════════════════════════════════════
    def _make_scrollable(self, parent, width=None):
        """Wrap content in a scrollable canvas. Scrollbar only shows on overflow."""
        outer = ttk.Frame(parent)
        canvas = tk.Canvas(outer, highlightthickness=0, width=width, bd=0)
        inner = ttk.Frame(canvas)
        inner_id = canvas.create_window((0, 0), window=inner, anchor=tk.NW)
        # Track scrollbar
        sb_var = {"bar": None}

        def _update():
            canvas.update_idletasks()
            inner_h = inner.winfo_height()
            canvas_h = canvas.winfo_height()
            if inner_h > canvas_h + 2:
                if sb_var["bar"] is None:
                    sb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
                    sb.pack(side=tk.RIGHT, fill=tk.Y)
                    canvas.configure(yscrollcommand=sb.set)
                    sb_var["bar"] = sb
                canvas.configure(scrollregion=(0, 0, inner.winfo_width(), inner_h))
            else:
                if sb_var["bar"] is not None:
                    sb_var["bar"].destroy()
                    sb_var["bar"] = None
                    canvas.configure(yscrollcommand="")
                canvas.configure(scrollregion=(0, 0, 0, 0))
                canvas.yview_moveto(0)

        def _on_inner(event):
            canvas.after(50, _update)
        inner.bind("<Configure>", _on_inner)
        def _on_canvas(event):
            canvas.itemconfig(inner_id, width=event.width)
            canvas.after(50, _update)
        canvas.bind("<Configure>", _on_canvas)

        def _mw(e):
            canvas.yview_scroll(-1 * (e.delta // 120), "units")
        canvas.bind("<MouseWheel>", _mw)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return outer, inner

    # ═══════════════════════════════════════
    # Layout: left sidebar + right notebook
    # ═══════════════════════════════════════
    def _build_ui(self):
        # Left sidebar — universal settings with scroll
        sidebar_outer, sidebar_inner = self._make_scrollable(self.root, width=320)
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(4, 0), pady=4)
        self._build_sidebar(sidebar_inner)

        # Right — notebook
        self._notebook = ttk.Notebook(self.root)
        self._notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=4)
        self._build_density_tab()
        self._build_rdf_tab()
        self._build_msd_tab()
        self._build_hb_tab()
        self._build_ie_tab()
        self._build_shf_tab()
        self._build_vdos_tab()
        self._build_ppr_tab()
        self._build_summary_tab()
        self._build_log_tab()

        # Status bar
        self._status_var = tk.StringVar(value="就绪 — 请加载数据文件和轨迹文件")
        s = ttk.Label(self.root, textvariable=self._status_var, relief=tk.SUNKEN, anchor=tk.W)
        s.pack(side=tk.BOTTOM, fill=tk.X)

    # ═══════════════════════════════════════
    # SIDEBAR — universal
    # ═══════════════════════════════════════
    def _build_sidebar(self, parent):
        # Data Files
        g1 = ttk.LabelFrame(parent, text="数据文件", padding=4)
        g1.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(g1, text="数据:").grid(row=0, column=0, sticky="w", pady=1)
        self._data_var = tk.StringVar()
        ttk.Entry(g1, textvariable=self._data_var).grid(row=0, column=1, sticky="ew", padx=2)
        ttk.Button(g1, text="...", width=3, command=lambda: self._browse("data")).grid(row=0, column=2)
        ttk.Label(g1, text="轨迹:").grid(row=1, column=0, sticky="w", pady=1)
        self._traj_var = tk.StringVar()
        ttk.Entry(g1, textvariable=self._traj_var).grid(row=1, column=1, sticky="ew", padx=2)
        ttk.Button(g1, text="...", width=3, command=lambda: self._browse("traj")).grid(row=1, column=2)
        self._load_btn = ttk.Button(g1, text="加载文件", command=self._load_files)
        self._load_btn.grid(row=2, column=0, columnspan=3, pady=4, sticky="ew")
        g1.columnconfigure(1, weight=1)

        # ── Task List ──
        g5 = ttk.LabelFrame(parent, text="计算任务", padding=4)
        g5.pack(fill=tk.BOTH, expand=True, padx=2, pady=(6, 2))
        self._task_inner = ttk.Frame(g5)
        self._task_inner.pack(fill=tk.BOTH, expand=True)
        ttk.Label(self._task_inner, text="暂无任务，请在密度或RDF标签页中添加", foreground="gray").pack(pady=6)
        self._task_empty_label = self._task_inner.winfo_children()[-1]

    # ═══════════════════════════════════════
    # TABS (each with own settings panel)
    # ═══════════════════════════════════════

    def _build_density_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="密度分布")

        # Left: settings
        settings_outer, settings = self._make_scrollable(outer, width=280)
        settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # --- Atom Type Selection ---
        self._density_type_frame = ttk.LabelFrame(settings, text="原子类型", padding=4)
        self._density_type_frame.pack(fill=tk.X, padx=2, pady=2)
        self._density_type_vars = {}  # {type_id: tk.BooleanVar}
        ttk.Label(self._density_type_frame, text="加载文件后可选", foreground="gray").pack(pady=2)
        self._density_type_placeholder = self._density_type_frame.winfo_children()[-1]

        # --- Axis ---
        g_ax = ttk.LabelFrame(settings, text="坐标轴", padding=4)
        g_ax.pack(fill=tk.X, padx=2, pady=2)
        self._axis_var = tk.StringVar(value="z")
        axf = ttk.Frame(g_ax); axf.pack()
        for v, lb in [("x", "X"), ("y", "Y"), ("z", "Z"), ("radial", "径向")]:
            ttk.Radiobutton(axf, text=lb, value=v, variable=self._axis_var,
                            command=self._on_axis).pack(side=tk.LEFT, padx=4)

        # --- Plot Style ---
        gs = ttk.LabelFrame(settings, text="绘图风格", padding=4)
        gs.pack(fill=tk.X, padx=2, pady=2)
        sf = ttk.Frame(gs); sf.pack()
        for val, label in [("o-", "点线图"), ("-", "折线图"), ("o", "散点图")]:
            ttk.Radiobutton(sf, text=label, value=val, variable=self._plot_style,
                            command=self._on_style_changed).pack(side=tk.LEFT, padx=3)

        # Legend position controls
        lf = ttk.Frame(gs); lf.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(lf, text="图例:").pack(side=tk.LEFT)
        loc_cb = ttk.Combobox(lf, textvariable=self._legend_loc, state="readonly", width=12,
                              values=["best", "upper right", "upper left", "lower right",
                                      "lower left", "center right", "upper center"])
        loc_cb.pack(side=tk.LEFT, padx=2)
        loc_cb.bind("<<ComboboxSelected>>", lambda e: self._on_style_changed())

        lf2 = ttk.Frame(gs); lf2.pack(fill=tk.X, pady=(2, 0))
        ttk.Checkbutton(lf2, text="自定义坐标 (x, y):", variable=self._legend_use_anchor,
                        command=self._on_style_changed).pack(side=tk.LEFT)
        ttk.Spinbox(lf2, from_=-5.0, to=5.0, increment=0.1, textvariable=self._legend_x,
                    width=5, command=self._on_style_changed).pack(side=tk.LEFT, padx=2)
        ttk.Spinbox(lf2, from_=-5.0, to=5.0, increment=0.1, textvariable=self._legend_y,
                    width=5, command=self._on_style_changed).pack(side=tk.LEFT)

        # --- Frame selection ---
        gf = ttk.LabelFrame(settings, text="帧选择", padding=4)
        gf.pack(fill=tk.X, padx=2, pady=2)
        self._density_frame_mode = tk.StringVar(value="single")
        fm1 = ttk.Frame(gf); fm1.pack(fill=tk.X)
        ttk.Radiobutton(fm1, text="单帧", value="single",
                        variable=self._density_frame_mode,
                        command=self._on_density_frame_changed).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(fm1, text="平均", value="range",
                        variable=self._density_frame_mode,
                        command=self._on_density_frame_changed).pack(side=tk.LEFT, padx=4)
        fm2 = ttk.Frame(gf); fm2.pack(fill=tk.X, pady=2)
        self._frame_from_var = tk.IntVar(value=0)
        self._frame_to_var = tk.IntVar(value=0)
        ttk.Label(fm2, text="从:").pack(side=tk.LEFT)
        self._frame_from_spin = ttk.Spinbox(fm2, from_=0, to=0, increment=1,
                                            textvariable=self._frame_from_var, width=6,
                                            command=self._on_density_frame_changed)
        self._frame_from_spin.pack(side=tk.LEFT, padx=2)
        ttk.Label(fm2, text="到:").pack(side=tk.LEFT, padx=(6, 2))
        self._frame_to_spin = ttk.Spinbox(fm2, from_=0, to=0, increment=1,
                                          textvariable=self._frame_to_var, width=6,
                                          command=self._on_density_frame_changed)
        self._frame_to_spin.pack(side=tk.LEFT, padx=2)
        self._frame_info_label = ttk.Label(fm2, text="共 0 帧")
        self._frame_info_label.pack(side=tk.LEFT, padx=6)

        # --- Region ---
        gr = ttk.LabelFrame(settings, text="空间区域", padding=4)
        gr.pack(fill=tk.X, padx=2, pady=2)
        modes = ["独立模式", "统一模式", "全区域"]
        self._mode_var = tk.StringVar(value=modes[0])
        mc = ttk.Combobox(gr, textvariable=self._mode_var, values=modes, state="readonly", width=12)
        mc.pack(fill=tk.X, pady=2)
        mc.bind("<<ComboboxSelected>>", self._on_region_mode)
        self._ref_min_var = tk.DoubleVar(); self._ref_max_var = tk.DoubleVar()
        self._tgt_min_var = tk.DoubleVar(); self._tgt_max_var = tk.DoubleVar()
        for label, var, tag in (
            ("参考下限", self._ref_min_var, "ref_min"), ("参考上限", self._ref_max_var, "ref_max"),
            ("目标下限", self._tgt_min_var, "tgt_min"), ("目标上限", self._tgt_max_var, "tgt_max"),
        ):
            row = ttk.Frame(gr); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=label, width=7).pack(side=tk.LEFT)
            s = ttk.Scale(row, from_=0, to=1000, variable=var,
                          command=lambda v, t=tag: self._on_slider(t, float(v)))
            s.pack(side=tk.LEFT, fill=tk.X, expand=True)
            lbl = ttk.Label(row, text="0.0", width=6); lbl.pack(side=tk.RIGHT)
            setattr(self, f"_lbl_{tag}", lbl)

        # Task name + Add button
        gtask_den = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gtask_den.pack(fill=tk.X, padx=2, pady=(6, 2))
        tnfd = ttk.Frame(gtask_den); tnfd.pack(fill=tk.X)
        ttk.Label(tnfd, text="任务名:").pack(side=tk.LEFT)
        self._density_task_name = tk.StringVar()
        ttk.Entry(tnfd, textvariable=self._density_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 2))
        ttk.Button(tnfd, text="+ 添加", command=self._add_density_task).pack(side=tk.RIGHT)

        # Export buttons
        gexp_den = ttk.LabelFrame(settings, text="导出", padding=4)
        gexp_den.pack(fill=tk.X, padx=2, pady=2)
        expd = ttk.Frame(gexp_den); expd.pack(fill=tk.X)
        ttk.Button(expd, text="图片", command=lambda: self._export_plot("density")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(expd, text="数据", command=self._export_density_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # Right: density plot
        plot_top = ttk.Frame(outer)
        plot_top.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(plot_top, text="显示:").pack(side=tk.LEFT)
        self._density_type_filter_var = tk.StringVar(value="全部显示")
        self._density_type_filter = ttk.Combobox(plot_top, textvariable=self._density_type_filter_var,
                                                  state="readonly", width=14, values=["全部显示"])
        self._density_type_filter.pack(side=tk.LEFT, padx=2)
        self._density_type_filter.bind("<<ComboboxSelected>>", lambda e: self._render_density())

        self._density_label = ttk.Label(outer)
        self._density_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)
        self._type_label = ttk.Label(outer, text="", anchor="w")
        self._type_label.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=2)

    def _build_rdf_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="RDF")

        # --- Left: settings ---
        settings_outer, settings = self._make_scrollable(outer, width=280)
        settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # RDF Parameters
        gp = ttk.LabelFrame(settings, text="RDF 参数", padding=4)
        gp.pack(fill=tk.X, padx=2, pady=2)
        self._rmax_var = tk.DoubleVar(value=12.0)
        self._dr_var = tk.DoubleVar(value=0.05)
        self._frames_var = tk.IntVar(value=100)
        for label, var, from_, to_, inc in [
            ("r_max (Å):", self._rmax_var, 5, 30, 1),
            ("dr (Å):", self._dr_var, 0.01, 0.5, 0.01),
            ("采样帧数:", self._frames_var, 10, 500, 10),
        ]:
            row = ttk.Frame(gp); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
            ttk.Spinbox(row, from_=from_, to=to_, increment=inc, textvariable=var,
                       width=8).pack(side=tk.RIGHT)

        # Atom Pair Selection
        gpr = ttk.LabelFrame(settings, text="原子对", padding=4)
        gpr.pack(fill=tk.X, padx=2, pady=2)
        pf = ttk.Frame(gpr); pf.pack(fill=tk.X)
        self._rdf_ref_combo = ttk.Combobox(pf, state="readonly", width=10)
        self._rdf_ref_combo.pack(side=tk.LEFT, padx=1)
        ttk.Label(pf, text="→").pack(side=tk.LEFT, padx=2)
        self._rdf_tgt_combo = ttk.Combobox(pf, state="readonly", width=10)
        self._rdf_tgt_combo.pack(side=tk.LEFT, padx=1)
        bf = ttk.Frame(gpr); bf.pack(fill=tk.X, pady=2)
        ttk.Button(bf, text="+ 添加", command=self._add_rdf_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(bf, text="✕ 删除", command=self._remove_rdf_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._rdf_pair_list = tk.Listbox(gpr, height=4)
        self._rdf_pair_list.pack(fill=tk.X, pady=1)

        # Region selection
        self._rdf_region_vars = {}
        self._build_region_ui(settings, self._rdf_region_vars, "rdf")

        # Task name + Add button
        gtask = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gtask.pack(fill=tk.X, padx=2, pady=(6, 2))
        tnf = ttk.Frame(gtask); tnf.pack(fill=tk.X)
        ttk.Label(tnf, text="任务名:").pack(side=tk.LEFT)
        self._rdf_task_name = tk.StringVar()
        ttk.Entry(tnf, textvariable=self._rdf_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 2))
        ttk.Button(tnf, text="+ 添加", command=self._add_rdf_task).pack(side=tk.RIGHT)

        # Export buttons
        gexp = ttk.LabelFrame(settings, text="导出", padding=4)
        gexp.pack(fill=tk.X, padx=2, pady=2)
        exp_btns = ttk.Frame(gexp); exp_btns.pack(fill=tk.X)
        ttk.Button(exp_btns, text="图片 (g(r))", command=lambda: self._export_plot("gr")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(exp_btns, text="数据", command=self._export_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # --- Right: toolbar + plots ---
        right_rdf = ttk.Frame(outer)
        right_rdf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Toolbar above plots
        rdf_toolbar = ttk.Frame(right_rdf)
        rdf_toolbar.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(rdf_toolbar, text="显示:").pack(side=tk.LEFT)
        self._rdf_pair_filter_var = tk.StringVar(value="全部叠加")
        self._rdf_pair_filter = ttk.Combobox(rdf_toolbar, textvariable=self._rdf_pair_filter_var,
                                              state="readonly", width=16)
        self._rdf_pair_filter.pack(side=tk.LEFT, padx=4)
        self._rdf_pair_filter.bind("<<ComboboxSelected>>", lambda e: self._on_pair_filter_changed())

        # Plots
        canvas_panel = ttk.Frame(right_rdf)
        canvas_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._rdf_canvas = tk.Canvas(canvas_panel, highlightthickness=0, bg="#f0f0f0")
        v_scroll = ttk.Scrollbar(canvas_panel, orient=tk.VERTICAL, command=self._rdf_canvas.yview)
        h_scroll = ttk.Scrollbar(outer, orient=tk.HORIZONTAL, command=self._rdf_canvas.xview)

        self._rdf_canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        self._rdf_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        self._rdf_plot_frame = ttk.Frame(self._rdf_canvas)
        self._rdf_canvas_win = self._rdf_canvas.create_window(
            (0, 0), window=self._rdf_plot_frame, anchor=tk.NW,
        )

        self._gr_label = ttk.Label(self._rdf_plot_frame)
        self._gr_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)
        self._cn_label = ttk.Label(self._rdf_plot_frame)
        self._cn_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        self._rdf_plot_frame.bind("<Configure>",
            lambda e: self._rdf_canvas.configure(scrollregion=self._rdf_canvas.bbox("all")))
        self._rdf_canvas.bind("<Configure>", self._on_rdf_canvas_configure)

        # Mouse wheel
        self._rdf_canvas.bind("<MouseWheel>", self._on_rdf_mousewheel)
        self._rdf_canvas.bind("<Shift-MouseWheel>", self._on_rdf_shift_mousewheel)
        self._bind_scroll_recursive(self._rdf_plot_frame)

    def _build_msd_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="MSD")

        # --- Left: settings ---
        settings_outer, settings = self._make_scrollable(outer, width=280)
        settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # Atom type
        gp = ttk.LabelFrame(settings, text="分析选项", padding=4)
        gp.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(gp, text="原子类型 (可多选):").pack(anchor="w")
        self._msd_type_frame = ttk.Frame(gp)
        self._msd_type_frame.pack(fill=tk.X, pady=1)
        self._msd_type_vars = {}
        ttk.Label(self._msd_type_frame, text="加载文件后可选", foreground="gray").pack(pady=2)

        # Add/Remove buttons
        bf = ttk.Frame(gp); bf.pack(fill=tk.X, pady=2)
        ttk.Button(bf, text="+ 添加", command=self._add_msd_selection).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(bf, text="✕ 删除", command=self._remove_msd_selection).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._msd_listbox = tk.Listbox(gp, height=4)
        self._msd_listbox.pack(fill=tk.X, pady=1)

        # Region selection (shared UI — includes Box/Spherical/Interface)
        self._msd_region_vars = {}
        self._build_region_ui(settings, self._msd_region_vars, "msd")

        # Parameters
        gp2 = ttk.LabelFrame(settings, text="MSD 参数", padding=4)
        gp2.pack(fill=tk.X, padx=2, pady=2)
        self._msd_timestep_var = tk.DoubleVar(value=0.0005)
        self._msd_fit_start_var = tk.IntVar(value=9)
        self._msd_com_var = tk.BooleanVar(value=True)
        self._msd_fit_show_var = tk.BooleanVar(value=True)
        row1 = ttk.Frame(gp2); row1.pack(fill=tk.X, pady=1)
        ttk.Label(row1, text="每帧时间 (ps)").pack(side=tk.LEFT)
        ttk.Spinbox(row1, from_=0.0001, to=10.0, increment=0.0001, textvariable=self._msd_timestep_var, width=8).pack(side=tk.RIGHT)
        row2 = ttk.Frame(gp2); row2.pack(fill=tk.X, pady=1)
        ttk.Label(row2, text="拟合起始帧").pack(side=tk.LEFT)
        ttk.Spinbox(row2, from_=0, to=500, increment=1, textvariable=self._msd_fit_start_var, width=8).pack(side=tk.RIGHT)
        ttk.Checkbutton(gp2, text="扣除质心漂移", variable=self._msd_com_var).pack(anchor="w")
        ttk.Checkbutton(gp2, text="显示拟合线", variable=self._msd_fit_show_var).pack(anchor="w")

        # Task name + Add button
        gtask_msd = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gtask_msd.pack(fill=tk.X, padx=2, pady=(6, 2))
        tnfm = ttk.Frame(gtask_msd); tnfm.pack(fill=tk.X)
        ttk.Label(tnfm, text="任务名:").pack(side=tk.LEFT)
        self._msd_task_name = tk.StringVar()
        ttk.Entry(tnfm, textvariable=self._msd_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 2))
        ttk.Button(tnfm, text="+ 添加", command=self._add_msd_task).pack(side=tk.RIGHT)

        # Export buttons
        gexp_msd = ttk.LabelFrame(settings, text="导出", padding=4)
        gexp_msd.pack(fill=tk.X, padx=2, pady=2)
        expb_msd = ttk.Frame(gexp_msd); expb_msd.pack(fill=tk.X)
        ttk.Button(expb_msd, text="图片", command=lambda: self._export_plot("msd")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(expb_msd, text="数据", command=self._export_msd_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # --- Right: plot with toolbar ---
        right_frame = ttk.Frame(outer)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Toolbar above plot
        toolbar = ttk.Frame(right_frame)
        toolbar.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(toolbar, text="显示:").pack(side=tk.LEFT)
        self._msd_chart_var = tk.StringVar(value="叠加")
        self._msd_chart_combo = ttk.Combobox(toolbar, textvariable=self._msd_chart_var,
            state="readonly", width=10, values=["叠加", "独立"])
        self._msd_chart_combo.pack(side=tk.LEFT, padx=4)
        self._msd_chart_combo.bind("<<ComboboxSelected>>", lambda e: self._render_msd())
        # Plot
        self._msd_label = ttk.Label(right_frame)
        self._msd_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

    def _build_hb_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="H-Bond")
        settings_outer, settings = self._make_scrollable(outer, width=280)
        settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # HB Pair
        gp = ttk.LabelFrame(settings, text="氢键对 (D-H...A)", padding=4)
        gp.pack(fill=tk.X, padx=2, pady=2)
        self._hb_don_var = tk.StringVar(); self._hb_hyd_var = tk.StringVar(); self._hb_acc_var = tk.StringVar()
        self._hb_combos = []
        for lbl, var in [("Donor", self._hb_don_var), ("Hydrogen", self._hb_hyd_var), ("Acceptor", self._hb_acc_var)]:
            row = ttk.Frame(gp); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            cb = ttk.Combobox(row, textvariable=var, state="readonly", width=14)
            cb.pack(side=tk.RIGHT)
            self._hb_combos.append(cb)
        lbf = ttk.Frame(gp); lbf.pack(fill=tk.X, pady=1)
        ttk.Label(lbf, text="标签:").pack(side=tk.LEFT)
        self._hb_label_var = tk.StringVar()
        ttk.Entry(lbf, textvariable=self._hb_label_var, width=16).pack(side=tk.RIGHT)
        bf = ttk.Frame(gp); bf.pack(fill=tk.X, pady=2)
        ttk.Button(bf, text="+ 添加", command=self._add_hb_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(bf, text="✕ 删除", command=self._remove_hb_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._hb_pair_list = tk.Listbox(gp, height=4)
        self._hb_pair_list.pack(fill=tk.X, pady=1)

        # Region (shared)
        self._hb_region_vars = {}
        self._build_region_ui(settings, self._hb_region_vars, "hb")

        # Criteria
        gc = ttk.LabelFrame(settings, text="HB 判据", padding=4)
        gc.pack(fill=tk.X, padx=2, pady=2)
        self._hb_da_var = tk.DoubleVar(value=3.5); self._hb_ang_var = tk.IntVar(value=150)
        self._hb_ts_var = tk.DoubleVar(value=0.5); self._hb_de_var = tk.IntVar(value=1000)
        self._hb_bi_var = tk.BooleanVar(value=True)
        for lbl, var, lo, hi, inc in [("D-A cutoff", self._hb_da_var, 1.0, 10.0, 0.1),
                                       ("Angle cutoff", self._hb_ang_var, 90, 180, 5)]:
            row = ttk.Frame(gc); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Spinbox(row, from_=lo, to=hi, increment=inc, textvariable=var, width=6).pack(side=tk.RIGHT)
        c1 = ttk.Frame(gc); c1.pack(fill=tk.X, pady=1)
        ttk.Label(c1, text="Timestep (fs):").pack(side=tk.LEFT)
        ttk.Spinbox(c1, from_=0.01, to=10.0, increment=0.1, textvariable=self._hb_ts_var, width=6).pack(side=tk.RIGHT)
        c2 = ttk.Frame(gc); c2.pack(fill=tk.X, pady=1)
        ttk.Label(c2, text="Dump every:").pack(side=tk.LEFT)
        ttk.Spinbox(c2, from_=1, to=100000, increment=100, textvariable=self._hb_de_var, width=6).pack(side=tk.RIGHT)
        ttk.Checkbutton(gc, text="Bi-exponential fit", variable=self._hb_bi_var).pack(anchor="w")

        # Task + Export
        gtask_hb = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gtask_hb.pack(fill=tk.X, padx=2, pady=(6, 2))
        tnf = ttk.Frame(gtask_hb); tnf.pack(fill=tk.X)
        ttk.Label(tnf, text="任务名:").pack(side=tk.LEFT)
        self._hb_task_name = tk.StringVar()
        ttk.Entry(tnf, textvariable=self._hb_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(tnf, text="+ 添加", command=self._add_hb_task).pack(side=tk.RIGHT)
        gexp_hb = ttk.LabelFrame(settings, text="导出", padding=4)
        gexp_hb.pack(fill=tk.X, padx=2, pady=2)
        exb = ttk.Frame(gexp_hb); exb.pack(fill=tk.X)
        ttk.Button(exb, text="图片", command=lambda: self._export_plot("hb")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(exb, text="数据", command=self._export_hb_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # Right: toolbar + plot
        right_hb = ttk.Frame(outer); right_hb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        hb_toolbar = ttk.Frame(right_hb); hb_toolbar.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(hb_toolbar, text="显示:").pack(side=tk.LEFT)
        self._hb_chart_var = tk.StringVar(value="C(t)")
        ttk.Combobox(hb_toolbar, textvariable=self._hb_chart_var, state="readonly", width=10,
                     values=["C(t)", "Counts"]).pack(side=tk.LEFT, padx=4)
        self._hb_chart_var.trace("w", lambda *a: self._render_hb())
        self._hb_plot_label = ttk.Label(right_hb)
        self._hb_plot_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

    def _build_ie_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="相互作用能")
        settings_ie_outer, settings = self._make_scrollable(outer, width=280)
        settings_ie_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # LAMMPS status
        gs = ttk.LabelFrame(settings, text="LAMMPS 状态", padding=4)
        gs.pack(fill=tk.X, padx=2, pady=2)
        self._ie_lammps_label = ttk.Label(gs, text="检测中...", foreground="gray")
        self._ie_lammps_label.pack(anchor="w")
        self.root.after(100, self._check_lammps_status)

        # In file
        gi = ttk.LabelFrame(settings, text="In 文件", padding=4)
        gi.pack(fill=tk.X, padx=2, pady=2)
        self._ie_in_var = tk.StringVar()
        ttk.Entry(gi, textvariable=self._ie_in_var).pack(fill=tk.X)
        bf_in = ttk.Frame(gi); bf_in.pack(fill=tk.X, pady=2)
        ttk.Button(bf_in, text="浏览", command=self._browse_ie_in).pack(side=tk.LEFT, padx=1)
        ttk.Button(bf_in, text="解析分组", command=self._parse_ie_groups).pack(side=tk.LEFT, padx=1)

        # Groups
        gg = ttk.LabelFrame(settings, text="原子分组", padding=4)
        gg.pack(fill=tk.X, padx=2, pady=2)
        self._ie_gname_var = tk.StringVar()
        row = ttk.Frame(gg); row.pack(fill=tk.X)
        ttk.Label(row, text="名称:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self._ie_gname_var, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="+", width=3, command=self._add_ie_group).pack(side=tk.RIGHT)
        self._ie_type_vars = {}
        self._ie_type_frame = ttk.Frame(gg)
        self._ie_type_frame.pack(fill=tk.X, pady=1)
        ttk.Label(self._ie_type_frame, text="加载后可选", foreground="gray").pack(pady=2)
        self._ie_group_list = tk.Listbox(gg, height=3)
        self._ie_group_list.pack(fill=tk.X, pady=1)
        ttk.Button(gg, text="✕ 删除选中", command=self._remove_ie_group).pack(anchor="e")

        # Pairs
        gp2 = ttk.LabelFrame(settings, text="配对", padding=4)
        gp2.pack(fill=tk.X, padx=2, pady=2)
        self._ie_pair_vars = [tk.StringVar(), tk.StringVar()]
        pf = ttk.Frame(gp2); pf.pack(fill=tk.X)
        self._ie_cb1 = ttk.Combobox(pf, textvariable=self._ie_pair_vars[0], state="readonly", width=10)
        self._ie_cb1.pack(side=tk.LEFT, padx=1)
        ttk.Label(pf, text="-").pack(side=tk.LEFT, padx=2)
        self._ie_cb2 = ttk.Combobox(pf, textvariable=self._ie_pair_vars[1], state="readonly", width=10)
        self._ie_cb2.pack(side=tk.LEFT, padx=1)
        ttk.Button(pf, text="+", width=3, command=self._add_ie_pair).pack(side=tk.RIGHT)
        self._ie_pair_list = tk.Listbox(gp2, height=2)
        self._ie_pair_list.pack(fill=tk.X, pady=1)
        ttk.Button(gp2, text="✕ 删除选中", command=self._remove_ie_pair).pack(anchor="e")

        # Region
        self._ie_region_vars = {}
        self._build_region_ui(settings, self._ie_region_vars, "ie")

        # Task + Export
        gtask = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gtask.pack(fill=tk.X, padx=2, pady=(6, 2))
        tnf = ttk.Frame(gtask); tnf.pack(fill=tk.X)
        ttk.Label(tnf, text="任务名:").pack(side=tk.LEFT)
        self._ie_task_name = tk.StringVar()
        ttk.Entry(tnf, textvariable=self._ie_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(tnf, text="+ 添加", command=self._add_ie_task).pack(side=tk.RIGHT)
        gexp = ttk.LabelFrame(settings, text="导出", padding=4)
        gexp.pack(fill=tk.X, padx=2, pady=2)
        exb = ttk.Frame(gexp); exb.pack(fill=tk.X)
        ttk.Button(exb, text="图片", command=self._export_ie_img).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(exb, text="数据", command=self._export_ie_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # Right: table
        right_ie = ttk.Frame(outer); right_ie.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._ie_result_label = ttk.Label(right_ie)
        self._ie_result_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_shf_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="频谱热流")
        settings_outer, settings = self._make_scrollable(outer, width=280)
        settings_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # Sampling guide
        gi = ttk.LabelFrame(settings, text="采样要求", padding=4)
        gi.pack(fill=tk.X, padx=2, pady=2)
        guide = ("建议总帧数 >= 5000\n"
                 "频率分辨率 df = 1/(N*dt) THz\n"
                 "Nyquist 频率 = 1/(2*dt) THz\n"
                 "收敛判据: |mean|/RMS < 0.3")
        ttk.Label(gi, text=guide, font=("Times New Roman", 9)).pack(anchor="w")

        # Files
        gf = ttk.LabelFrame(settings, text="力轨迹文件", padding=4)
        gf.pack(fill=tk.X, padx=2, pady=2)
        self._shf_files_text = tk.Text(gf, height=4, width=30)
        self._shf_files_text.pack(fill=tk.X)
        ttk.Button(gf, text="浏览...", command=self._browse_shf_files).pack(anchor="e", pady=1)

        # Channels
        gc = ttk.LabelFrame(settings, text="通道定义", padding=4)
        gc.pack(fill=tk.X, padx=2, pady=2)
        r1 = ttk.Frame(gc); r1.pack(fill=tk.X)
        ttk.Label(r1, text="名称:").pack(side=tk.LEFT)
        self._shf_chname = tk.StringVar()
        ttk.Entry(r1, textvariable=self._shf_chname, width=16).pack(side=tk.LEFT, padx=2)
        r2 = ttk.Frame(gc); r2.pack(fill=tk.X, pady=1)
        ttk.Label(r2, text="L types:").pack(side=tk.LEFT)
        self._shf_L = tk.StringVar(value="1,2")
        ttk.Entry(r2, textvariable=self._shf_L, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Label(r2, text="R types:").pack(side=tk.LEFT)
        self._shf_R = tk.StringVar(value="3,4,5,6,7")
        ttk.Entry(r2, textvariable=self._shf_R, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(gc, text="+ 添加通道", command=self._add_shf_channel).pack(fill=tk.X)
        self._shf_ch_list = tk.Listbox(gc, height=3)
        self._shf_ch_list.pack(fill=tk.X, pady=1)
        ttk.Button(gc, text="✕ 删除", command=self._remove_shf_channel).pack(anchor="e")

        # Params
        gp = ttk.LabelFrame(settings, text="参数", padding=4)
        gp.pack(fill=tk.X, padx=2, pady=2)
        self._shf_ts = tk.DoubleVar(value=0.001); self._shf_df = tk.IntVar(value=20)
        self._shf_iw = tk.DoubleVar(value=10.0); self._shf_ns = tk.IntVar(value=256)
        self._shf_ov = tk.DoubleVar(value=0.5); self._shf_mf = tk.DoubleVar(value=0.3)
        self._shf_xf = tk.DoubleVar(value=25.0)
        for lbl, var, lo, hi, inc in [
            ("Timestep (ps)", self._shf_ts, 0.0001, 10.0, 0.0001),
            ("Dump freq", self._shf_df, 1, 100000, 1),
            ("Interface width (A)", self._shf_iw, 0.0, 50.0, 0.5),
            ("FFT N segments", self._shf_ns, 64, 2048, 64),
            ("Overlap", self._shf_ov, 0.0, 0.9, 0.05),
            ("Min freq (THz)", self._shf_mf, 0.0, 100.0, 0.1),
            ("Max freq (THz)", self._shf_xf, 0.0, 200.0, 0.5),
        ]:
            row = ttk.Frame(gp); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Spinbox(row, from_=lo, to=hi, increment=inc, textvariable=var, width=8).pack(side=tk.RIGHT)
        self._shf_sm = tk.StringVar(value="savgol")
        ttk.Label(gp, text="Smoothing:").pack(anchor="w")
        ttk.Combobox(gp, textvariable=self._shf_sm, state="readonly", width=10,
                     values=["savgol", "none"]).pack(anchor="w")

        # Task + Export
        gt = ttk.LabelFrame(settings, text="新建任务", padding=4)
        gt.pack(fill=tk.X, padx=2, pady=(6, 2))
        tn = ttk.Frame(gt); tn.pack(fill=tk.X)
        ttk.Label(tn, text="任务名:").pack(side=tk.LEFT)
        self._shf_task_name = tk.StringVar()
        ttk.Entry(tn, textvariable=self._shf_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(tn, text="+ 添加", command=self._add_shf_task).pack(side=tk.RIGHT)
        ge = ttk.LabelFrame(settings, text="导出", padding=4)
        ge.pack(fill=tk.X, padx=2, pady=2)
        exb = ttk.Frame(ge); exb.pack(fill=tk.X)
        ttk.Button(exb, text="图片", command=self._export_shf_img).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(exb, text="数据", command=self._export_shf_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # Right: plot
        right = ttk.Frame(outer); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._shf_plot = ttk.Label(right)
        self._shf_plot.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_vdos_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="VDOS")
        s_outer, s = self._make_scrollable(outer, width=280)
        s_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # ── VDOS 计算 ──
        gv = ttk.LabelFrame(s, text="VDOS 计算", padding=4)
        gv.pack(fill=tk.X, padx=2, pady=2)
        # Add VACF file
        self._vd_vacf_label = tk.StringVar()
        r1 = ttk.Frame(gv); r1.pack(fill=tk.X, pady=1)
        ttk.Label(r1, text="标签(选填):").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self._vd_vacf_label, width=14).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        self._vd_vacf_path = tk.StringVar()
        r2 = ttk.Frame(gv); r2.pack(fill=tk.X, pady=1)
        ttk.Label(r2, text="VACF 文件:").pack(side=tk.LEFT)
        ttk.Entry(r2, textvariable=self._vd_vacf_path).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        ttk.Button(r2, text="...", width=3, command=self._browse_vd_vacf).pack(side=tk.RIGHT)
        ttk.Button(gv, text="+ 添加", command=self._add_vd_vacf).pack(fill=tk.X, pady=1)
        self._vd_vacf_list = tk.Listbox(gv, height=3)
        self._vd_vacf_list.pack(fill=tk.X, pady=1)
        ttk.Button(gv, text="✕ 删除", command=self._remove_vd_vacf).pack(anchor="e")
        # Timestep
        tr = ttk.Frame(gv); tr.pack(fill=tk.X, pady=2)
        ttk.Label(tr, text="Timestep (ps):").pack(side=tk.LEFT)
        self._vd_timestep = tk.DoubleVar(value=0.001)
        ttk.Spinbox(tr, from_=0.0001, to=10.0, increment=0.0001, textvariable=self._vd_timestep, width=8).pack(side=tk.RIGHT)
        # Params
        self._vd_win = tk.StringVar(value="hamming")
        self._vd_mf = tk.DoubleVar(value=50.0)
        self._vd_sm = tk.StringVar(value="savgol")
        self._vd_sw = tk.DoubleVar(value=1.0)
        for lbl, var, vals in [("Window", self._vd_win, ["hamming","hanning","blackman","none"]),
                                ("Smoothing", self._vd_sm, ["savgol","gaussian","none"])]:
            row = ttk.Frame(gv); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Combobox(row, textvariable=var, state="readonly", width=10, values=vals).pack(side=tk.RIGHT)
        for lbl, var, lo, hi, inc in [("Max freq (THz)", self._vd_mf, 1.0, 200.0, 1.0),
                                       ("Smooth window (THz)", self._vd_sw, 0.1, 10.0, 0.1)]:
            row = ttk.Frame(gv); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Spinbox(row, from_=lo, to=hi, increment=inc, textvariable=var, width=8).pack(side=tk.RIGHT)
        # Task + Export
        tn = ttk.Frame(gv); tn.pack(fill=tk.X, pady=(4,0))
        ttk.Label(tn, text="任务名:").pack(side=tk.LEFT)
        self._vd_task_name = tk.StringVar()
        ttk.Entry(tn, textvariable=self._vd_task_name, width=10).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        ttk.Button(tn, text="+ 添加", command=self._add_vd_task).pack(side=tk.RIGHT)
        ex = ttk.Frame(gv); ex.pack(fill=tk.X, pady=2)
        ttk.Button(ex, text="图片", command=lambda: self._export_plot("vdos")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(ex, text="数据", command=self._export_vd_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # ── K-L 散度 ──
        gkl = ttk.LabelFrame(s, text="K-L 散度计算", padding=4)
        gkl.pack(fill=tk.X, padx=2, pady=(4,2))
        gn = tk.StringVar()
        gn.set("") # placeholder
        self._vd_kl_cb1 = ttk.Combobox(gkl, state="readonly", width=12)
        self._vd_kl_cb1.pack(fill=tk.X, pady=1)
        self._vd_kl_cb2 = ttk.Combobox(gkl, state="readonly", width=12)
        self._vd_kl_cb2.pack(fill=tk.X, pady=1)
        klb = ttk.Frame(gkl); klb.pack(fill=tk.X, pady=1)
        ttk.Button(klb, text="+ 添加", command=self._add_kl_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(klb, text="✕ 删除", command=self._remove_kl_pair).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._vd_kl_list = tk.Listbox(gkl, height=3)
        self._vd_kl_list.pack(fill=tk.X, pady=1)
        r1 = ttk.Frame(gkl); r1.pack(fill=tk.X, pady=1)
        ttk.Label(r1, text="Min freq:").pack(side=tk.LEFT)
        self._vd_kl_mi = tk.DoubleVar(value=0.1)
        ttk.Spinbox(r1, from_=0, to=100, increment=0.1, textvariable=self._vd_kl_mi, width=6).pack(side=tk.RIGHT)
        r2 = ttk.Frame(gkl); r2.pack(fill=tk.X, pady=1)
        ttk.Label(r2, text="Max freq:").pack(side=tk.LEFT)
        self._vd_kl_ma = tk.DoubleVar(value=30.0)
        ttk.Spinbox(r2, from_=0, to=100, increment=1, textvariable=self._vd_kl_ma, width=6).pack(side=tk.RIGHT)
        kl_btn_frame = ttk.Frame(gkl); kl_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(kl_btn_frame, text="计算 K-L", command=self._run_kl).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(kl_btn_frame, text="+ 任务", command=self._add_kl_task).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._vd_kl_status = ttk.Label(gkl, text="需先计算 VDOS", foreground="gray")
        self._vd_kl_status.pack(anchor="w")

        # IAR
        giar = ttk.LabelFrame(s, text="IAR 计算", padding=4)
        giar.pack(fill=tk.X, padx=2, pady=2)
        self._vd_iar_status = ttk.Label(giar, text="需先计算 K-L 散度", foreground="gray")
        self._vd_iar_status.pack(anchor="w")
        ttk.Label(giar, text="低温力轨迹:").pack(anchor="w")
        self._vd_iar_traj = tk.StringVar()
        tf = ttk.Frame(giar); tf.pack(fill=tk.X)
        ttk.Entry(tf, textvariable=self._vd_iar_traj).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(tf, text="...", width=3, command=self._browse_iar_traj).pack(side=tk.RIGHT)
        r3 = ttk.Frame(giar); r3.pack(fill=tk.X, pady=1)
        ttk.Label(r3, text="Window (A):").pack(side=tk.LEFT)
        self._vd_iar_w = tk.DoubleVar(value=5.0)
        ttk.Spinbox(r3, from_=0.5, to=50, increment=0.5, textvariable=self._vd_iar_w, width=6).pack(side=tk.RIGHT)
        ttk.Button(giar, text="+ 任务", command=self._add_iar_task).pack(fill=tk.X, pady=2)

        right = ttk.Frame(outer); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Chart mode toolbar
        vd_toolbar = ttk.Frame(right); vd_toolbar.pack(fill=tk.X, padx=4, pady=(2,0))
        ttk.Label(vd_toolbar, text="显示:").pack(side=tk.LEFT)
        self._vd_chart_mode = tk.StringVar(value="叠加")
        ttk.Combobox(vd_toolbar, textvariable=self._vd_chart_mode, state="readonly",
                     values=["叠加", "独立"], width=6).pack(side=tk.LEFT, padx=4)
        self._vd_chart_mode.trace_add("write", lambda *a: self._render_vd())
        nb_vd = ttk.Notebook(right); nb_vd.pack(fill=tk.BOTH, expand=True)
        vd_tab1 = ttk.Frame(nb_vd); nb_vd.add(vd_tab1, text="VDOS")
        self._vd_plot = ttk.Label(vd_tab1)
        self._vd_plot.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        vd_tab2 = ttk.Frame(nb_vd); nb_vd.add(vd_tab2, text="K-L Table")
        self._vd_kl_label = ttk.Label(vd_tab2)
        self._vd_kl_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        vd_tab3 = ttk.Frame(nb_vd); nb_vd.add(vd_tab3, text="IAR")
        self._vd_iar_label = ttk.Label(vd_tab3)
        self._vd_iar_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_ppr_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="PPR")
        s_outer, s = self._make_scrollable(outer, width=280)
        s_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(2, 0), pady=2)

        # ── 轨迹文件 ──
        pt = ttk.LabelFrame(s, text="轨迹文件", padding=4)
        pt.pack(fill=tk.X, padx=2, pady=2)
        ttk.Label(pt, text="含速度的轨迹:").pack(anchor="w")
        tf2 = ttk.Frame(pt); tf2.pack(fill=tk.X)
        self._pr_traj_path = tk.StringVar()
        ttk.Entry(tf2, textvariable=self._pr_traj_path).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(tf2, text="...", width=3, command=self._browse_pr_traj).pack(side=tk.RIGHT)
        tr = ttk.Frame(pt); tr.pack(fill=tk.X, pady=2)
        ttk.Label(tr, text="Timestep (ps):").pack(side=tk.LEFT)
        self._pr_timestep = tk.DoubleVar(value=0.001)
        ttk.Spinbox(tr, from_=0.0001, to=10.0, increment=0.0001, textvariable=self._pr_timestep, width=8).pack(side=tk.RIGHT)
        ttk.Button(pt, text="加载", command=self._load_pr_traj).pack(fill=tk.X, pady=2)
        self._pr_load_status = ttk.Label(pt, text="", foreground="gray")
        self._pr_load_status.pack(anchor="w")

        gg = ttk.LabelFrame(s, text="原子分组", padding=4)
        gg.pack(fill=tk.X, padx=2, pady=2)
        self._pr_gname = tk.StringVar()
        r1 = ttk.Frame(gg); r1.pack(fill=tk.X)
        ttk.Label(r1, text="名称:").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self._pr_gname, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(r1, text="+", width=3, command=self._add_pr_group).pack(side=tk.RIGHT)
        self._pr_type_vars = {}
        self._pr_type_frame = ttk.Frame(gg)
        self._pr_type_frame.pack(fill=tk.X, pady=1)
        ttk.Label(self._pr_type_frame, text="加载后可选", foreground="gray").pack(pady=2)
        self._pr_glist = tk.Listbox(gg, height=3)
        self._pr_glist.pack(fill=tk.X, pady=1)
        ttk.Button(gg, text="✕ 删除", command=self._remove_pr_group).pack(anchor="e")

        gp = ttk.LabelFrame(s, text="参数", padding=4)
        gp.pack(fill=tk.X, padx=2, pady=2)
        self._pr_win = tk.StringVar(value="hamming")
        self._pr_mf = tk.DoubleVar(value=50.0)
        self._pr_sm = tk.StringVar(value="savgol")
        self._pr_sw = tk.DoubleVar(value=1.0)
        self._pr_ef = tk.BooleanVar(value=True)
        for lbl, var, vals in [("Window", self._pr_win, ["hamming","hanning","blackman","none"]),
                                ("Smoothing", self._pr_sm, ["savgol","gaussian","none"])]:
            row = ttk.Frame(gp); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Combobox(row, textvariable=var, state="readonly", width=10, values=vals).pack(side=tk.RIGHT)
        for lbl, var, lo, hi, inc in [("Max freq (THz)", self._pr_mf, 1.0, 200.0, 1.0),
                                       ("Smooth window (THz)", self._pr_sw, 0.1, 10.0, 0.1)]:
            row = ttk.Frame(gp); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{lbl}:").pack(side=tk.LEFT)
            ttk.Spinbox(row, from_=lo, to=hi, increment=inc, textvariable=var, width=8).pack(side=tk.RIGHT)
        ttk.Checkbutton(gp, text="排除零速度原子", variable=self._pr_ef).pack(anchor="w")

        self._pr_region_vars = {}
        self._build_region_ui(s, self._pr_region_vars, "pr")

        gt = ttk.LabelFrame(s, text="新建任务", padding=4)
        gt.pack(fill=tk.X, padx=2, pady=(6,2))
        tn = ttk.Frame(gt); tn.pack(fill=tk.X)
        ttk.Label(tn, text="任务名:").pack(side=tk.LEFT)
        self._pr_task_name = tk.StringVar()
        ttk.Entry(tn, textvariable=self._pr_task_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(tn, text="+ 添加", command=self._add_pr_task).pack(side=tk.RIGHT)
        ge = ttk.LabelFrame(s, text="导出", padding=4)
        ge.pack(fill=tk.X, padx=2, pady=2)
        ex = ttk.Frame(ge); ex.pack(fill=tk.X)
        ttk.Button(ex, text="图片", command=lambda: self._export_plot("ppr")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        ttk.Button(ex, text="数据", command=self._export_pr_data).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        right = ttk.Frame(outer); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._pr_plot = ttk.Label(right)
        self._pr_plot.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_summary_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="汇总")
        self._summary_text = tk.Text(outer, wrap=tk.WORD, font=("Consolas", 10),
                                     state=tk.DISABLED)
        self._summary_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_log_tab(self):
        outer = ttk.Frame(self._notebook)
        self._notebook.add(outer, text="日志")
        self._log_text = tk.Text(outer, wrap=tk.WORD, font=("Consolas", 9),
                                 state=tk.DISABLED, bg="#1e1e1e", fg="#d4d4d4",
                                 insertbackground="white")
        sb = ttk.Scrollbar(outer, command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._log_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self._log_entries = []

    # ═══════════════════════════════════════
    # Image rendering
    # ═══════════════════════════════════════
    def _figure_to_png(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        return buf.read()

    def _show_in_label(self, label, png_data):
        img = tk.PhotoImage(data=png_data)
        label.configure(image=img)
        label._photo = img

    # ═══════════════════════════════════════
    # Actions
    # ═══════════════════════════════════════
    def _browse(self, which):
        path = filedialog.askopenfilename(
            parent=self.root, title="选择文件",
            filetypes=[("LAMMPS 文件", "*.data *.lammpstrj *.xyz"), ("所有文件", "*.*")],
        )
        if path:
            (self._data_var if which == "data" else self._traj_var).set(path)

    def _load_files(self):
        dp = self._data_var.get().strip(); tp = self._traj_var.get().strip()
        if not dp or not tp:
            messagebox.showwarning("错误", "请输入两个文件路径。", parent=self.root); return
        self._status("正在加载..."); self.root.update_idletasks()

        u, types, n_frames, err = load_universe(dp, tp)
        if err:
            messagebox.showerror("加载错误", err, parent=self.root)
            self._status("加载失败。"); return

        self.state.universe = u
        self.state.data_path = dp; self.state.traj_path = tp
        self.state.atom_types = types; self.state.n_frames = n_frames
        self.state.reset_core()

        lo, hi = get_axis_limits(u, "z")
        self.state.axis = "z"; self.state.axis_range = (lo, hi)
        self.state.ref_region = (lo, hi); self.state.tgt_region = (lo, hi)
        self.state.rdf["pairs"] = []
        self.state.msd["selections"] = []
        self._axis_var.set("z"); self._mode_var.set("独立模式")
        self._slider_lo = lo; self._slider_hi = hi
        self._setup_sliders()

        nf = n_frames; mf = nf - 1 if nf > 0 else 0
        self._frame_from_spin["to"] = mf; self._frame_to_spin["to"] = mf
        self._frame_from_var.set(0); self._frame_to_var.set(0)
        self._density_frame_start = 0; self._density_frame_end = 0
        self._frame_info_label["text"] = f"共 {nf} 帧"

        type_labels = [f"类型 {t} ({c} 个)" for t, c in types]
        self._type_map = {label: tid for label, (tid, _) in zip(type_labels, types)}

        # Populate density type checkboxes
        self._build_density_type_checkboxes(types)
        # Populate RDF pair combos
        self._rdf_ref_combo["values"] = type_labels
        self._rdf_tgt_combo["values"] = type_labels
        if type_labels:
            self._rdf_ref_combo.current(0); self._rdf_tgt_combo.current(0)
        # MSD checkboxes + HB combos
        self._build_msd_type_checkboxes(types)
        # HB combos
        if hasattr(self, "_hb_combos"):
            for cb in self._hb_combos:
                cb["values"] = type_labels
                if type_labels: cb.current(0)
        self._hb_pair_list.delete(0, tk.END)
        self.state.hbond["pairs"] = []
        # IE type checkboxes
        self._build_ie_type_checkboxes(types)
        self._ie_group_list.delete(0, tk.END)
        self._ie_pair_list.delete(0, tk.END)
        # VDOS/PPR checkboxes
        self._build_vd_type_checkboxes(types)
        self._build_pr_type_checkboxes(types)

        if hasattr(self, "_iface_params_frame"):
            for child in self._iface_params_frame.winfo_children():
                if isinstance(child, ttk.Combobox):
                    child["values"] = type_labels
                    if type_labels:
                        child.current(0)
                    break
        self._rdf_pair_list.delete(0, tk.END)
        self._rdf_pair_filter["values"] = ["全部叠加"]
        self._rdf_pair_filter_var.set("全部叠加")

        # Reset tasks
        self._tasks.clear()
        self._task_counter = 0
        self._active_task_id = None
        self._refresh_task_list()

        self._render_density()
        self._draw_type_summary()
        self._status(f"加载完成 — {n_frames} 帧, {len(types)} 种原子类型")

    def _setup_sliders(self):
        self._slider_lock = True
        for v in (self._ref_min_var, self._ref_max_var, self._tgt_min_var, self._tgt_max_var):
            v.set(0)
        self._ref_max_var.set(1000); self._tgt_max_var.set(1000)
        self._slider_lock = False
        self._update_region_labels()

    def _slider_to_float(self, v):
        return round(self._slider_lo + (v / 1000.0) * (self._slider_hi - self._slider_lo), 2)

    def _on_slider(self, tag, val):
        if self._slider_lock: return
        ref_min = self._slider_to_float(self._ref_min_var.get())
        ref_max = self._slider_to_float(self._ref_max_var.get())
        tgt_min = self._slider_to_float(self._tgt_min_var.get())
        tgt_max = self._slider_to_float(self._tgt_max_var.get())
        self.state.ref_region = (min(ref_min, ref_max), max(ref_min, ref_max))
        self.state.tgt_region = (min(tgt_min, tgt_max), max(tgt_min, tgt_max))
        self._update_region_labels()
        self._render_density()

    def _update_region_labels(self):
        self._lbl_ref_min["text"] = f"{self.state.ref_region[0]:.1f}"
        self._lbl_ref_max["text"] = f"{self.state.ref_region[1]:.1f}"
        self._lbl_tgt_min["text"] = f"{self.state.tgt_region[0]:.1f}"
        self._lbl_tgt_max["text"] = f"{self.state.tgt_region[1]:.1f}"

    def _on_density_frame_changed(self):
        self._density_frame_start = self._frame_from_var.get()
        self._density_frame_end = self._frame_to_var.get()
        if self._density_frame_mode.get() == "single":
            self._density_frame_end = self._density_frame_start
            self._frame_to_var.set(self._density_frame_start)
        self._render_density()

    def _on_style_changed(self):
        if self.state.universe: self._render_density()
        if self.results: self._render_gr(); self._render_cn()

    # ═══════════════════════════════════════
    # RDF canvas scroll helpers
    # ═══════════════════════════════════════
    def _bind_scroll_recursive(self, widget):
        """Bind mousewheel events to widget and all its descendants."""
        widget.bind("<MouseWheel>", self._on_rdf_mousewheel)
        widget.bind("<Shift-MouseWheel>", self._on_rdf_shift_mousewheel)
        for child in widget.winfo_children():
            self._bind_scroll_recursive(child)

    def _on_rdf_canvas_configure(self, event):
        """Update scrollregion — do NOT force inner frame width so horizontal scroll works."""
        self._rdf_canvas.configure(scrollregion=self._rdf_canvas.bbox("all"))

    def _on_rdf_mousewheel(self, event):
        """Vertical scroll with mouse wheel (Windows: event.delta is multiples of 120)."""
        self._rdf_canvas.yview_scroll(-1 * (event.delta // 120), "units")

    def _on_rdf_shift_mousewheel(self, event):
        """Horizontal scroll with Shift + mouse wheel."""
        self._rdf_canvas.xview_scroll(-1 * (event.delta // 120), "units")

    def _on_region_mode(self, event=None):
        m = {"独立模式": "independent", "统一模式": "unified", "全区域": "full"}
        self.state.region_mode = m.get(self._mode_var.get(), "independent")
        self._render_density()

    def _on_axis(self):
        if self.state.universe is None: return
        ax = self._axis_var.get(); self.state.axis = ax
        lo, hi = get_axis_limits(self.state.universe, ax)
        self.state.axis_range = (lo, hi)
        self.state.ref_region = (lo, hi); self.state.tgt_region = (lo, hi)
        self._slider_lo = lo; self._slider_hi = hi
        self._setup_sliders()
        self._render_density()

    # ═══════════════════════════════════════
    # Multi-Task Engine
    # ═══════════════════════════════════════

    def _find_task(self, task_id):
        """Return task dict by ID, or None."""
        for t in self._tasks:
            if t["id"] == task_id:
                return t
        return None

    def _refresh_task_list(self):
        """Rebuild the task card UI from self._tasks."""
        for w in self._task_inner.winfo_children():
            w.destroy()
        if not self._tasks:
            self._task_empty_label = ttk.Label(self._task_inner, text="暂无任务，请在密度或RDF标签页中添加", foreground="gray")
            self._task_empty_label.pack(pady=6)
            return
        for task in self._tasks:
            self._add_task_card(task)

    def _add_task_card(self, task):
        """Create a UI card for one task in the sidebar."""
        tid = task["id"]
        card = ttk.LabelFrame(self._task_inner, text=f"#{tid} {task['name']}", padding=2)
        card.pack(fill=tk.X, padx=2, pady=1)

        # Info row
        info = ttk.Frame(card); info.pack(fill=tk.X, padx=2)
        st_text = {"queued": "排队中", "running": "计算中", "paused": "已暂停",
                   "done": "已完成", "killed": "已终止", "failed": "失败"}
        st_color = {"queued": "gray", "running": "green", "paused": "#c90",
                    "done": "gray", "killed": "red", "failed": "red"}
        status_str = st_text.get(task["status"], task["status"])
        st_lbl = ttk.Label(info, text=status_str, foreground=st_color.get(task["status"], "black"), font=("", 8, "bold"))
        st_lbl.pack(side=tk.LEFT)
        task["_status_lbl"] = st_lbl

        prog_text = ""
        if task["status"] == "running":
            prog = self.state.rdf.get("progress", {})
            if prog:
                frm, tot = prog.get("frame", 0), prog.get("n_frames", 1)
                pct = int(frm / tot * 100) if tot else 0
                prog_text = f"{frm}/{tot} ({pct}%)"
        elif task["status"] == "done":
            prog_text = "100%"
        prog_lbl = ttk.Label(info, text=prog_text, font=("", 8))
        prog_lbl.pack(side=tk.RIGHT)
        task["_prog_lbl"] = prog_lbl

        # Buttons row
        btnf = ttk.Frame(card); btnf.pack(fill=tk.X, padx=2, pady=1)
        run_btn = ttk.Button(btnf, text="▶", width=3,
                             command=lambda tid=tid: self._run_task(tid))
        pause_btn = ttk.Button(btnf, text="⏸", width=3,
                               command=lambda tid=tid: self._pause_task(tid))
        stop_btn = ttk.Button(btnf, text="⏹", width=3,
                              command=lambda tid=tid: self._kill_task(tid))

        # Enable/disable based on status
        if task["status"] == "running":
            run_btn["state"] = "disabled"
            pause_btn["state"] = "normal"
            stop_btn["state"] = "normal"
        elif task["status"] == "paused":
            run_btn["state"] = "normal"  # resume via run
            pause_btn["state"] = "disabled"
            stop_btn["state"] = "normal"
        elif task["status"] == "queued":
            run_btn["state"] = "normal"
            pause_btn["state"] = "disabled"
            stop_btn["state"] = "disabled"
        else:  # done, killed, failed
            run_btn["state"] = "disabled"
            pause_btn["state"] = "disabled"
            stop_btn["state"] = "disabled"

        run_btn.pack(side=tk.LEFT, padx=1)
        pause_btn.pack(side=tk.LEFT, padx=1)
        stop_btn.pack(side=tk.LEFT, padx=1)
        task["_btn_run"] = run_btn
        task["_btn_pause"] = pause_btn
        task["_btn_stop"] = stop_btn

    # ── Density type checkboxes ──
    def _build_density_type_checkboxes(self, types):
        """Rebuild density type checkboxes after file load."""
        for w in self._density_type_frame.winfo_children():
            w.destroy()
        self._density_type_vars.clear()
        filter_opts = ["全部显示"]
        for tid, cnt in types:
            var = tk.BooleanVar(value=True)
            self._density_type_vars[tid] = var
            cb = ttk.Checkbutton(self._density_type_frame, text=f"类型 {tid} ({cnt} 个)", variable=var,
                                  command=self._render_density)
            cb.pack(anchor="w", padx=4, pady=1)
            filter_opts.append(f"类型 {tid}")
        self._density_type_filter["values"] = filter_opts

    def _build_msd_type_checkboxes(self, types):
        """Rebuild MSD type checkboxes after file load."""
        for w in self._msd_type_frame.winfo_children():
            w.destroy()
        self._msd_type_vars.clear()
        for tid, cnt in types:
            var = tk.BooleanVar(value=True)
            self._msd_type_vars[tid] = var
            cb = ttk.Checkbutton(self._msd_type_frame, text=f"类型 {tid} ({cnt})",
                                 variable=var)
            cb.pack(anchor="w", padx=4, pady=1)

    def _build_ie_type_checkboxes(self, types):
        """Rebuild IE type checkboxes after file load."""
        for w in self._ie_type_frame.winfo_children():
            w.destroy()
        self._ie_type_vars.clear()
        for tid, cnt in types:
            var = tk.BooleanVar(value=False)
            self._ie_type_vars[tid] = var
            cb = ttk.Checkbutton(self._ie_type_frame, text=f"类型 {tid} ({cnt})", variable=var)
            cb.pack(anchor="w", padx=4, pady=1)

    def _build_vd_type_checkboxes(self, types):
        if not hasattr(self, "_vd_type_frame"):
            return
        for w in self._vd_type_frame.winfo_children():
            w.destroy()
        self._vd_type_vars.clear()
        for tid, cnt in types:
            var = tk.BooleanVar(value=True)
            self._vd_type_vars[tid] = var
            ttk.Checkbutton(self._vd_type_frame, text=f"类型 {tid} ({cnt})", variable=var).pack(anchor="w", padx=4, pady=1)

    def _build_pr_type_checkboxes(self, types):
        for w in self._pr_type_frame.winfo_children():
            w.destroy()
        self._pr_type_vars.clear()
        for tid, cnt in types:
            var = tk.BooleanVar(value=True)
            self._pr_type_vars[tid] = var
            ttk.Checkbutton(self._pr_type_frame, text=f"类型 {tid} ({cnt})", variable=var).pack(anchor="w", padx=4, pady=1)

    # ── Task type handlers ──

    def _add_density_task(self):
        """Create a density task from current density tab settings."""
        selected = [tid for tid, var in self._density_type_vars.items() if var.get()]
        if not selected:
            messagebox.showinfo("提示", "请至少选择一种原子类型。", parent=self.root)
            return
        self._task_counter += 1
        custom = self._density_task_name.get().strip()
        task_name = custom if custom else f"密度任务 #{self._task_counter}"
        self._density_task_name.set("")  # clear for next
        task = {
            "id": self._task_counter, "type": "density",
            "name": task_name,
            "params": {
                "atom_types": selected,
                "frame_start": self._density_frame_start,
                "frame_end": self._density_frame_end,
                "frame_mode": self._density_frame_mode.get(),
            },
            "status": "queued", "thread": None, "results": None, "error": None,
        }
        self._tasks.append(task)
        self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _add_rdf_task(self):
        """Create an RDF task from current RDF tab settings."""
        pairs = list(self.state.rdf["pairs"])
        if not pairs:
            messagebox.showinfo("提示", "请至少添加一个原子对。", parent=self.root)
            return
        self._task_counter += 1
        custom = self._rdf_task_name.get().strip()
        task_name = custom if custom else f"RDF 任务 #{self._task_counter}"
        self._rdf_task_name.set("")
        task = {
            "id": self._task_counter, "type": "rdf",
            "name": task_name,
            "params": {
                "pairs": pairs,
                "r_max": self._rmax_var.get(),
                "dr": self._dr_var.get(),
                "n_sample_frames": self._frames_var.get(),
            },
            "status": "queued", "thread": None, "results": None, "error": None,
        }
        self._tasks.append(task)
        self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    # ── Task lifecycle ──

    def _run_task(self, task_id):
        """Start a task."""
        task = self._find_task(task_id)
        if task is None: return
        # Prevent multiple running tasks
        for t in self._tasks:
            if t["status"] == "running":
                messagebox.showinfo("提示", "已有任务在运行中，请等待完成。", parent=self.root)
                return

        if task["type"] == "density":
            self._run_density_task(task)
        elif task["type"] == "msd":
            self._run_msd_task(task)
        elif task["type"] == "hbond":
            self._run_hb_task(task)
        elif task["type"] == "ifenergy":
            self._run_ie_task(task)
        elif task["type"] == "shf":
            self._run_shf_task(task)
        elif task["type"] == "vdos":
            self._run_vd_task(task)
        elif task["type"] == "vdos_kl":
            self._run_kl_task(task)
        elif task["type"] == "vdos_iar":
            self._run_iar_task(task)
        elif task["type"] == "ppr":
            self._run_pr_task(task)
        else:
            self._run_rdf_task(task)

    def _run_density_task(self, task):
        """Execute density task synchronously (fast)."""
        if self.state.universe is None: return
        task["status"] = "running"; self._refresh_task_list()
        try:
            fs = task["params"]["frame_start"]
            fe = task["params"]["frame_end"] if task["params"]["frame_mode"] == "range" else fs
            results = compute_density(self.state.universe, self.state.axis,
                                       frame_start=fs, frame_end=fe)
            task["results"] = results
            task["status"] = "done"
        except Exception as e:
            task["status"] = "failed"
            task["error"] = str(e)
        self._refresh_task_list()
        self._render_density()
        self._status(f"{task['name']} 完成")

    def _run_rdf_task(self, task):
        """Start RDF task in background thread."""
        # Write task params to state
        self.state.rdf["pairs"] = list(task["params"]["pairs"])
        self.state.rdf["r_max"] = task["params"]["r_max"]
        self.state.rdf["dr"] = task["params"]["dr"]
        self.state.rdf["n_sample_frames"] = task["params"]["n_sample_frames"]
        # Copy region params from UI
        rp = self._read_region_params(self._rdf_region_vars)
        for k, v in rp.items():
            self.state.rdf[k] = v

        task["status"] = "running"
        self._active_task_id = task["id"]
        self._refresh_task_list()
        self._status(f"开始计算 {task['name']}...")

        def on_done(results):
            self.root.after(0, lambda: self._on_task_done(task, results))
        def on_error(msg):
            self.root.after(0, lambda: self._on_task_error(task, msg))

        task["thread"] = ComputeThread(self.state, rdf_compute, "rdf", None, on_done, on_error)
        task["thread"].start()
        self._compute_thread = task["thread"]
        self._poll_compute()

    def _pause_task(self, task_id):
        """Pause or resume a running RDF task."""
        task = self._find_task(task_id)
        if task is None or task["thread"] is None: return
        if task["status"] == "running":
            task["thread"].pause()
            task["status"] = "paused"
            self._status(f"{task['name']} 已暂停")
        elif task["status"] == "paused":
            task["thread"].resume()
            task["status"] = "running"
            self._status(f"{task['name']} 继续中...")
        self._refresh_task_list()

    def _kill_task(self, task_id):
        """Terminate a task."""
        task = self._find_task(task_id)
        if task is None: return
        if task["thread"]:
            task["thread"].kill()
        task["status"] = "killed"
        self._refresh_task_list()
        self._status(f"{task['name']} 已终止")

    def _poll_compute(self):
        """Poll every 200ms: read progress, update task card label directly."""
        if self._compute_thread and self._compute_thread.is_alive():
            prog = self.state.rdf.get("progress", {})
            if prog and self._active_task_id is not None:
                task = self._find_task(self._active_task_id)
                if task and task["status"] == "running":
                    frm = prog.get("frame", 0); tot = prog.get("n_frames", 1)
                    pct = int(frm / tot * 100) if tot else 0
                    lbl = task.get("_prog_lbl")
                    if lbl:
                        lbl["text"] = f"{frm}/{tot} ({pct}%)"
            self._poll_id = self.root.after(200, self._poll_compute)
        else:
            self._poll_id = None

    def _on_task_done(self, task, results):
        """Called when an RDF task completes."""
        self._poll_id = None; self._active_task_id = None
        task["results"] = results
        task["status"] = "done"
        self.results = results
        elapsed = self.state.rdf.get("elapsed", 0)
        self._status(f"{task['name']} 完成 — {elapsed:.1f}s")
        # Update pair filter
        opts = ["全部叠加"] + [f"{r} → {t}" for r, t in task["params"]["pairs"]]
        self._rdf_pair_filter["values"] = opts
        self._rdf_pair_filter_var.set("全部叠加")
        self._refresh_task_list()
        self._render_gr(); self._render_cn(); self._draw_summary()

    def _on_task_error(self, task, msg):
        """Called when an RDF task fails or is killed."""
        self._poll_id = None; self._active_task_id = None
        task["status"] = "killed" if msg == "已终止" else "failed"
        task["error"] = msg
        self._status(f"{task['name']} 失败")
        self._refresh_task_list()
        if msg != "已终止":
            messagebox.showerror("计算错误", msg, parent=self.root)

    # ═══════════════════════════════════════
    # RDF atom pair helpers (now in RDF tab)
    # ═══════════════════════════════════════
    def _add_rdf_pair(self):
        rl = self._rdf_ref_combo.get(); tl = self._rdf_tgt_combo.get()
        if not rl or not tl: return
        pair = (self._type_map[rl], self._type_map[tl])
        if pair not in self.state.rdf["pairs"]:
            self.state.rdf["pairs"].append(pair)
            self._rdf_pair_list.insert(tk.END, f"类型 {pair[0]} -> 类型 {pair[1]}")

    def _remove_rdf_pair(self):
        sel = self._rdf_pair_list.curselection()
        if sel:
            self.state.rdf["pairs"].pop(sel[0]); self._rdf_pair_list.delete(sel[0])

    # ═══════════════════════════════════════
    # Plot rendering — chart labels in English
    # ═══════════════════════════════════════

    def _legend_kwargs(self):
        """Build legend kwargs from current settings."""
        kw = {"frameon": False, "fontsize": 8}
        if self._legend_use_anchor.get():
            kw["bbox_to_anchor"] = (self._legend_x.get(), self._legend_y.get())
            kw["loc"] = self._legend_loc.get()
        else:
            kw["loc"] = self._legend_loc.get()
        return kw

    def _mk_fig(self):
        """Create a matplotlib Figure with tick-in style."""
        fig = Figure(dpi=100)
        fig.subplots_adjust(left=0.14, right=0.95, top=0.95, bottom=0.13)
        return fig

    def _render_density(self):
        if self.state.universe is None: return
        fs = self._density_frame_start
        fe = self._density_frame_end if self._density_frame_mode.get() == "range" else fs
        ax_name = self.state.axis
        region_mode = self.state.region_mode
        ref_region = self.state.ref_region
        tgt_region = self.state.tgt_region
        style = self._plot_style.get()

        def _draw():
            from matplotlib.patches import Rectangle
            fig = self._mk_fig()
            ax = fig.add_subplot(111)
            dd = compute_density(self.state.universe, ax_name, frame_start=fs, frame_end=fe)
            # Apply type filter
            filter_val = self._density_type_filter_var.get()
            for tid in sorted(dd):
                if filter_val != "全部显示":
                    if filter_val != f"类型 {tid}":
                        continue
                # Also respect checkbox state when showing all
                if filter_val == "全部显示":
                    var = self._density_type_vars.get(tid)
                    if var and not var.get():
                        continue
                centers, counts = dd[tid]
                ax.plot(centers, counts, style, markersize=4, linewidth=1.2, label=f"type {tid}")
            ymax = ax.get_ylim()[1] or 1
            if region_mode != "full":
                rf = ref_region
                ax.add_patch(Rectangle((rf[0], 0), rf[1]-rf[0], ymax,
                             facecolor="red", alpha=0.12, edgecolor="red",
                             linewidth=1.5, linestyle="--"))
                ax.text((rf[0]+rf[1])/2, ymax*0.95, "Ref", ha="center", va="top",
                        color="red", fontweight="bold")
                if region_mode == "independent":
                    tf = tgt_region
                    ax.add_patch(Rectangle((tf[0], 0), tf[1]-tf[0], ymax,
                                 facecolor="blue", alpha=0.10, edgecolor="blue",
                                 linewidth=1.5, linestyle="--"))
                    ax.text((tf[0]+tf[1])/2, ymax*0.85, "Tgt", ha="center", va="top",
                            color="blue", fontweight="bold")
            if ax_name == "radial":
                ax.set_xlabel("r (Å)"); ax.set_ylabel("Atom count")
            else:
                ax.set_xlabel(f"{ax_name} (Å)"); ax.set_ylabel("Atom count")
            ax.legend(**self._legend_kwargs())
            self._show_in_label(self._density_label, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _get_filtered_results(self):
        """Return results filtered by pair selector."""
        if not self.results:
            return {}
        sel = self._rdf_pair_filter_var.get()
        if sel == "全部叠加":
            return self.results
        for key in self.results:
            r, t = key.split("_")
            if f"{r} → {t}" == sel:
                return {key: self.results[key]}
        return self.results

    def _on_pair_filter_changed(self):
        """Re-render RDF plots when pair filter changes."""
        self._render_gr()
        self._render_cn()

    def _render_gr(self):
        if not self.results: return
        style = self._plot_style.get()
        results = self._get_filtered_results()

        def _draw():
            fig = self._mk_fig()
            ax = fig.add_subplot(111)
            for key, data in results.items():
                if data.get("error"): continue
                ax.plot(data["r"], data["g"], style, markersize=4, linewidth=1.5, label=key)
                p = data.get("peaks")
                if p:
                    ax.scatter(p["r_peak"], p["g_peak"], c="red", s=40, marker="v", zorder=5)
                    ax.annotate(f"r={p['r_peak']:.2f}\ng={p['g_peak']:.3f}",
                                (p["r_peak"], p["g_peak"]),
                                textcoords="offset points", xytext=(0, 10),
                                ha="center", fontsize=8)
            ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_xlabel("r (Å)"); ax.set_ylabel("g(r)")
            ax.legend(**self._legend_kwargs())
            self._show_in_label(self._gr_label, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _render_cn(self):
        if not self.results: return
        style = self._plot_style.get()
        results = self._get_filtered_results()

        def _draw():
            fig = self._mk_fig()
            ax = fig.add_subplot(111)
            for key, data in results.items():
                if data.get("error"): continue
                ax.plot(data["r"], data["cn"], style, markersize=4, linewidth=1.5, label=key)
                p = data.get("peaks")
                if p and not np.isnan(p["r_min"]):
                    ax.scatter(p["r_min"], p["cn_min"], c="green", s=40, marker="o", zorder=5)
                    ax.annotate(f"CN({p['r_min']:.2f})={p['cn_min']:.2f}",
                                (p["r_min"], p["cn_min"]),
                                textcoords="offset points", xytext=(0, -12),
                                ha="center", fontsize=8)
            ax.set_xlabel("r (Å)"); ax.set_ylabel("CN(r)")
            ax.legend(**self._legend_kwargs())
            self._show_in_label(self._cn_label, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _draw_summary(self):
        lines = []
        if self.results:
            s = rdf_summary(self.results, self.state)
            if s:
                lines.append("=== RDF ===")
                lines.append(s)
        msd = getattr(self, "msd_results", None)
        if msd:
            s2 = msd_summary(msd, self.state)
            if s2:
                lines.append("\n=== MSD ===")
                lines.append(s2)
        hb = getattr(self, "hb_results", None)
        if hb:
            s3 = hb_summary(hb, self.state)
            if s3:
                lines.append("\n=== H-Bond ===")
                lines.append(s3)
        ie = getattr(self, "ie_results", None)
        if ie:
            s4 = ie_summary(ie, self.state)
            if s4:
                lines.append("\n=== Interaction Energy ===")
                lines.append(s4)
        shf = getattr(self, "shf_results", None)
        if shf:
            s5 = shf_summary(shf, self.state)
            if s5:
                lines.append("\n=== Spectral Heat Flux ===")
                lines.append(s5)
        vd = getattr(self, "vd_results", None)
        if vd:
            s6 = vd_summary(vd, self.state)
            if s6:
                lines.append("\n=== VDOS ===")
                lines.append(s6)
        pr = getattr(self, "pr_results", None)
        if pr:
            s7 = pr_summary(pr, self.state)
            if s7:
                lines.append("\n=== PPR ===")
                lines.append(s7)
        text = "\n".join(lines) if lines else "暂无结果。"
        t = self._summary_text; t["state"] = tk.NORMAL
        t.delete("1.0", tk.END); t.insert("1.0", text); t["state"] = tk.DISABLED

    def _draw_type_summary(self):
        if not self.state.atom_types: return
        self._type_label["text"] = "".join(
            ["检测到的原子类型:\n"] + [f"  类型 {t}: {c} 个原子\n" for t, c in self.state.atom_types]
        )

    # ═══════════════════════════════════════
    # Shared region UI builder
    # ═══════════════════════════════════════
    def _build_region_ui(self, parent, vars_dict, prefix):
        """Single-set Box/Spherical/Interface region (no Ref/Tgt)."""
        gr = ttk.LabelFrame(parent, text="空间区域", padding=4)
        gr.pack(fill=tk.X, padx=2, pady=2)

        # Interface toggle
        iface_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(gr, text="Interface mode",
                        variable=iface_var,
                        command=lambda vd=vars_dict: self._on_region_change(vd)).pack(anchor="w")
        vars_dict["_iface"] = iface_var

        # Type + Mode row
        cm = ttk.Frame(gr); cm.pack(fill=tk.X, pady=(2,0))
        ttk.Label(cm, text="类型:").pack(side=tk.LEFT)
        rtype_var = tk.StringVar(value="box")
        rtype_cb = ttk.Combobox(cm, textvariable=rtype_var, state="readonly", width=10,
                                values=["Box", "Spherical"])
        rtype_cb.pack(side=tk.LEFT, padx=4)
        rtype_cb.bind("<<ComboboxSelected>>", lambda e, vd=vars_dict: self._on_region_change(vd))
        vars_dict["_type"] = rtype_var
        ttk.Label(cm, text="模式:").pack(side=tk.LEFT, padx=(8,0))
        mode_var = tk.StringVar(value="full")
        mode_cb = ttk.Combobox(cm, textvariable=mode_var, state="readonly", width=10,
                               values=["Full", "Custom"])
        mode_cb.pack(side=tk.LEFT, padx=4)
        mode_cb.bind("<<ComboboxSelected>>", lambda e, vd=vars_dict: self._on_region_change(vd))
        vars_dict["_mode"] = mode_var

        # Box frame
        self._box_frame = ttk.Frame(gr)
        self._build_box_inputs(self._box_frame, vars_dict)
        self._box_frame.pack(fill=tk.X, pady=2)

        # Sphere frame (hidden)
        self._sphere_frame = ttk.Frame(gr)
        self._build_sphere_inputs(self._sphere_frame, vars_dict)

        # Interface frame (hidden)
        self._iface_frame = ttk.Frame(gr)
        ttk.Label(self._iface_frame, text="表面原子:").pack(anchor="w")
        self._iface_surface_var = tk.StringVar(value="")
        iface_cb = ttk.Combobox(self._iface_frame, textvariable=self._iface_surface_var,
                                state="readonly", width=18)
        iface_cb.pack(fill=tk.X, pady=1)
        vars_dict["_iface_surface"] = self._iface_surface_var
        ir1 = ttk.Frame(self._iface_frame); ir1.pack(fill=tk.X, pady=1)
        ttk.Label(ir1, text="截断").pack(side=tk.LEFT)
        self._iface_cutoff_var = tk.DoubleVar(value=5.0)
        ttk.Spinbox(ir1, from_=0.5, to=20.0, increment=0.5, textvariable=self._iface_cutoff_var, width=6).pack(side=tk.RIGHT)
        ttk.Label(ir1, text="A").pack(side=tk.RIGHT, padx=(2, 0))
        ir2 = ttk.Frame(self._iface_frame); ir2.pack(fill=tk.X, pady=1)
        ttk.Label(ir2, text="余量").pack(side=tk.LEFT)
        self._iface_margin_var = tk.DoubleVar(value=2.0)
        ttk.Spinbox(ir2, from_=0.0, to=20.0, increment=0.5, textvariable=self._iface_margin_var, width=6).pack(side=tk.RIGHT)
        ttk.Label(ir2, text="A").pack(side=tk.RIGHT, padx=(2, 0))
        vars_dict["_iface_cutoff"] = self._iface_cutoff_var
        vars_dict["_iface_margin"] = self._iface_margin_var
        # Store frames in vars_dict so each tab's toggle works independently
        vars_dict["_box_frame"] = self._box_frame
        vars_dict["_sphere_frame"] = self._sphere_frame
        vars_dict["_iface_frame"] = self._iface_frame

    def _on_region_change(self, vars_dict):
        """Show/hide params based on interface + type + mode (per-tab frames)."""
        iface = vars_dict.get("_iface", tk.BooleanVar(value=False)).get()
        rtype = vars_dict.get("_type", tk.StringVar(value="box")).get()
        mode = vars_dict.get("_mode", tk.StringVar(value="full")).get()
        bf = vars_dict.get("_box_frame"); sf = vars_dict.get("_sphere_frame")
        inf = vars_dict.get("_iface_frame")
        if bf: bf.pack_forget()
        if sf: sf.pack_forget()
        if inf: inf.pack_forget()
        if iface:
            if inf: inf.pack(fill=tk.X, pady=2)
        elif mode == "Full":
            return
        elif rtype == "Box":
            if bf: bf.pack(fill=tk.X, pady=2)
        else:
            if sf: sf.pack(fill=tk.X, pady=2)

    def _build_box_inputs(self, parent, vars_dict):
        """Single-set X/Y/Z min/max with auto-fill."""
        for ax in ["x", "y", "z"]:
            row = ttk.Frame(parent); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=f"{ax}:").pack(side=tk.LEFT)
            vmin = tk.StringVar(value="0.0")
            ttk.Entry(row, textvariable=vmin, width=7).pack(side=tk.LEFT, padx=1)
            ttk.Label(row, text="~").pack(side=tk.LEFT)
            vmax = tk.StringVar(value="20.0")
            ttk.Entry(row, textvariable=vmax, width=7).pack(side=tk.LEFT, padx=1)
            ttk.Label(row, text="A").pack(side=tk.LEFT)
            vars_dict[f"{ax}_min"] = vmin
            vars_dict[f"{ax}_max"] = vmax
        ttk.Button(parent, text="Auto",
                   command=lambda: self._auto_fill_box_simple(vars_dict)).pack(anchor="e", pady=2)

    def _build_sphere_inputs(self, parent, vars_dict):
        """Single-set sphere center + radius range with auto-fill."""
        crow = ttk.Frame(parent); crow.pack(fill=tk.X, pady=1)
        for ax in ["x", "y", "z"]:
            ttk.Label(crow, text=f"c{ax}:").pack(side=tk.LEFT)
            v = tk.StringVar(value="10.0")
            ttk.Entry(crow, textvariable=v, width=6).pack(side=tk.LEFT, padx=1)
            vars_dict[f"c{ax}"] = v
        rrow = ttk.Frame(parent); rrow.pack(fill=tk.X, pady=1)
        ttk.Label(rrow, text="r_min:").pack(side=tk.LEFT)
        rmin_v = tk.StringVar(value="0.0")
        ttk.Entry(rrow, textvariable=rmin_v, width=6).pack(side=tk.LEFT, padx=1)
        ttk.Label(rrow, text=" r_max:").pack(side=tk.LEFT)
        rv = tk.StringVar(value="10.0")
        ttk.Entry(rrow, textvariable=rv, width=6).pack(side=tk.LEFT, padx=1)
        ttk.Label(rrow, text="A").pack(side=tk.LEFT)
        vars_dict["r_min"] = rmin_v; vars_dict["r_max"] = rv
        ttk.Button(parent, text="Auto",
                   command=lambda: self._auto_fill_sphere_simple(vars_dict)).pack(anchor="e", pady=2)

    def _auto_fill_box_simple(self, vars_dict):
        if self.state.universe is None: return
        box = self.state.universe.dimensions[:3]
        for i, ax in enumerate(["x","y","z"]):
            vars_dict[f"{ax}_min"].set("0.0")
            vars_dict[f"{ax}_max"].set(f"{box[i]:.1f}")

    def _auto_fill_sphere_simple(self, vars_dict):
        if self.state.universe is None: return
        box = self.state.universe.dimensions[:3]
        for i, ax in enumerate(["x","y","z"]):
            vars_dict[f"c{ax}"].set(f"{box[i]/2:.1f}")
        half = np.sqrt((box[0]/2)**2 + (box[1]/2)**2 + (box[2]/2)**2)
        vars_dict["r_max"].set(f"{half:.1f}")

    def _read_region_params(self, vars_dict):
        """Read region params into flat dict (single-set, no ref/tgt prefix)."""
        iface = vars_dict.get("_iface", tk.BooleanVar(value=False)).get()
        rtype = vars_dict.get("_type", tk.StringVar(value="box")).get()
        mode = vars_dict.get("_mode", tk.StringVar(value="full")).get()
        params = {
            "interface_mode": bool(iface),
            "region_type": "sphere" if rtype == "Spherical" else "box",
            "region_mode": "full" if mode == "Full" else "custom",
        }
        if iface:
            params["surface_marker_type"] = None
            surface_str = vars_dict.get("_iface_surface", tk.StringVar(value="")).get()
            if surface_str and hasattr(self, "_type_map") and surface_str in self._type_map:
                params["surface_marker_type"] = self._type_map[surface_str]
            params["interface_cutoff"] = vars_dict.get("_iface_cutoff", tk.DoubleVar(value=5.0)).get()
            params["bulk_margin"] = vars_dict.get("_iface_margin", tk.DoubleVar(value=2.0)).get()
        elif rtype == "Spherical":
            for ax in ["x","y","z"]:
                params[f"c{ax}"] = float(vars_dict.get(f"c{ax}", tk.StringVar(value="10.0")).get() or "10")
            params["r_min"] = float(vars_dict.get("r_min", tk.StringVar(value="0.0")).get() or "0")
            params["r_max"] = float(vars_dict.get("r_max", tk.StringVar(value="10.0")).get() or "10")
        else:
            for ax in ["x","y","z"]:
                vmin = float(vars_dict.get(f"{ax}_min", tk.StringVar(value="0.0")).get() or "0")
                vmax = float(vars_dict.get(f"{ax}_max", tk.StringVar(value="20.0")).get() or "20")
                params[f"{ax}_min"] = min(vmin, vmax)
                params[f"{ax}_max"] = max(vmin, vmax)
        return params

    # ═══════════════════════════════════════
    # MSD helpers
    # ═══════════════════════════════════════
    def _add_msd_selection(self):
        if not hasattr(self, "_type_map"):
            return
        selected_ids = [tid for tid, var in self._msd_type_vars.items() if var.get()]
        if not selected_ids:
            messagebox.showinfo("提示", "请至少选择一种原子类型。", parent=self.root)
            return
        if len(selected_ids) == 1:
            label = f"Type {selected_ids[0]}"
        else:
            label = "+".join(str(t) for t in selected_ids)
        entry = (selected_ids, label)
        if entry not in [(s[0], s[1]) for s in self.state.msd["selections"]]:
            self.state.msd["selections"].append((selected_ids, label))
            self._msd_listbox.insert(tk.END, label)

    def _remove_msd_selection(self):
        sel = self._msd_listbox.curselection()
        if sel:
            idx = sel[0]
            self.state.msd["selections"].pop(idx)
            self._msd_listbox.delete(idx)

    def _add_msd_task(self):
        if not self.state.msd["selections"]:
            messagebox.showinfo("提示", "请至少添加一个分析选项。", parent=self.root)
            return
        self._task_counter += 1
        custom = self._msd_task_name.get().strip()
        task_name = custom if custom else f"MSD 任务 #{self._task_counter}"
        self._msd_task_name.set("")
        task = {
            "id": self._task_counter, "type": "msd",
            "name": task_name,
            "params": {
                "selections": [(list(s[0]), s[1]) for s in self.state.msd["selections"]],
                "timestep": self._msd_timestep_var.get(),
                "fit_start": self._msd_fit_start_var.get(),
                "com_subtract": self._msd_com_var.get(),
            },
            "status": "queued", "thread": None, "results": None, "error": None,
        }
        self._tasks.append(task)
        self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_msd_task(self, task):
        # Write task params to state
        self.state.msd["selections"] = [
            (list(s[0]), "ref", f"{s[1]} (Ref)") if i == 0 else (list(s[0]), "tgt", f"{s[1]} (Tgt)")
            for i, s in enumerate(task["params"]["selections"])
        ]
        self.state.msd["timestep"] = task["params"]["timestep"]
        self.state.msd["fit_start"] = task["params"]["fit_start"]
        self.state.msd["com_subtract"] = task["params"]["com_subtract"]
        # Copy region params from shared UI (Box/Spherical/Interface)
        rp = self._read_region_params(self._msd_region_vars)
        for k, v in rp.items():
            self.state.msd[k] = v
        self.state.msd["show_fit"] = self._msd_fit_show_var.get()

        task["status"] = "running"
        self._active_task_id = task["id"]
        self._refresh_task_list()
        self._status(f"开始计算 {task['name']}...")

        def on_done(results):
            self.root.after(0, lambda: self._on_msd_task_done(task, results))
        def on_error(msg):
            self.root.after(0, lambda: self._on_task_error(task, msg))

        task["thread"] = ComputeThread(self.state, msd_compute, "msd", None, on_done, on_error)
        task["thread"].start()
        self._compute_thread = task["thread"]
        self._poll_msd_compute()

    def _poll_msd_compute(self):
        """Poll MSD progress every 200ms."""
        if self._compute_thread and self._compute_thread.is_alive():
            prog = self.state.msd.get("progress", {})
            if prog and self._active_task_id is not None:
                task = self._find_task(self._active_task_id)
                if task and task["status"] == "running":
                    frm = prog.get("frame", 0); tot = prog.get("n_frames", 1)
                    pct = int(frm / tot * 100) if tot else 0
                    lbl = task.get("_prog_lbl")
                    if lbl:
                        lbl["text"] = f"{frm}/{tot} ({pct}%)"
            self._poll_id = self.root.after(200, self._poll_msd_compute)
        else:
            self._poll_id = None

    def _on_msd_task_done(self, task, results):
        self._poll_id = None; self._active_task_id = None
        task["results"] = results
        task["status"] = "done"
        self.msd_results = results
        elapsed = self.state.msd.get("elapsed", 0)
        self._status(f"{task['name']} 完成 — {elapsed:.1f}s")
        self._refresh_task_list()
        self._render_msd()
        self._draw_summary()

    def _render_msd(self):
        """Render MSD plot(s) in the MSD tab with ASCII-safe labels."""
        results = getattr(self, "msd_results", None)
        if not results:
            return
        chart_mode = self._msd_chart_var.get()
        show_fit = self._msd_fit_show_var.get()

        valid = {k: v for k, v in results.items() if v.get("error") is None}

        def _build_legend(data, _key):
            label = data.get("label", _key)
            D_val = data.get("D")
            R2_val = data.get("R2")
            if D_val is not None:
                s = f"{label}  D={D_val:.2f} x10^-9 m^2/s"
                if R2_val is not None:
                    s += f"  R^2={R2_val:.3f}"
                return s
            return label

        def _draw():
            if chart_mode == "叠加":
                fig = self._mk_fig()
                ax = fig.add_subplot(111)
                colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                          "#8c564b", "#e377c2", "#7f7f7f"]
                y_max = 0
                for idx, (key, data) in enumerate(valid.items()):
                    color = colors[idx % len(colors)]
                    D_val = data.get("D")
                    legend = _build_legend(data, key)
                    ax.plot(data["t"], data["msd"], color=color, linewidth=1.5, label=legend)
                    if np.nanmax(data["msd"]) > y_max:
                        y_max = np.nanmax(data["msd"])
                    if show_fit and D_val is not None and data.get("slope") is not None:
                        fs = self._msd_fit_start_var.get()
                        t_fit = data["t"][fs:]
                        slope = data["slope"]
                        intercept = np.mean(data["msd"][fs:] - slope * data["t"][fs:])
                        ax.plot(t_fit, slope * t_fit + intercept, color=color,
                                linestyle="--", linewidth=1.0)
                x_max = max(np.nanmax(d["t"]) for d in valid.values())
                ax.set_xlim(0, x_max * 1.02)
                ax.set_ylim(0, y_max * 1.05)
                ax.set_xlabel("t (ps)"); ax.set_ylabel("MSD (A^2)")
                ax.legend(fontsize=7, frameon=False)
                self._show_in_label(self._msd_label, self._figure_to_png(fig))
            else:
                n = len(valid)
                if n == 0: return
                fig = Figure(dpi=100, figsize=(6, 2.5 * n))
                for idx, (key, data) in enumerate(valid.items()):
                    ax = fig.add_subplot(n, 1, idx + 1)
                    D_val = data.get("D")
                    legend = _build_legend(data, key)
                    ax.plot(data["t"], data["msd"], linewidth=1.5, label=legend)
                    if show_fit and D_val is not None and data.get("slope") is not None:
                        fs = self._msd_fit_start_var.get()
                        t_fit = data["t"][fs:]
                        slope = data["slope"]
                        intercept = np.mean(data["msd"][fs:] - slope * data["t"][fs:])
                        ax.plot(t_fit, slope * t_fit + intercept, linestyle="--", linewidth=1.0,
                                color="red")
                    y_m = np.nanmax(data["msd"]); x_m = np.nanmax(data["t"])
                    ax.set_xlim(0, x_m * 1.02); ax.set_ylim(0, y_m * 1.08)
                    ax.set_title(data.get("label", key), fontsize=9)
                    ax.set_xlabel("t (ps)"); ax.set_ylabel("MSD (A^2)")
                    ax.legend(fontsize=7, frameon=False)
                fig.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.08, hspace=0.35)
                self._show_in_label(self._msd_label, self._figure_to_png(fig))
        self.root.after(0, _draw)

    # ═══════════════════════════════════════
    # H-Bond helpers
    # ═══════════════════════════════════════
    def _add_hb_pair(self):
        if not hasattr(self, "_type_map"): return
        dl = self._hb_don_var.get(); hl = self._hb_hyd_var.get(); al = self._hb_acc_var.get()
        if not dl or not hl or not al: return
        don = self._type_map[dl]; hyd = self._type_map[hl]; acc = self._type_map[al]
        custom = self._hb_label_var.get().strip()
        label = custom if custom else f"{don}-{acc}"
        entry = (don, hyd, acc, label)
        if entry not in self.state.hbond["pairs"]:
            self.state.hbond["pairs"].append(entry)
            self._hb_label_var.set("")
            self._hb_pair_list.insert(tk.END, f"{label} (D:{don} H:{hyd} A:{acc})")

    def _remove_hb_pair(self):
        sel = self._hb_pair_list.curselection()
        if sel:
            self.state.hbond["pairs"].pop(sel[0]); self._hb_pair_list.delete(sel[0])

    def _add_hb_task(self):
        if not self.state.hbond["pairs"]:
            messagebox.showinfo("提示", "请至少添加一个氢键对。", parent=self.root); return
        self._task_counter += 1
        custom = self._hb_task_name.get().strip()
        task_name = custom if custom else f"HB 任务 #{self._task_counter}"
        self._hb_task_name.set("")
        task = {
            "id": self._task_counter, "type": "hbond",
            "name": task_name,
            "params": {
                "pairs": list(self.state.hbond["pairs"]),
                "d_a_cutoff": self._hb_da_var.get(),
                "d_h_a_angle_cutoff": self._hb_ang_var.get(),
                "timestep_fs": self._hb_ts_var.get(),
                "dump_every": int(self._hb_de_var.get()),
                "fit_biexponential": self._hb_bi_var.get(),
            },
            "status": "queued", "thread": None, "results": None, "error": None,
        }
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_hb_task(self, task):
        self.state.hbond["pairs"] = list(task["params"]["pairs"])
        self.state.hbond["d_a_cutoff"] = task["params"]["d_a_cutoff"]
        self.state.hbond["d_h_a_angle_cutoff"] = task["params"]["d_h_a_angle_cutoff"]
        self.state.hbond["timestep_fs"] = task["params"]["timestep_fs"]
        self.state.hbond["dump_every"] = int(task["params"]["dump_every"])
        self.state.hbond["fit_biexponential"] = task["params"]["fit_biexponential"]
        rp = self._read_region_params(self._hb_region_vars)
        for k, v in rp.items():
            self.state.hbond[k] = v

        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status(f"开始计算 {task['name']}...")
        def on_done(r):
            self.root.after(0, lambda: self._on_hb_task_done(task, r))
        def on_error(m):
            self.root.after(0, lambda: self._on_task_error(task, m))
        task["thread"] = ComputeThread(self.state, hb_compute, "hbond", None, on_done, on_error)
        task["thread"].start(); self._compute_thread = task["thread"]
        self._poll_hb_compute()

    def _poll_hb_compute(self):
        if self._compute_thread and self._compute_thread.is_alive():
            prog = self.state.hbond.get("progress", {})
            if prog and self._active_task_id is not None:
                task = self._find_task(self._active_task_id)
                if task and task["status"] == "running":
                    frm = prog.get("frame", 0); tot = prog.get("n_frames", 1)
                    lbl = task.get("_prog_lbl")
                    if lbl: lbl["text"] = f"{frm}/{tot} ({int(frm/tot*100) if tot else 0}%)"
            self._poll_id = self.root.after(200, self._poll_hb_compute)
        else:
            self._poll_id = None

    def _on_hb_task_done(self, task, results):
        self._poll_id = None; self._active_task_id = None
        task["results"] = results; task["status"] = "done"
        self.hb_results = results
        elapsed = self.state.hbond.get("elapsed", 0)
        self._status(f"{task['name']} 完成 ({elapsed:.1f}s)")
        self._refresh_task_list(); self._render_hb(); self._draw_summary()

    def _render_hb(self):
        results = getattr(self, "hb_results", None)
        if not results: return
        valid = {k: v for k, v in results.items() if v.get("error") is None}
        if not valid: return
        chart = self._hb_chart_var.get()
        def _draw():
            colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
            if chart == "C(t)":
                fig = self._mk_fig(); ax = fig.add_subplot(111)
                for idx, (k, d) in enumerate(valid.items()):
                    c = colors[idx % len(colors)]; tau = d.get("tau_avg") or d.get("tau")
                    leg = d.get("label", k)
                    if tau: leg += f" tau={tau:.2f} ps"
                    ax.plot(d["t"], d["ct"], color=c, linewidth=1.5, label=leg)
                ax.set_xlabel("t (ps)"); ax.set_ylabel("C(t)")
                ax.legend(fontsize=7, frameon=False)
            else:
                fig = self._mk_fig(); ax = fig.add_subplot(111)
                for idx, (k, d) in enumerate(valid.items()):
                    c = colors[idx % len(colors)]
                    ax.plot(d["t"], d["counts"], color=c, linewidth=1.5,
                            label=f"{d.get('label',k)} ({d.get('n_events',0)} ev)")
                ax.set_xlabel("t (ps)"); ax.set_ylabel("HB count")
                ax.legend(fontsize=7, frameon=False)
            self._show_in_label(self._hb_plot_label, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _export_hb_data(self):
        results = getattr(self, "hb_results", None)
        if not results: messagebox.showinfo("导出", "没有 HB 结果。", parent=self.root); return
        for fn, (hdr, arr) in hb_export(results).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {fn}", initialfile=fn,
                                                filetypes=[("Text","*.txt"),("All","*.*")])
            if path:
                with open(path, "wb") as f: f.write(build_download_buffer(arr, hdr).read())
        self._status("导出完成。")

    # ═══════════════════════════════════════
    # Interaction Energy helpers
    # ═══════════════════════════════════════
    def _check_lammps_status(self):
        ok, msg = check_lammps()
        if ok:
            self._ie_lammps_label.config(text="LAMMPS: detected", foreground="green")
        else:
            self._ie_lammps_label.config(text=f"LAMMPS: not available ({msg})", foreground="red")

    def _browse_ie_in(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择 LAMMPS in 文件",
            filetypes=[("LAMMPS input", "*.in *.txt"), ("All", "*.*")])
        if path: self._ie_in_var.set(path)

    def _parse_ie_groups(self):
        from analyzers.interface_energy.engine import parse_in_file
        fp = self._ie_in_var.get().strip()
        if not fp or not __import__('os').path.exists(fp):
            messagebox.showwarning("错误", "请选择有效的 in 文件。", parent=self.root); return
        parsed = parse_in_file(fp)
        grps = parsed.get("groups", {})
        if grps:
            self.state.ifenergy["groups"] = grps
            self.state.ifenergy["in_file"] = fp
            self._ie_group_list.delete(0, tk.END)
            for g, ts in grps.items():
                self._ie_group_list.insert(tk.END, f"{g}: {ts}")
            names = list(grps.keys())
            self._ie_cb1["values"] = names; self._ie_cb2["values"] = names
            if names: self._ie_cb1.current(0); self._ie_cb2.current(1 if len(names)>1 else 0)
            messagebox.showinfo("解析", f"已解析 {len(grps)} 个分组。", parent=self.root)

    def _add_ie_group(self):
        nm = self._ie_gname_var.get().strip()
        if not nm: return
        tids = [tid for tid, var in self._ie_type_vars.items() if var.get()]
        if not tids: messagebox.showinfo("提示", "请选择类型。", parent=self.root); return
        self.state.ifenergy["groups"][nm] = tids
        self._ie_group_list.insert(tk.END, f"{nm}: {tids}")
        names = list(self.state.ifenergy["groups"].keys())
        self._ie_cb1["values"] = names; self._ie_cb2["values"] = names
        if len(names) >= 2: self._ie_cb2.current(1)
        self._ie_gname_var.set("")

    def _remove_ie_group(self):
        sel = self._ie_group_list.curselection()
        if sel:
            nm = self._ie_group_list.get(sel[0]).split(":")[0]
            del self.state.ifenergy["groups"][nm]
            self._ie_group_list.delete(sel[0])
            names = list(self.state.ifenergy["groups"].keys())
            self._ie_cb1["values"] = names; self._ie_cb2["values"] = names

    def _add_ie_pair(self):
        g1 = self._ie_pair_vars[0].get(); g2 = self._ie_pair_vars[1].get()
        if not g1 or not g2 or g1 == g2: return
        pair = sorted([g1, g2])
        if pair not in self.state.ifenergy["pairs"]:
            self.state.ifenergy["pairs"].append(pair)
            self._ie_pair_list.insert(tk.END, f"{g1} - {g2}")

    def _remove_ie_pair(self):
        sel = self._ie_pair_list.curselection()
        if sel:
            self.state.ifenergy["pairs"].pop(sel[0]); self._ie_pair_list.delete(sel[0])

    def _add_ie_task(self):
        if not self.state.ifenergy["pairs"]:
            messagebox.showinfo("提示", "请至少添加一个配对。", parent=self.root); return
        ok, _ = check_lammps()
        if not ok:
            messagebox.showwarning("LAMMPS", "未检测到 LAMMPS，无法计算。", parent=self.root); return
        self._task_counter += 1
        custom = self._ie_task_name.get().strip()
        tn = custom if custom else f"相互作用能 #{self._task_counter}"
        self._ie_task_name.set("")
        self.state.ifenergy["groups"] = dict(self.state.ifenergy["groups"])
        task = {"id": self._task_counter, "type": "ifenergy", "name": tn,
                "params": {"pairs": list(self.state.ifenergy["pairs"])},
                "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_ie_task(self, task):
        fn = self._ie_in_var.get().strip()
        if fn: self.state.ifenergy["in_file"] = fn
        self.state.ifenergy["pairs"] = list(task["params"]["pairs"])
        rp = self._read_region_params(self._ie_region_vars)
        for k, v in rp.items(): self.state.ifenergy[k] = v
        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status(f"开始计算 {task['name']}...")
        def on_done(r):
            self.root.after(0, lambda: self._on_ie_task_done(task, r))
        def on_error(m):
            self.root.after(0, lambda: self._on_task_error(task, m))
        task["thread"] = ComputeThread(self.state, ie_compute, "ifenergy", None, on_done, on_error)
        task["thread"].start()

    def _on_ie_task_done(self, task, results):
        self._active_task_id = None
        task["results"] = results
        if results and "_error" in results:
            task["status"] = "failed"
            task["error"] = results["_error"]["error"]
            self._status(f"{task['name']} 失败")
        else:
            task["status"] = "done"
            elapsed = self.state.ifenergy.get("elapsed", 0)
            self._status(f"{task['name']} 完成 ({elapsed:.1f}s)")
        self.ie_results = results
        self._refresh_task_list(); self._render_ie_table(); self._draw_summary()

    def _render_ie_table(self):
        results = getattr(self, "ie_results", None)
        if not results:
            return
        if "_error" in results:
            err_msg = results["_error"].get("error", "Unknown error")
            messagebox.showerror("计算失败", f"相互作用能计算失败:\n{err_msg}", parent=self.root)
            return
        data_rows = []; cols = ["Pair", "N_atoms", "E_int/eV", "E_ads/eV", "W_ad/(J/m2)"]
        for k, r in results.items():
            if r.get("error"): continue
            data_rows.append([r.get("label",k), str(r.get("n_a",0)+r.get("n_b",0)),
                f"{r['E_int']:.2f}", f"{r['E_ads']:.4f}", f"{r['W_ad_J']:.3f}"])
        if not data_rows: return
        # Three-line table via matplotlib
        fig = Figure(dpi=120, figsize=(6, 0.4*len(data_rows)+0.6))
        ax = fig.add_subplot(111); ax.axis("off")
        tbl = ax.table(cellText=data_rows, colLabels=cols, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("white"); cell.set_linewidth(0)
            if r == 0: cell.set_text_props(weight="bold"); cell.set_edgecolor("black"); cell.set_linewidth(1.5); cell.visible_edges = "BT"
            elif r == len(data_rows): cell.visible_edges = "B"; cell.set_edgecolor("black"); cell.set_linewidth(1.5)
        fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        self._show_in_label(self._ie_result_label, self._figure_to_png(fig))

    def _export_ie_img(self):
        results = getattr(self, "ie_results", None)
        if not results or "_error" in results:
            messagebox.showinfo("导出", "没有可导出的数据，请先计算。", parent=self.root); return
        path = filedialog.asksaveasfilename(parent=self.root, title="导出三线表",
            defaultextension=".png", filetypes=[("PNG","*.png"),("SVG","*.svg"),("All","*.*")])
        if not path: return
        data_rows = []; cols = ["Pair", "N_atoms", "E_int/eV", "E_ads/eV", "W_ad/(J/m2)"]
        for k, r in results.items():
            if r.get("error"): continue
            data_rows.append([r.get("label",k), str(r.get("n_a",0)+r.get("n_b",0)),
                f"{r['E_int']:.2f}", f"{r['E_ads']:.4f}", f"{r['W_ad_J']:.3f}"])
        if not data_rows: return
        fig = Figure(dpi=150, figsize=(6, 0.4*len(data_rows)+0.6))
        ax = fig.add_subplot(111); ax.axis("off")
        tbl = ax.table(cellText=data_rows, colLabels=cols, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("white"); cell.set_linewidth(0)
            if r == 0: cell.set_text_props(weight="bold"); cell.set_edgecolor("black"); cell.set_linewidth(1.5); cell.visible_edges = "BT"
            elif r == len(data_rows): cell.visible_edges = "B"; cell.set_edgecolor("black"); cell.set_linewidth(1.5)
        fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        fig.savefig(path, format="png" if path.lower().endswith(".png") else "svg", dpi=150)
        self._status(f"已导出: {path}")

    def _export_ie_data(self):
        results = getattr(self, "ie_results", None)
        if not results or "_error" in results:
            messagebox.showinfo("导出", "没有可导出的数据，请先计算。", parent=self.root); return
        path = filedialog.asksaveasfilename(parent=self.root, title="导出数据",
            defaultextension=".csv",
            filetypes=[("CSV","*.csv"),("TXT","*.txt"),("All","*.*")])
        if not path: return
        if path.lower().endswith('.txt'):
            lines = [f"{'Pair':<20} {'N_atoms':>8} {'E_int(eV)':>12} {'E_ads(eV/at)':>14} {'W_ad(J/m2)':>12}",
                     "-" * 70]
            for k, r in results.items():
                if r.get("error"): continue
                lines.append(f"{r.get('label',k):<20} {r.get('n_a',0)+r.get('n_b',0):>8} {r['E_int']:>12.2f} {r['E_ads']:>14.4f} {r['W_ad_J']:>12.3f}")
        else:
            lines = ["Pair,N_atoms,E_int(eV),E_ads(eV/atom),W_ad(J/m2)"]
            for k, r in results.items():
                if r.get("error"): continue
                lines.append(f"{r.get('label',k)},{r.get('n_a',0)+r.get('n_b',0)},{r['E_int']:.4f},{r['E_ads']:.6f},{r['W_ad_J']:.4f}")
        with open(path, "w") as f: f.write("\n".join(lines))
        self._status(f"已导出: {path}")

    # ═══════════════════════════════════════
    # Spectral Heat Flux helpers
    # ═══════════════════════════════════════
    def _browse_shf_files(self):
        paths = filedialog.askopenfilenames(parent=self.root, title="选择力轨迹文件",
            filetypes=[("XYZ","*.xyz"),("All","*.*")])
        if paths:
            self._shf_files_text.delete("1.0", tk.END)
            self._shf_files_text.insert("1.0", "\n".join(paths))

    def _add_shf_channel(self):
        nm = self._shf_chname.get().strip()
        if not nm: return
        L = [int(x.strip()) for x in self._shf_L.get().split(",") if x.strip()]
        R = [int(x.strip()) for x in self._shf_R.get().split(",") if x.strip()]
        self.state.spectral_hf["channels"][nm] = {"L": L, "R": R}
        self._shf_ch_list.insert(tk.END, f"{nm}: L={L} R={R}")
        self._shf_chname.set("")

    def _remove_shf_channel(self):
        sel = self._shf_ch_list.curselection()
        if sel:
            nm = self._shf_ch_list.get(sel[0]).split(":")[0]
            del self.state.spectral_hf["channels"][nm]
            self._shf_ch_list.delete(sel[0])

    def _add_shf_task(self):
        files = self._shf_files_text.get("1.0", tk.END).strip().split("\n")
        files = [f.strip() for f in files if f.strip()]
        if not files:
            messagebox.showinfo("提示", "请添加力轨迹文件。", parent=self.root); return
        if not self.state.spectral_hf["channels"]:
            messagebox.showinfo("提示", "请至少添加一个通道。", parent=self.root); return
        self._task_counter += 1
        tn = self._shf_task_name.get().strip() or f"频谱热流 #{self._task_counter}"
        self._shf_task_name.set("")
        self.state.spectral_hf["traj_files"] = files
        self.state.spectral_hf["timestep"] = self._shf_ts.get()
        self.state.spectral_hf["dump_freq"] = int(self._shf_df.get())
        self.state.spectral_hf["interface_width"] = self._shf_iw.get()
        self.state.spectral_hf["n_segment"] = int(self._shf_ns.get())
        self.state.spectral_hf["overlap"] = self._shf_ov.get()
        self.state.spectral_hf["min_freq"] = self._shf_mf.get()
        self.state.spectral_hf["max_freq"] = self._shf_xf.get()
        self.state.spectral_hf["smooth_method"] = self._shf_sm.get()
        task = {"id": self._task_counter, "type": "shf", "name": tn,
                "params": {}, "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_shf_task(self, task):
        self.state.spectral_hf["traj_files"] = list(self.state.spectral_hf["traj_files"])
        self.state.spectral_hf["channels"] = dict(self.state.spectral_hf["channels"])
        # Progress window
        pw = tk.Toplevel(self.root); pw.title("频谱热流进度")
        pw.geometry("460x200"); pw.transient(self.root)
        pw_lbl = ttk.Label(pw, text="Initializing...", font=("", 10))
        pw_lbl.pack(pady=(12, 2), padx=12, fill=tk.X)
        pw_file = ttk.Label(pw, text="", font=("", 9), foreground="#555")
        pw_file.pack(pady=0, padx=12, fill=tk.X)
        pw_detail = ttk.Label(pw, text="", font=("", 8), foreground="gray")
        pw_detail.pack(pady=(6, 0), padx=12, fill=tk.X)
        pw_bar = ttk.Progressbar(pw, mode="determinate", length=420)
        pw_bar.pack(pady=(8, 12), padx=12)
        # Shared state: background thread ONLY writes here (no tkinter access).
        # Main thread polls via _poll_shf_progress → 100% thread-safe.
        _latest = {"current": 0, "total": 0, "phase": ""}
        def update_prog(current, total, phase):
            _latest["current"] = current
            _latest["total"] = total
            _latest["phase"] = phase

        def _poll_shf_progress():
            if not pw.winfo_exists(): return
            cur, tot, ph = _latest["current"], _latest["total"], _latest["phase"]
            if tot > 0:
                pw_bar["value"] = min(int(cur / tot * 100), 100)
            if ph == "Counting frames...":
                pw_lbl["text"] = "正在统计帧数..."
                pw_file["text"] = f"已扫描 0/{tot} 个文件"
                pw_detail["text"] = ""
            elif ph and ph.startswith("scan:"):
                fn = ph.replace("scan:", "")
                pw_lbl["text"] = "正在统计帧数..."
                pw_file["text"] = f"已扫描 {cur}/{tot}: {fn}"
                pw_detail["text"] = ""
            elif ph == "Reading trajectories...":
                pw_lbl["text"] = "准备读取轨迹数据..."
                pw_file["text"] = ""
                pw_detail["text"] = ""
            elif ph == "FFT segments":
                pw_lbl["text"] = "正在计算 FFT 频谱..."
                pw_file["text"] = ""
                pw_detail["text"] = f"Welch 分段: {cur}/{tot}"
            elif ph and ph.startswith("FFT:"):
                ch_name = ph.replace("FFT: ", "")
                pw_lbl["text"] = f"FFT 计算: {ch_name}"
                pw_file["text"] = ""
                pw_detail["text"] = f"通道 {cur}/{tot}"
            else:
                pw_lbl["text"] = f"读取: {ph}"
                pw_file["text"] = f"当前帧 {cur:,} / {tot:,}"
                pw_detail["text"] = ""
            self.root.after(150, _poll_shf_progress)

        self.root.after(150, _poll_shf_progress)  # start polling

        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status("计算频谱热流...")
        def on_done(r):
            self.root.after(0, lambda: self._on_shf_done(task, r, pw))
        def on_error(m):
            self.root.after(0, lambda: self._on_shf_error(task, m, pw))

        def _compute_safe(state):
            import traceback as _tb
            try:
                return shf_compute(state, progress_cb=update_prog)
            except Exception:
                import datetime as _dt
                log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "shf_error.log")
                with open(log_path, "w", encoding="utf-8") as _f:
                    _f.write(f"Time: {_dt.datetime.now()}\n")
                    _f.write(f"sys.executable: {sys.executable}\n")
                    _tb.print_exc(file=_f)
                raise

        task["thread"] = ComputeThread(self.state, _compute_safe, "spectral_hf", None, on_done, on_error)
        task["thread"].start()

    def _on_shf_done(self, task, results, pw):
        if pw.winfo_exists(): pw.destroy()
        task["results"] = results
        if results and "_error" in results:
            task["status"] = "failed"
            task["error"] = results["_error"]["error"]
            self._status(f"{task['name']} 失败")
        else:
            task["status"] = "done"
            elapsed = self.state.spectral_hf.get("elapsed", 0)
            self._status(f"{task['name']} 完成 ({elapsed:.1f}s)" if elapsed else f"{task['name']} 完成")
        self.shf_results = results
        self._refresh_task_list(); self._render_shf(); self._draw_summary()

    def _on_shf_error(self, task, msg, pw):
        if pw.winfo_exists(): pw.destroy()
        task["status"] = "failed"; task["error"] = msg
        self.shf_results = {"_error": {"error": msg}}
        self._status(f"{task['name']} 失败"); self._refresh_task_list()
        self._render_shf(); self._draw_summary()

    def _render_shf(self):
        results = getattr(self, "shf_results", None)
        if not results: return
        if "_error" in results:
            err_msg = results["_error"].get("error", "Unknown error")
            messagebox.showerror("计算失败", f"频谱热流计算失败:\n{err_msg}", parent=self.root)
            return
        valid = {k: v for k, v in results.items() if not k.startswith("_") and v.get("error") is None}
        if not valid: return
        area = results.get("_area", 0)
        def _draw():
            colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
            fig = self._mk_fig(); ax = fig.add_subplot(111)
            for idx, (k, d) in enumerate(valid.items()):
                c = colors[idx % len(colors)]
                y = d.get("q_smooth", d["q_rms"])
                conv = d.get("convergence", 0)
                ax.plot(d["freq"], y, color=c, linewidth=1.5, label=f"{k} (conv={conv:.2f})")
            ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("q (GW/m^2/THz)")
            ax.set_title(f"Area: {area:.1f} A^2" if area else "")
            ax.legend(fontsize=7, frameon=False)
            self._show_in_label(self._shf_plot, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _export_shf_img(self):
        results = getattr(self, "shf_results", None)
        if not results:
            messagebox.showinfo("导出", "没有可导出的数据，请先计算。", parent=self.root); return
        if "_error" in results:
            err_msg = results["_error"].get("error", "Unknown error")
            messagebox.showerror("计算失败", f"频谱热流计算失败:\n{err_msg}", parent=self.root); return
        path = filedialog.asksaveasfilename(parent=self.root, title="导出频谱图",
            defaultextension=".png", filetypes=[("PNG","*.png"),("SVG","*.svg"),("All","*.*")])
        if not path: return
        valid = {k: v for k, v in results.items() if not k.startswith("_") and v.get("error") is None}
        if not valid: return
        def _draw():
            colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
            fig = Figure(dpi=150); ax = fig.add_subplot(111)
            for idx, (k, d) in enumerate(valid.items()):
                c = colors[idx % len(colors)]
                y = d.get("q_smooth", d["q_rms"])
                conv = d.get("convergence", 0)
                ax.plot(d["freq"], y, color=c, linewidth=1.5, label=f"{k} (conv={conv:.2f})")
            ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("q (GW/m^2/THz)")
            ax.legend(fontsize=7, frameon=False)
            fig.subplots_adjust(left=0.14, right=0.95, top=0.95, bottom=0.13)
            fig.savefig(path, format="png" if path.lower().endswith(".png") else "svg", dpi=150)
            self._status(f"已导出: {path}")
        self.root.after(0, _draw)

    def _export_shf_data(self):
        results = getattr(self, "shf_results", None)
        if not results:
            messagebox.showinfo("导出", "没有可导出的数据，请先计算。", parent=self.root); return
        if "_error" in results:
            err_msg = results["_error"].get("error", "Unknown error")
            messagebox.showerror("计算失败", f"频谱热流计算失败:\n{err_msg}", parent=self.root); return
        for fn, (hdr, arr) in shf_export(results).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {fn}", initialfile=fn,
                filetypes=[("Text","*.txt"),("All","*.*")])
            if path:
                with open(path, "wb") as f: f.write(build_download_buffer(arr, hdr).read())
        self._status("导出完成。")

    # ═══════════════════════════════════════
    # VDOS helpers
    # ═══════════════════════════════════════
    def _browse_vd_vacf(self):
        paths = filedialog.askopenfilenames(parent=self.root, title="选择 VACF 文件(可多选)",
            filetypes=[("DAT","*.dat"),("TXT","*.txt"),("All","*.*")])
        if paths:
            self._vd_vacf_path.set("; ".join(paths))

    def _add_vd_vacf(self):
        label = self._vd_vacf_label.get().strip()
        paths_str = self._vd_vacf_path.get().strip()
        if not paths_str:
            messagebox.showinfo("提示", "请选择 VACF 文件。", parent=self.root); return
        paths = [p.strip() for p in paths_str.split(";") if p.strip()]
        for i, path in enumerate(paths):
            lbl = label if label and len(paths) == 1 else (label or os.path.splitext(os.path.basename(path))[0])
            if len(paths) > 1:
                lbl = f"{lbl}_{i+1}" if label else os.path.splitext(os.path.basename(path))[0]
            self.state.vdos["vacf_files"][lbl] = path
            self._vd_vacf_list.insert(tk.END, f"{lbl}: {os.path.basename(path)}")
        self._vd_vacf_label.set(""); self._vd_vacf_path.set("")

    def _remove_vd_vacf(self):
        sel = self._vd_vacf_list.curselection()
        if sel:
            label = self._vd_vacf_list.get(sel[0]).split(":")[0]
            del self.state.vdos["vacf_files"][label]
            self._vd_vacf_list.delete(sel[0])

    def _add_vd_task(self):
        if not self.state.vdos.get("vacf_files"):
            messagebox.showinfo("提示", "请至少添加一个 VACF 文件。", parent=self.root); return
        self._task_counter += 1
        tn = self._vd_task_name.get().strip() or f"VDOS #{self._task_counter}"
        self._vd_task_name.set("")
        self.state.vdos["vacf_files"] = dict(self.state.vdos["vacf_files"])
        self.state.vdos["window"] = self._vd_win.get()
        self.state.vdos["max_freq"] = self._vd_mf.get()
        self.state.vdos["smooth_method"] = self._vd_sm.get()
        self.state.vdos["smooth_window"] = self._vd_sw.get()
        self.state.vdos["_timestep"] = self._vd_timestep.get()
        task = {"id": self._task_counter, "type": "vdos", "name": tn, "params": {},
                "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_vd_task(self, task):
        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status("计算 VDOS...")
        def on_done(r):
            self.root.after(0, lambda: self._on_vd_done(task, r))
        def on_error(m):
            self.root.after(0, lambda: self._on_task_error(task, m))
        task["thread"] = ComputeThread(self.state, vd_compute, "vdos", None, on_done, on_error)
        task["thread"].start()

    def _on_vd_done(self, task, results):
        task["results"] = results
        if results and "_error" in results:
            task["status"] = "failed"
            task["error"] = results["_error"]["error"]
            self._status(f"{task['name']} 失败")
        else:
            task["status"] = "done"
            self._status(f"{task['name']} 完成")
        self.vd_results = results
        self._refresh_task_list(); self._render_vd(); self._draw_summary()
        # Update K-L/IAR prerequisite status
        self._update_vd_kl_iar_status()

    def _render_vd(self):
        results = getattr(self, "vd_results", None)
        if not results: return
        if "_error" in results:
            messagebox.showerror("计算失败", f"VDOS 计算失败:\n{results['_error']['error']}", parent=self.root)
            return
        valid = {k: v for k, v in results.items() if not k.startswith("_") and v.get("error") is None}
        if not valid: return
        info = results.get("_info", "")
        mode = self._vd_chart_mode.get()
        colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
        def _draw():
            if mode == "叠加":
                fig = self._mk_fig(); ax = fig.add_subplot(111)
                for idx, (k, d) in enumerate(valid.items()):
                    c = colors[idx % len(colors)]
                    y = d.get("vdos_smooth", d["vdos_raw"])
                    ax.plot(d["freq"], y, color=c, linewidth=1.5, label=k)
                ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("VDOS")
                if info: ax.set_title(info)
                ax.legend(fontsize=7, frameon=False)
                self._show_in_label(self._vd_plot, self._figure_to_png(fig))
            else:
                n = len(valid)
                rows = (n + 1) // 2
                fig = self._mk_fig(figsize=(8, 3 * rows))
                for idx, (k, d) in enumerate(valid.items()):
                    ax = fig.add_subplot(rows, min(2, n), idx + 1)
                    y = d.get("vdos_smooth", d["vdos_raw"])
                    ax.plot(d["freq"], y, color=colors[idx % len(colors)], linewidth=1.5)
                    ax.set_title(k, fontsize=9)
                    ax.set_xlabel("Freq (THz)"); ax.set_ylabel("VDOS")
                fig.subplots_adjust(hspace=0.4, wspace=0.3, left=0.1, right=0.95, top=0.95, bottom=0.1)
                self._show_in_label(self._vd_plot, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _export_vd_data(self):
        results = getattr(self, "vd_results", None)
        if not results or "_error" in results:
            messagebox.showinfo("导出", "没有可导出的数据。", parent=self.root); return
        for fn, (hdr, arr) in vd_export(results).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {fn}", initialfile=fn,
                filetypes=[("Text","*.txt"),("All","*.*")])
            if path:
                with open(path, "wb") as f: f.write(build_download_buffer(arr, hdr).read())
        self._status("导出完成。")

    def _update_vd_kl_iar_status(self):
        """Update K-L and IAR prerequisite labels after VDOS/KL computation."""
        vd_ok = getattr(self, "vd_results", None) is not None
        if hasattr(self, "_vd_kl_status"):
            self._vd_kl_status.config(
                text="VDOS 已就绪，可计算 K-L" if vd_ok else "需先计算 VDOS",
                foreground="green" if vd_ok else "gray")
        # Update KL combo values from VACF labels
        vd = getattr(self, "vd_results", None)
        labels = [k for k in (vd or {}).keys() if not k.startswith("_") and not (vd.get(k) or {}).get("error")] if vd else []
        if hasattr(self, "_vd_kl_cb1"):
            self._vd_kl_cb1["values"] = labels
            self._vd_kl_cb2["values"] = labels
            if labels:
                self._vd_kl_cb1.current(0)
                self._vd_kl_cb2.current(min(1, len(labels)-1))
        # Update IAR status
        if hasattr(self, "_vd_iar_status"):
            kl = self.state.vdos.get("kl_results")
            iar_count = 0
            if kl and "_error" not in kl:
                iar_count = sum(1 for r in kl.values() if isinstance(r, dict) and r.get("KL_AB", 0) > 1.0)
            if iar_count:
                self._vd_iar_status.config(text=f"KL>1 的对: {iar_count}", foreground="green")
            else:
                self._vd_iar_status.config(text="需先计算 K-L 散度" if not kl else "无 KL>1 配对", foreground="gray")

    def _add_kl_task(self):
        vd = getattr(self, "vd_results", None)
        if not vd or "_error" in vd:
            messagebox.showinfo("提示", "请先计算 VDOS。", parent=self.root); return
        if not self.state.vdos["kl_pairs"]:
            messagebox.showinfo("提示", "请添加 K-L 配对。", parent=self.root); return
        self._task_counter += 1
        tn = f"K-L #{self._task_counter}"
        self.state.vdos["kl_min_freq"] = self._vd_kl_mi.get()
        self.state.vdos["kl_max_freq"] = self._vd_kl_ma.get()
        task = {"id": self._task_counter, "type": "vdos_kl", "name": tn, "params": {},
                "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")
        self._run_kl_task(task)

    def _add_iar_task(self):
        kl = self.state.vdos.get("kl_results")
        if not kl or "_error" in kl:
            messagebox.showinfo("提示", "请先计算 K-L 散度。", parent=self.root); return
        iar_count = sum(1 for r in kl.values() if isinstance(r, dict) and r.get("KL_AB", 0) > 1.0)
        if not iar_count:
            messagebox.showinfo("提示", "没有 KL>1 的配对，无需计算 IAR。", parent=self.root); return
        traj = self._vd_iar_traj.get().strip()
        if not traj:
            messagebox.showinfo("提示", "请选择低温力轨迹文件。", parent=self.root); return
        self._task_counter += 1
        tn = f"IAR #{self._task_counter}"
        self.state.vdos["traj_low_T"] = traj
        self.state.vdos["iar_window"] = self._vd_iar_w.get()
        task = {"id": self._task_counter, "type": "vdos_iar", "name": tn, "params": {},
                "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")
        self._run_iar_task(task)

    def _run_kl_task(self, task):
        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status("计算 K-L...")
        class _S: pass
        s = _S(); s.vdos = {}
        for k, v in self.state.vdos.items(): s.vdos[k] = v
        s.vd_results = getattr(self, "vd_results", None)
        from analyzers.vdos.engine import compute_kl
        def do_kl(st):
            return compute_kl(s)
        def on_done(r):
            self.root.after(0, lambda: self._on_kl_done(task, r))
        def on_error(m):
            self.root.after(0, lambda: self._on_task_error(task, m))
        task["thread"] = ComputeThread(self.state, do_kl, "vdos", None, on_done, on_error)
        task["thread"].start()

    def _run_iar_task(self, task):
        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status("计算 IAR...")
        from analyzers.vdos.engine import compute_iar
        def on_done(r):
            self.root.after(0, lambda: self._on_iar_done(task, r))
        def on_error(m):
            self.root.after(0, lambda: self._on_task_error(task, m))
        task["thread"] = ComputeThread(self.state, compute_iar, "vdos", None, on_done, on_error)
        task["thread"].start()

    def _on_kl_done(self, task, results):
        task["results"] = results; task["status"] = "done"
        self.state.vdos["kl_results"] = results
        self.vd_kl_results = results
        self._status(f"{task['name']} 完成"); self._refresh_task_list()
        self._update_vd_kl_iar_status(); self._render_kl_table()

    def _on_iar_done(self, task, results):
        task["results"] = results; task["status"] = "done"
        self.state.vdos["iar_results"] = results
        self.vd_iar_results = results
        self._status(f"{task['name']} 完成"); self._refresh_task_list()
        self._render_iar_table()

    def _add_kl_pair(self):
        g1 = self._vd_kl_cb1.get(); g2 = self._vd_kl_cb2.get()
        if not g1 or not g2 or g1 == g2: return
        p = sorted([g1, g2])
        if list(p) not in self.state.vdos["kl_pairs"]:
            self.state.vdos["kl_pairs"].append(list(p))
            self._vd_kl_list.insert(tk.END, f"{g1} - {g2}")

    def _remove_kl_pair(self):
        sel = self._vd_kl_list.curselection()
        if sel:
            self.state.vdos["kl_pairs"].pop(sel[0]); self._vd_kl_list.delete(sel[0])

    def _run_kl(self):
        if not self.state.vdos["kl_pairs"]:
            messagebox.showinfo("提示", "请添加配对。", parent=self.root); return
        self.state.vdos["kl_min_freq"] = self._vd_kl_mi.get()
        self.state.vdos["kl_max_freq"] = self._vd_kl_ma.get()
        # Build a temporary state-like object
        class _S: pass
        s = _S(); s.vdos = {}
        for k, v in self.state.vdos.items(): s.vdos[k] = v
        s.vd_results = getattr(self, "vd_results", None)
        from analyzers.vdos.engine import compute_kl
        try:
            kl_res = compute_kl(s)
            self.state.vdos["kl_results"] = kl_res
            self.vd_kl_results = kl_res
            self._render_kl_table()
            # Update IAR status
            iar_count = sum(1 for r in kl_res.values() if isinstance(r, dict) and r.get("KL_AB", 0) > 1.0)
            self._vd_iar_status.config(text=f"KL>1 的对: {iar_count}" if iar_count else "无 KL>1 配对")
        except Exception as e:
            messagebox.showerror("K-L 错误", str(e), parent=self.root)

    def _browse_iar_traj(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择低温力轨迹",
            filetypes=[("XYZ","*.xyz"),("All","*.*")])
        if path: self._vd_iar_traj.set(path)

    def _run_iar(self):
        traj = self._vd_iar_traj.get().strip()
        if not traj:
            messagebox.showinfo("提示", "请选择低温力轨迹。", parent=self.root); return
        kl = self.state.vdos.get("kl_results")
        if not kl or "_error" in kl:
            messagebox.showinfo("提示", "请先计算 K-L 散度。", parent=self.root); return
        self.state.vdos["traj_low_T"] = traj
        self.state.vdos["iar_window"] = self._vd_iar_w.get()
        from analyzers.vdos.engine import compute_iar
        try:
            iar_res = compute_iar(self.state)
            self.state.vdos["iar_results"] = iar_res
            self.vd_iar_results = iar_res
            self._render_iar_table()
        except Exception as e:
            messagebox.showerror("IAR 错误", str(e), parent=self.root)

    def _render_kl_table(self):
        kl = self.state.vdos.get("kl_results")
        if not kl or "_error" in kl: return
        cols = ["Pair", "KL(A||B)", "KL(B||A)", "JS", "Overlap", "Cosine"]
        data = []
        for k, r in kl.items():
            if r.get("error"): continue
            data.append([k, f"{r['KL_AB']:.4f}", f"{r['KL_BA']:.4f}", f"{r['JS']:.4f}", f"{r['Overlap']:.4f}", f"{r['Cosine']:.4f}"])
        if not data: return
        def _draw():
            fig = Figure(dpi=120, figsize=(6, 0.35*len(data)+0.5))
            ax = fig.add_subplot(111); ax.axis("off")
            tbl = ax.table(cellText=data, colLabels=cols, cellLoc="center", loc="center")
            tbl.auto_set_font_size(False); tbl.set_fontsize(7)
            for (r, c), cell in tbl.get_celld().items():
                cell.set_edgecolor("white"); cell.set_linewidth(0)
                if r == 0: cell.set_text_props(weight="bold"); cell.set_edgecolor("black"); cell.set_linewidth(1.2); cell.visible_edges = "BT"
                elif r == len(data): cell.visible_edges = "B"; cell.set_edgecolor("black"); cell.set_linewidth(1.2)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", pad_inches=0.05); buf.seek(0)
            img = tk.PhotoImage(data=buf.read())
            self._vd_kl_label.configure(image=img); self._vd_kl_label._photo = img
        self.root.after(0, _draw)

    def _render_iar_table(self):
        iar = self.state.vdos.get("iar_results")
        if not iar or "_error" in iar: return
        cols = ["Pair", "sigma_F"]
        data = []
        for k, r in iar.items():
            if r.get("error"): continue
            data.append([k, f"{r['sigma_F']:.6f}"])
        if not data: return
        def _draw():
            fig = Figure(dpi=120, figsize=(4, 0.35*len(data)+0.5))
            ax = fig.add_subplot(111); ax.axis("off")
            tbl = ax.table(cellText=data, colLabels=cols, cellLoc="center", loc="center")
            tbl.auto_set_font_size(False); tbl.set_fontsize(8)
            for (r, c), cell in tbl.get_celld().items():
                cell.set_edgecolor("white"); cell.set_linewidth(0)
                if r == 0: cell.set_text_props(weight="bold"); cell.set_edgecolor("black"); cell.set_linewidth(1.2); cell.visible_edges = "BT"
                elif r == len(data): cell.visible_edges = "B"; cell.set_edgecolor("black"); cell.set_linewidth(1.2)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", pad_inches=0.05); buf.seek(0)
            img = tk.PhotoImage(data=buf.read())
            self._vd_iar_label.configure(image=img); self._vd_iar_label._photo = img
        self.root.after(0, _draw)

    # ═══════════════════════════════════════
    # PPR helpers
    # ═══════════════════════════════════════
    def _browse_pr_traj(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择速度轨迹",
            filetypes=[("XYZ","*.xyz"),("LAMMPS Trj","*.lammpstrj"),("All","*.*")])
        if path: self._pr_traj_path.set(path)

    def _load_pr_traj(self):
        traj = self._pr_traj_path.get().strip()
        if not traj:
            messagebox.showinfo("提示", "请先选择轨迹文件。", parent=self.root); return
        data = self._data_var.get().strip()
        ts = self._pr_timestep.get()
        self._pr_load_status.config(text="加载中...", foreground="orange")
        # Progress popup
        pw = tk.Toplevel(self.root); pw.title("加载轨迹")
        pw.geometry("380x100"); pw.transient(self.root)
        ttk.Label(pw, text="正在读取速度轨迹，请稍候...", font=("", 10)).pack(pady=(12, 4))
        pw_bar = ttk.Progressbar(pw, mode="indeterminate", length=340)
        pw_bar.pack(pady=(4, 12), padx=12); pw_bar.start(20)
        def _do_load():
            try:
                from analyzers.vdos.engine import load_velocity_trajectory
                u, types, n_frames, err = load_velocity_trajectory(data, traj, ts)
            except Exception as e:
                u, types, n_frames, err = None, [], 0, str(e)
            self.root.after(0, lambda: self._on_pr_loaded(u, types, n_frames, err, traj, ts, pw))
        import threading
        threading.Thread(target=_do_load, daemon=True).start()

    def _on_pr_loaded(self, u, types, n_frames, err, traj, ts, pw):
        if pw.winfo_exists(): pw.destroy()
        if err:
            self._pr_load_status.config(text=f"失败: {err}", foreground="red")
            return
        self.state.ppr["_u"] = u
        self.state.ppr["_traj_path"] = traj
        self.state.ppr["_timestep"] = ts
        self._build_pr_type_checkboxes(types)
        self._pr_load_status.config(
            text=f"已加载: {n_frames} 帧, {len(types)} 种类型", foreground="green")
        self._status(f"PPR 轨迹已加载 — {n_frames} 帧")

    def _add_pr_group(self):
        nm = self._pr_gname.get().strip()
        if not nm: return
        tids = [tid for tid, var in self._pr_type_vars.items() if var.get()]
        if not tids: messagebox.showinfo("提示", "请选择类型。", parent=self.root); return
        self.state.ppr["groups"][nm] = tids
        self._pr_glist.insert(tk.END, f"{nm}: {tids}")
        self._pr_gname.set("")

    def _remove_pr_group(self):
        sel = self._pr_glist.curselection()
        if sel:
            nm = self._pr_glist.get(sel[0]).split(":")[0]
            del self.state.ppr["groups"][nm]; self._pr_glist.delete(sel[0])

    def _add_pr_task(self):
        if not self.state.ppr["groups"]:
            messagebox.showinfo("提示", "请至少添加一个分组。", parent=self.root); return
        if not self.state.ppr.get("_u") and not self.state.universe:
            messagebox.showinfo("提示", "请先加载含速度的轨迹文件。", parent=self.root); return
        self._task_counter += 1
        tn = self._pr_task_name.get().strip() or f"PPR #{self._task_counter}"
        self._pr_task_name.set("")
        self.state.ppr["groups"] = dict(self.state.ppr["groups"])
        self.state.ppr["window"] = self._pr_win.get()
        self.state.ppr["max_freq"] = self._pr_mf.get()
        self.state.ppr["smooth_method"] = self._pr_sm.get()
        self.state.ppr["smooth_window"] = self._pr_sw.get()
        self.state.ppr["exclude_frozen"] = self._pr_ef.get()
        self.state.ppr["_traj_path"] = self._pr_traj_path.get()
        self.state.ppr["_timestep"] = self._pr_timestep.get()
        rp = self._read_region_params(self._pr_region_vars)
        for k, v in rp.items(): self.state.ppr[k] = v
        task = {"id": self._task_counter, "type": "ppr", "name": tn, "params": {},
                "status": "queued", "thread": None, "results": None, "error": None}
        self._tasks.append(task); self._refresh_task_list()
        self._status(f"已添加: {task['name']}")

    def _run_pr_task(self, task):
        # Progress window (same pattern as SHF)
        pw = tk.Toplevel(self.root); pw.title("PPR 进度")
        pw.geometry("460x180"); pw.transient(self.root)
        pw_lbl = ttk.Label(pw, text="Initializing...", font=("", 10))
        pw_lbl.pack(pady=(12, 2), padx=12, fill=tk.X)
        pw_detail = ttk.Label(pw, text="", font=("", 9), foreground="#555")
        pw_detail.pack(pady=0, padx=12, fill=tk.X)
        pw_bar = ttk.Progressbar(pw, mode="determinate", length=420)
        pw_bar.pack(pady=(8, 12), padx=12)
        _latest = {"current": 0, "total": 0, "phase": ""}
        def update_prog(current, total, phase):
            _latest["current"] = current
            _latest["total"] = total
            _latest["phase"] = phase

        def _poll():
            if not pw.winfo_exists(): return
            cur, tot, ph = _latest["current"], _latest["total"], _latest["phase"]
            if tot > 0:
                pw_bar["value"] = min(int(cur / tot * 100), 100)
            if ph == "PPR: subprocess":
                pw_lbl["text"] = "正在计算 PPR (子进程)..."
                pw_detail["text"] = ""
            elif ph:
                pw_lbl["text"] = f"{ph}"
                pw_detail["text"] = f"{cur:,} / {tot:,}" if tot > 0 else ""
            self.root.after(150, _poll)

        self.root.after(150, _poll)
        task["status"] = "running"; self._active_task_id = task["id"]
        self._refresh_task_list(); self._status("计算 PPR...")

        def on_done(r):
            self.root.after(0, lambda: self._on_pr_done(task, r, pw))
        def on_error(m):
            self.root.after(0, lambda: self._on_pr_error(task, m, pw))

        def _compute_safe(state):
            try:
                return pr_compute(state, progress_cb=update_prog)
            except Exception:
                import traceback, datetime
                log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppr_error.log")
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(f"Time: {datetime.datetime.now()}\n")
                    traceback.print_exc(file=f)
                raise

        task["thread"] = ComputeThread(self.state, _compute_safe, "ppr", None, on_done, on_error)
        task["thread"].start()

    def _on_pr_done(self, task, results, pw):
        if pw.winfo_exists(): pw.destroy()
        task["results"] = results
        if results and "_error" in results:
            task["status"] = "failed"
            task["error"] = results["_error"]["error"]
            self._status(f"{task['name']} 失败")
        else:
            task["status"] = "done"
            self._status(f"{task['name']} 完成")
        self.pr_results = results
        self._refresh_task_list(); self._render_pr(); self._draw_summary()

    def _on_pr_error(self, task, msg, pw):
        if pw.winfo_exists(): pw.destroy()
        task["status"] = "failed"; task["error"] = msg
        self.pr_results = {"_error": {"error": msg}}
        self._status(f"{task['name']} 失败"); self._refresh_task_list()
        self._render_pr(); self._draw_summary()

    def _render_pr(self):
        results = getattr(self, "pr_results", None)
        if not results: return
        if "_error" in results:
            messagebox.showerror("计算失败", f"PPR 计算失败:\n{results['_error']['error']}", parent=self.root)
            return
        valid = {k: v for k, v in results.items() if not k.startswith("_") and v.get("error") is None}
        if not valid: return
        info = results.get("_info", "")
        style = self._plot_style.get()
        def _draw():
            colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
            fig = self._mk_fig(); ax = fig.add_subplot(111)
            for idx, (k, d) in enumerate(valid.items()):
                c = colors[idx % len(colors)]
                y = d.get("ppr_smooth", d["ppr_raw"])
                na = d.get('n_atoms', 0)
                leg = f"{k} ({na} at)" if na else k
                ax.plot(d["freq"], y, style, color=c, markersize=4, linewidth=1.5, label=leg)
            ax.set_xlabel("Frequency (THz)"); ax.set_ylabel("PPR")
            ax.set_ylim(0, 1)
            if info: ax.set_title(info)
            ax.legend(fontsize=7, frameon=False)
            self._show_in_label(self._pr_plot, self._figure_to_png(fig))
        self.root.after(0, _draw)

    def _export_pr_data(self):
        results = getattr(self, "pr_results", None)
        if not results or "_error" in results:
            messagebox.showinfo("导出", "没有可导出的数据。", parent=self.root); return
        for fn, (hdr, arr) in pr_export(results).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {fn}", initialfile=fn,
                filetypes=[("Text","*.txt"),("All","*.*")])
            if path:
                with open(path, "wb") as f: f.write(build_download_buffer(arr, hdr).read())
        self._status("导出完成。")

    # ═══════════════════════════════════════
    # Config / Export
    # ═══════════════════════════════════════
    def _load_config(self):
        path = filedialog.askopenfilename(parent=self.root, title="加载配置",
                                          filetypes=[("JSON", "*.json"), ("所有文件", "*.*")])
        if path and cfg_load(self.state, path):
            self._axis_var.set(self.state.axis)
            mm = {"independent": "独立模式", "unified": "统一模式", "full": "全区域"}
            self._mode_var.set(mm.get(self.state.region_mode, "独立模式"))
            self._rmax_var.set(self.state.rdf["r_max"]); self._dr_var.set(self.state.rdf["dr"])
            self._frames_var.set(self.state.rdf["n_sample_frames"])
            self._rdf_pair_list.delete(0, tk.END)
            for r, t in self.state.rdf["pairs"]:
                self._rdf_pair_list.insert(tk.END, f"类型 {r} -> 类型 {t}")
            # MSD
            self._msd_listbox.delete(0, tk.END)
            for entry in self.state.msd["selections"]:
                tids_or_one, rsrc, lbl = entry[0], entry[1], entry[2]
                self._msd_listbox.insert(tk.END, lbl)
            self._msd_timestep_var.set(self.state.msd["timestep"])
            self._msd_fit_start_var.set(self.state.msd["fit_start"])
            self._msd_com_var.set(self.state.msd["com_subtract"])
            self._msd_fit_show_var.set(self.state.msd["show_fit"])
            self._msd_cutoff_var.set(self.state.msd["interface_cutoff"])
            self._msd_margin_var.set(self.state.msd["bulk_margin"])
            if self.state.universe:
                self._update_region_labels(); self._render_density()
            messagebox.showinfo("配置", "配置已加载。", parent=self.root)
        elif path:
            messagebox.showwarning("配置", "配置加载失败。", parent=self.root)

    def _save_config(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="保存配置",
                                            defaultextension=".json",
                                            filetypes=[("JSON", "*.json"), ("所有文件", "*.*")])
        if path:
            cfg_save(self.state, path)
            messagebox.showinfo("配置", f"已保存到:\n{path}", parent=self.root)

    def _export_density_data(self):
        """Export density profile data as txt."""
        if self.state.universe is None:
            messagebox.showinfo("导出", "请先加载数据。", parent=self.root); return

        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出密度数据",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("所有文件", "*.*")],
        )
        if not path:
            return

        fs = self._density_frame_start
        fe = self._density_frame_end if self._density_frame_mode.get() == "range" else fs
        ax = self.state.axis

        def _write():
            dd = compute_density(self.state.universe, ax, frame_start=fs, frame_end=fe)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# Density profile along {ax}\n")
                f.write(f"# Frames: {fs}-{fe}\n")
                cols = sorted(dd.keys())
                header = " ".join([f"{'coord(A)':>10s}"] + [f"type_{t:>10s}" for t in cols])
                f.write(f"#{header}\n")
                for i in range(len(dd[cols[0]][0])):
                    row = [f"{dd[cols[0]][0][i]:10.3f}"] + [f"{dd[t][1][i]:10d}" for t in cols]
                    f.write(" ".join(row) + "\n")
            self._status(f"已导出: {path}")
        self.root.after(0, _write)

    def _export_plot(self, which):
        if which == "density" and self.state.universe is None:
            messagebox.showinfo("导出", "请先加载数据。", parent=self.root); return
        if which in ("gr", "cn") and not self.results:
            messagebox.showinfo("导出", "请先计算 RDF。", parent=self.root); return
        if which == "msd" and not getattr(self, "msd_results", None):
            messagebox.showinfo("导出", "请先计算 MSD。", parent=self.root); return
        if which == "hb" and not getattr(self, "hb_results", None):
            messagebox.showinfo("导出", "请先计算 H-Bond。", parent=self.root); return
        if which == "vdos" and not getattr(self, "vd_results", None):
            messagebox.showinfo("导出", "请先计算 VDOS。", parent=self.root); return
        if which == "ppr" and not getattr(self, "pr_results", None):
            messagebox.showinfo("导出", "请先计算 PPR。", parent=self.root); return

        path = filedialog.asksaveasfilename(
            parent=self.root, title=f"导出 {which} 图",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("所有文件", "*.*")],
        )
        if not path: return

        style = self._plot_style.get()
        region_mode = self.state.region_mode
        ref_region = self.state.ref_region
        tgt_region = self.state.tgt_region
        ax_name = self.state.axis

        def _render():
            from matplotlib.patches import Rectangle
            fig = Figure(dpi=150)
            ax = fig.add_subplot(111)

            if which == "density":
                fs = self._density_frame_start
                fe = self._density_frame_end if self._density_frame_mode.get() == "range" else fs
                dd = compute_density(self.state.universe, ax_name, frame_start=fs, frame_end=fe)
                for tid in sorted(dd):
                    centers, counts = dd[tid]
                    ax.plot(centers, counts, style, markersize=4, linewidth=1.2, label=f"type {tid}")
                ymax = ax.get_ylim()[1] or 1
                if region_mode != "full":
                    rf = ref_region
                    ax.add_patch(Rectangle((rf[0], 0), rf[1]-rf[0], ymax,
                                 facecolor="red", alpha=0.12, edgecolor="red",
                                 linewidth=1.5, linestyle="--"))
                ax.set_xlabel(f"{ax_name} (Å)"); ax.set_ylabel("Atom count")
            elif which == "gr":
                for key, data in self.results.items():
                    if data.get("error"): continue
                    ax.plot(data["r"], data["g"], style, markersize=4, linewidth=1.5, label=key)
                    p = data.get("peaks")
                    if p:
                        ax.scatter(p["r_peak"], p["g_peak"], c="red", s=40, marker="v", zorder=5)
                ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8)
                ax.set_xlabel("r (Å)"); ax.set_ylabel("g(r)")
            elif which == "cn":
                for key, data in self.results.items():
                    if data.get("error"): continue
                    ax.plot(data["r"], data["cn"], style, markersize=4, linewidth=1.5, label=key)
                ax.set_xlabel("r (A)"); ax.set_ylabel("CN(r)")
            elif which == "msd":
                msd_res = getattr(self, "msd_results", {})
                for key, data in msd_res.items():
                    if data.get("error"): continue
                    D_val = data.get("D"); lbl = data.get("label", key)
                    if D_val is not None: lbl += f" | D={D_val:.2f}"
                    ax.plot(data["t"], data["msd"], style, markersize=4, linewidth=1.5, label=lbl)
                ax.set_xlabel("t (ps)"); ax.set_ylabel("MSD (A^2)")
            elif which == "hb":
                hb_res = getattr(self, "hb_results", {})
                for key, data in hb_res.items():
                    if data.get("error"): continue
                    tau = data.get("tau_avg") or data.get("tau"); lbl = data.get("label", key)
                    if tau: lbl += f" tau={tau:.2f} ps"
                    ax.plot(data["t"], data["ct"], style, markersize=4, linewidth=1.5, label=lbl)
                ax.set_xlabel("t (ps)"); ax.set_ylabel("C(t)")
            elif which == "msd_placeholder":
                msd_res = getattr(self, "msd_results", {})
                for key, data in msd_res.items():
                    if data.get("error"): continue
                    D_val = data.get("D")
                    lbl = data.get("label", key)
                    if D_val is not None:
                        lbl += f" | D={D_val:.2f}"
                    ax.plot(data["t"], data["msd"], style, markersize=4, linewidth=1.5, label=lbl)
                ax.set_xlabel("t (ps)"); ax.set_ylabel("MSD (Å²)")

            ax.legend(**self._legend_kwargs())
            fig.subplots_adjust(left=0.14, right=0.95, top=0.95, bottom=0.13)
            fmt = "png" if path.lower().endswith(".png") else "svg"
            fig.savefig(path, format=fmt, dpi=150)
            self._status(f"已导出: {path}")
        self.root.after(0, _render)

    def _export_data(self):
        """Export RDF data."""
        if not self.results:
            messagebox.showinfo("导出", "没有 RDF 结果。", parent=self.root); return
        for filename, (header, arr) in rdf_export(self.results).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {filename}",
                                                initialfile=filename,
                                                filetypes=[("Text", "*.txt"), ("所有文件", "*.*")])
            if path:
                with open(path, "wb") as f:
                    f.write(build_download_buffer(arr, header).read())
        self._status("导出完成。")

    def _export_msd_data(self):
        """Export MSD data."""
        msd_res = getattr(self, "msd_results", None)
        if not msd_res:
            messagebox.showinfo("导出", "没有 MSD 结果。", parent=self.root); return
        for filename, (header, arr) in msd_export(msd_res).items():
            path = filedialog.asksaveasfilename(parent=self.root, title=f"导出 {filename}",
                                                initialfile=filename,
                                                filetypes=[("Text", "*.txt"), ("所有文件", "*.*")])
            if path:
                with open(path, "wb") as f:
                    f.write(build_download_buffer(arr, header).read())
        self._status("导出完成。")

    def _status(self, msg):
        self._status_var.set(msg)
        # Also write to log tab
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        entry = f"[{ts}] {msg}\n"
        self._log_entries.append(entry)
        if hasattr(self, "_log_text"):
            try:
                self._log_text.configure(state=tk.NORMAL)
                self._log_text.insert(tk.END, entry)
                self._log_text.see(tk.END)
                self._log_text.configure(state=tk.DISABLED)
            except Exception:
                pass


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

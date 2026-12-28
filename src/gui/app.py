import math
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.model import (
    CoverageKPI,
    DEFAULT_FLOOR_HEIGHT_M,
    GRID_SIZE,
    GridMap,
    MAX_FLOORS,
    MAX_GRID_SIZE,
    MIN_FLOORS,
    MIN_GRID_SIZE,
    MapRepository,
    MaterialType,
    SimulationParams,
    SimulationResult,
    Transmitter,
)
from src.propagation import MultiWallEngine, calculate_kpi
from src.optimization import SAResult
from src.gui.helpers_3d import (
    MATERIAL_CMAP,
    SIGNAL_BOUNDS,
    SIGNAL_CMAP,
    SIGNAL_NORM,
    can_place_transmitter_3d,
    export_simulation_csv,
    floors_word,
    get_matrix_3d,
    load_map_file,
    make_cached_evaluator,
    parse_simulation_params,
    render_3d_overview_figure,
    run_greedy_3d,
    run_sa_3d,
    save_map_file,
)

PRESET_MAPS_DIR = Path(__file__).resolve().parents[2] / "data" / "maps"

SLAB_LABELS: list[tuple[str, MaterialType]] = [
    ("Powietrze (0)", MaterialType.AIR),
    ("Szkło / G-K (1)", MaterialType.GLASS),
    ("Drewno / Cegła (2)", MaterialType.BRICK),
    ("Beton / Żelbet (3)", MaterialType.CONCRETE),
]
LABEL_TO_MATERIAL = {lbl: mat for lbl, mat in SLAB_LABELS}
MATERIAL_TO_LABEL = {mat: lbl for lbl, mat in SLAB_LABELS}


def _bresenham_cells(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    cells = []
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r0 < r1 else -1), (1 if c0 < c1 else -1)
    err = dc - dr
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


def _is_rect_modifier(event) -> bool:
    gui_event = getattr(event, "guiEvent", None)
    state = getattr(gui_event, "state", 0) if gui_event is not None else 0
    if state & (0x0001 | 0x0004):
        return True
    key = (getattr(event, "key", None) or "").lower()
    return "shift" in key or "control" in key or "ctrl" in key


class WifiSimulatorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Symulator Propagacji Wi-Fi (Indoor 3D)")
        win_w = min(1420, self.root.winfo_screenwidth() - 40)
        win_h = min(830, self.root.winfo_screenheight() - 70)
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(1160, 720)

        self.engine = MultiWallEngine()
        self.grid_map = GridMap(
            matrix=np.zeros((GRID_SIZE, GRID_SIZE), dtype=int),
            floor_height_m=DEFAULT_FLOOR_HEIGHT_M,
            floor_material=MaterialType.CONCRETE,
            floor_materials=None,
        )
        self.current_floor = 0
        self.transmitters: list[Transmitter] = []
        self.selected = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.erased_during_drag = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)

        self._tx_layer_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._cache_signature: tuple | None = None
        self.preset_maps: dict[str, Path] = {p.stem: p for p in MapRepository.list_maps(PRESET_MAPS_DIR)}

        self.view_mode = "edit"
        self.tool_mode = tk.StringVar(value="walls")
        self.cols_var = tk.StringVar(value=str(GRID_SIZE))
        self.rows_var = tk.StringVar(value=str(GRID_SIZE))
        self.floor_var = tk.StringVar(value="Piętro 0 (Parter)")
        self.floor_height_var = tk.StringVar(value=f"{DEFAULT_FLOOR_HEIGHT_M:.1f}")
        self.slab_var = tk.StringVar(value=MATERIAL_TO_LABEL[MaterialType.CONCRETE])
        self.slab_caption_var = tk.StringVar(value="Domyślny strop:")

        self.band_var = tk.StringVar(value="2.4 GHz")
        self.agg_var = tk.StringVar(value="MAX")
        self.cell_size_var = tk.StringVar(value="0.5")
        self.ptx_var = tk.StringVar(value="20.0")
        self.cov_thr_var = tk.StringVar(value="-75.0")
        self.dead_thr_var = tk.StringVar(value="-85.0")
        self.n_ap_var = tk.StringVar(value="3")
        self.preset_var = tk.StringVar(value=next(iter(self.preset_maps), ""))

        self.drag_mode: str | None = None
        self.last_cell: tuple[int, int] | None = None
        self.rect_anchor: tuple[int, int] | None = None
        self.rect_current: tuple[int, int] | None = None

        self._bg = None
        self.wall_texts = []
        self.ap_artists = []
        self.last_result: SimulationResult | None = None
        self.last_sa_result: SAResult | None = None

        self._build_ui()
        self._sync_floor_controls()
        self._configure_axes_for_size(GRID_SIZE, GRID_SIZE)
        self._refresh_view()

    def _num_floors(self) -> int:
        return 1 if self.grid_map.matrix.ndim == 2 else int(self.grid_map.matrix.shape[0])

    def _floor_shape(self) -> tuple[int, int]:
        if self.grid_map.matrix.ndim == 2:
            return int(self.grid_map.matrix.shape[0]), int(self.grid_map.matrix.shape[1])
        return int(self.grid_map.matrix.shape[1]), int(self.grid_map.matrix.shape[2])

    def _active_floor_matrix(self) -> np.ndarray:
        return self.grid_map.matrix if self.grid_map.matrix.ndim == 2 else self.grid_map.matrix[self.current_floor]

    def _normalize_floor_materials(self):
        num_floors = self._num_floors()
        default_mat = MaterialType(int(getattr(self.grid_map, "floor_material", MaterialType.CONCRETE)))
        if num_floors <= 1:
            self.grid_map.floor_materials = None
            return
        needed = num_floors - 1
        current = [MaterialType(int(m)) for m in list(self.grid_map.floor_materials or [])[:needed]]
        while len(current) < needed:
            current.append(default_mat)
        self.grid_map.floor_materials = current

    def _invalidate_cache(self):
        self._tx_layer_cache.clear()
        self._cache_signature = None

    def _get_cache_for(self, params: SimulationParams) -> dict[tuple[int, int, int], np.ndarray]:
        fmats = tuple(int(m) for m in (self.grid_map.floor_materials or []))
        sig = (
            self.grid_map.matrix.tobytes(),
            self.grid_map.matrix.shape,
            self.grid_map.cell_size_m,
            float(getattr(self.grid_map, "floor_height_m", DEFAULT_FLOOR_HEIGHT_M)),
            int(getattr(self.grid_map, "floor_material", MaterialType.CONCRETE)),
            fmats,
            params.frequency_mhz,
            params.default_power_dbm,
        )
        if sig != self._cache_signature:
            self._tx_layer_cache.clear()
            self._cache_signature = sig
        return self._tx_layer_cache

    def _build_ui(self):
        left_outer = tk.Frame(self.root, width=415)
        left_outer.pack(side=tk.LEFT, fill=tk.Y)
        left_outer.pack_propagate(False)

        left_canvas = tk.Canvas(left_outer, highlightthickness=0)
        left_scroll = ttk.Scrollbar(left_outer, orient="vertical", command=left_canvas.yview)
        left = tk.Frame(left_canvas, padx=8, pady=4)
        left.bind("<Configure>", lambda _e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
        left_win = left_canvas.create_window((0, 0), window=left, anchor="nw")
        left_canvas.bind("<Configure>", lambda e: left_canvas.itemconfigure(left_win, width=e.width))
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_wheel(event):
            if left_canvas.bbox("all") and left_canvas.winfo_height() < left_canvas.bbox("all")[3]:
                left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        left_canvas.bind("<Enter>", lambda _e: left_canvas.bind_all("<MouseWheel>", _on_wheel))
        left_canvas.bind("<Leave>", lambda _e: left_canvas.unbind_all("<MouseWheel>"))

        # 1. Kondygnacje 3D i stropy
        floor_box = tk.LabelFrame(left, text=f"Kondygnacje 3D ({MIN_FLOORS}–{MAX_FLOORS})", padx=6, pady=4)
        floor_box.pack(fill=tk.X, pady=(0, 3))

        f_nav = tk.Frame(floor_box)
        f_nav.pack(fill=tk.X, pady=(0, 3))
        tk.Button(f_nav, text="◀", width=3, command=lambda: self.step_floor(-1)).pack(side=tk.LEFT)
        self.floor_combo = ttk.Combobox(f_nav, textvariable=self.floor_var, state="readonly", width=18)
        self.floor_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.floor_combo.bind("<<ComboboxSelected>>", self._on_floor_selected)
        tk.Button(f_nav, text="▶", width=3, command=lambda: self.step_floor(1)).pack(side=tk.RIGHT)

        f_btns = tk.Frame(floor_box)
        f_btns.pack(fill=tk.X, pady=(0, 4))
        tk.Button(f_btns, text="+ Dodaj", bg="#c8e6c9", command=self.add_floor).grid(row=0, column=0, padx=1, sticky="ew")
        tk.Button(f_btns, text="Kopiuj", bg="#fff9c4", command=self.copy_floor).grid(row=0, column=1, padx=1, sticky="ew")
        tk.Button(f_btns, text="- Usuń", bg="#ffcdd2", command=self.remove_floor).grid(row=0, column=2, padx=1, sticky="ew")
        for col in range(3):
            f_btns.columnconfigure(col, weight=1)

        f_cfg = tk.Frame(floor_box)
        f_cfg.pack(fill=tk.X)
        tk.Label(f_cfg, text="Wysokość piętra [m]:", anchor="w").grid(row=0, column=0, sticky="w", pady=1)
        tk.Entry(f_cfg, textvariable=self.floor_height_var, width=10).grid(row=0, column=1, sticky="e", pady=1)
        tk.Label(f_cfg, textvariable=self.slab_caption_var, anchor="w").grid(row=1, column=0, sticky="w", pady=1)
        self.slab_combo = ttk.Combobox(
            f_cfg, textvariable=self.slab_var, values=[lbl for lbl, _ in SLAB_LABELS], state="readonly", width=15
        )
        self.slab_combo.grid(row=1, column=1, sticky="e", pady=1)
        self.slab_combo.bind("<<ComboboxSelected>>", self._on_slab_changed)
        f_cfg.columnconfigure(0, weight=1)

        # 2. Narzędzie myszy
        tool_box = tk.LabelFrame(left, text="Narzędzie myszy (aktywne piętro)", padx=6, pady=3)
        tool_box.pack(fill=tk.X, pady=(0, 3))
        tk.Radiobutton(
            tool_box, text="Edycja ścian (LPM zaznacz, PPM czyść)",
            variable=self.tool_mode, value="walls", command=self._on_tool_change,
        ).pack(anchor="w")
        tk.Radiobutton(
            tool_box, text="Nadajniki AP (LPM dodaj, PPM usuń)",
            variable=self.tool_mode, value="ap", command=self._on_tool_change,
        ).pack(anchor="w")
        tk.Label(tool_box, text="Shift/Ctrl + LPM lub PPM: prostokąt", fg="#455a64", font=("Arial", 8)).pack(
            anchor="w", padx=(20, 0)
        )

        # 3. Materiały 0–3
        mat_box = tk.LabelFrame(left, text="Wypełnij zaznaczenie (0–3)", padx=6, pady=4)
        mat_box.pack(fill=tk.X, pady=(0, 3))
        materials = [
            ("Powietrze (0)", MaterialType.AIR, "#e0e0e0", 0, 0),
            ("Szkło/G-K (1)", MaterialType.GLASS, "#81d4fa", 0, 1),
            ("Drewno/Cegła (2)", MaterialType.BRICK, "#d87a4a", 1, 0),
            ("Beton/Żelbet (3)", MaterialType.CONCRETE, "#90a4ae", 1, 1),
        ]
        for label, mat, color, r, c in materials:
            tk.Button(mat_box, text=label, bg=color, width=14, command=lambda m=mat: self.fill_selected(m)).grid(
                row=r, column=c, padx=2, pady=2, sticky="ew"
            )
        tk.Button(mat_box, text="Odznacz", command=self.clear_selection).grid(
            row=2, column=0, padx=2, pady=(3, 1), sticky="ew"
        )
        tk.Button(mat_box, text="Wyczyść piętro (0)", bg="#ef9a9a", command=self.clear_all).grid(
            row=2, column=1, padx=2, pady=(3, 1), sticky="ew"
        )
        mat_box.columnconfigure(0, weight=1)
        mat_box.columnconfigure(1, weight=1)

        # 4. Rozmiar piętra
        size_box = tk.LabelFrame(left, text=f"Rozmiar piętra ({MIN_GRID_SIZE}–{MAX_GRID_SIZE})", padx=6, pady=4)
        size_box.pack(fill=tk.X, pady=(0, 3))
        tk.Label(size_box, text="X:").pack(side=tk.LEFT)
        tk.Entry(size_box, textvariable=self.cols_var, width=5).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(size_box, text="Y:").pack(side=tk.LEFT)
        tk.Entry(size_box, textvariable=self.rows_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        tk.Button(size_box, text="Zmień rozmiar", command=self.resize_grid).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 5. Parametry symulacji
        param_box = tk.LabelFrame(left, text="Parametry symulacji", padx=6, pady=4)
        param_box.pack(fill=tk.X, pady=(0, 3))
        rows_ui = [
            ("Pasmo:", ttk.Combobox(param_box, textvariable=self.band_var, values=["2.4 GHz", "5 GHz"], state="readonly", width=11)),
            ("Agregacja:", ttk.Combobox(param_box, textvariable=self.agg_var, values=["MAX", "SUM"], state="readonly", width=11)),
            ("Skala kratki [m]:", tk.Entry(param_box, textvariable=self.cell_size_var, width=13)),
            ("Moc Ptx [dBm]:", tk.Entry(param_box, textvariable=self.ptx_var, width=13)),
            ("Próg pokrycia [dBm]:", tk.Entry(param_box, textvariable=self.cov_thr_var, width=13)),
            ("Martwa strefa [dBm]:", tk.Entry(param_box, textvariable=self.dead_thr_var, width=13)),
            ("Liczba AP (SA):", tk.Entry(param_box, textvariable=self.n_ap_var, width=13)),
        ]
        for idx, (lbl, widget) in enumerate(rows_ui):
            tk.Label(param_box, text=lbl, anchor="w").grid(row=idx, column=0, sticky="w", pady=1)
            widget.grid(row=idx, column=1, sticky="e", pady=1)
        param_box.columnconfigure(0, weight=1)
        tk.Button(param_box, text="Zastosuj parametry", command=self.apply_params).grid(
            row=len(rows_ui), column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )

        # 6. Symulacja, 3D i optymalizacja
        act_box = tk.LabelFrame(left, text="Symulacja, 3D i optymalizacja", padx=6, pady=4)
        act_box.pack(fill=tk.X, pady=(0, 3))
        self.mode_btn = tk.Button(act_box, text="Pokaż heatmapę (Symulacja)", bg="#a5d6a7", command=self.toggle_view_mode)
        self.mode_btn.pack(fill=tk.X, pady=1)
        tk.Button(act_box, text="Podgląd 3D / przekrój pięter", bg="#80deea", command=self.show_3d_view).pack(fill=tk.X, pady=1)
        tk.Button(act_box, text="Zaproponuj kolejny AP (Greedy 3D)", bg="#bbdefb", command=self.run_greedy).pack(fill=tk.X, pady=1)
        tk.Button(act_box, text="Optymalizuj N AP (SA 3D)", bg="#ce93d8", command=self.run_sa).pack(fill=tk.X, pady=1)
        tk.Button(act_box, text="Wykres zbieżności SA", command=self.show_convergence_chart).pack(fill=tk.X, pady=1)
        tk.Button(act_box, text="Usuń wszystkie AP", command=self.clear_transmitters).pack(fill=tk.X, pady=1)

        # 7. Gotowe mapy i pliki
        io_box = tk.LabelFrame(left, text="Gotowe mapy i pliki", padx=6, pady=4)
        io_box.pack(fill=tk.X)
        preset_row = tk.Frame(io_box)
        preset_row.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        ttk.Combobox(
            preset_row, textvariable=self.preset_var, values=list(self.preset_maps.keys()), state="readonly", width=15
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(preset_row, text="Załaduj", command=self.load_preset_map).pack(side=tk.RIGHT)
        tk.Button(io_box, text="Wczytaj", command=self.load_map).grid(row=1, column=0, padx=2, sticky="ew")
        tk.Button(io_box, text="Zapisz", command=self.save_map).grid(row=1, column=1, padx=2, sticky="ew")
        tk.Button(io_box, text="CSV", command=self.export_csv).grid(row=1, column=2, padx=2, sticky="ew")
        for col in range(3):
            io_box.columnconfigure(col, weight=1)

        # Prawa strona: plansza + podwójny KPI + status
        right = tk.Frame(self.root, padx=8, pady=6)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(7.0, 6.0))
        self.im_walls = self.ax.imshow(self._active_floor_matrix(), cmap=MATERIAL_CMAP, vmin=0, vmax=3, interpolation="nearest")
        self.im_heat = self.ax.imshow(
            np.full((GRID_SIZE, GRID_SIZE), -120.0), cmap=SIGNAL_CMAP, norm=SIGNAL_NORM, interpolation="nearest", visible=False
        )
        self.sel_rgba = np.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=float)
        self.im_sel = self.ax.imshow(self.sel_rgba, interpolation="nearest", animated=True)

        self.ax.grid(which="minor", color="#333333", linestyle="-", linewidth=0.4)
        self.ax.tick_params(which="minor", size=0)
        self.cbar = self.fig.colorbar(
            self.im_heat, ax=self.ax, fraction=0.046, pad=0.04, boundaries=SIGNAL_BOUNDS, ticks=[-85, -75, -65, -55]
        )
        self.cbar.set_label("RSSI [dBm]")
        self.cbar.ax.set_visible(False)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)

        kpi_frame = tk.LabelFrame(right, text="Wskaźniki jakości (KPI)", padx=8, pady=4)
        kpi_frame.pack(fill=tk.X, pady=(6, 2))
        self.kpi_labels: dict[str, tk.Label] = {}

        tk.Label(kpi_frame, text="Aktywne piętro:", font=("Arial", 9, "bold"), fg="#1f4e79").grid(
            row=0, column=0, sticky="w", padx=(2, 8), pady=1
        )
        for col, (key, text) in enumerate([
            ("fl_coverage", "Pokrycie: —"), ("fl_dead", "Martwe: —"),
            ("fl_avg", "Śr. RSSI: —"), ("fl_min", "Min. RSSI: —"), ("fl_aps", "AP piętra: 0"),
        ], start=1):
            lbl = tk.Label(kpi_frame, text=text, font=("Arial", 9), anchor="w")
            lbl.grid(row=0, column=col, sticky="w", padx=6, pady=1)
            self.kpi_labels[key] = lbl

        tk.Label(kpi_frame, text="Cały budynek:", font=("Arial", 9, "bold"), fg="#1b7837").grid(
            row=1, column=0, sticky="w", padx=(2, 8), pady=1
        )
        for col, (key, text) in enumerate([
            ("coverage", "Pokrycie: —"), ("dead", "Martwe: —"), ("avg", "Śr. RSSI: —"),
            ("min", "Min. RSSI: —"), ("aps", "AP łącznie: 0"), ("conflicts", "Konflikty: 0"),
        ], start=1):
            lbl = tk.Label(kpi_frame, text=text, font=("Arial", 9, "bold"), anchor="w")
            lbl.grid(row=1, column=col, sticky="w", padx=6, pady=1)
            self.kpi_labels[key] = lbl
        for col in range(1, 7):
            kpi_frame.columnconfigure(col, weight=1)

        self.status_var = tk.StringVar(value="Gotowe. LPM zaznacza, Shift/Ctrl+LPM zaznacza prostokąt, PPM czyści.")
        tk.Label(right, textvariable=self.status_var, anchor="w", fg="#37474f").pack(fill=tk.X, pady=(2, 0))

    def _set_status(self, msg: str):
        self.status_var.set(msg)

    def _floor_label(self, idx: int) -> str:
        return f"Piętro {idx} (Parter)" if idx == 0 else f"Piętro {idx}"

    def _sync_floor_controls(self):
        num_floors = self._num_floors()
        self.current_floor = max(0, min(self.current_floor, num_floors - 1))
        labels = [self._floor_label(i) for i in range(num_floors)]
        self.floor_combo["values"] = labels
        self.floor_var.set(labels[self.current_floor])

        self._normalize_floor_materials()
        if num_floors == 1:
            self.slab_caption_var.set("Domyślny strop:")
            mat = MaterialType(int(getattr(self.grid_map, "floor_material", MaterialType.CONCRETE)))
        elif self.current_floor < num_floors - 1:
            self.slab_caption_var.set(f"Strop P{self.current_floor}–P{self.current_floor + 1}:")
            mat = MaterialType(int(self.grid_map.floor_materials[self.current_floor]))
        else:
            self.slab_caption_var.set(f"Strop P{self.current_floor - 1}–P{self.current_floor}:")
            mat = MaterialType(int(self.grid_map.floor_materials[self.current_floor - 1]))
        self.slab_var.set(MATERIAL_TO_LABEL[mat])

    def _on_floor_selected(self, _event=None):
        idx = self.floor_combo.current()
        if idx >= 0 and idx != self.current_floor:
            self.current_floor = idx
            self.selected[:] = False
            self._sync_floor_controls()
            self._set_status(f"Przełączono na {self._floor_label(self.current_floor)}.")
            self._refresh_view()

    def step_floor(self, delta: int):
        target = self.current_floor + delta
        if 0 <= target < self._num_floors():
            self.current_floor = target
            self.selected[:] = False
            self._sync_floor_controls()
            self._set_status(f"Przełączono na {self._floor_label(self.current_floor)}.")
            self._refresh_view()

    def _on_slab_changed(self, _event=None):
        mat = LABEL_TO_MATERIAL[self.slab_var.get()]
        num_floors = self._num_floors()
        self.grid_map.floor_material = mat
        if num_floors > 1:
            self._normalize_floor_materials()
            slab_idx = self.current_floor if self.current_floor < num_floors - 1 else num_floors - 2
            self.grid_map.floor_materials[slab_idx] = mat
            self._set_status(f"Zmieniono materiał stropu P{slab_idx}–P{slab_idx + 1} na {mat.name}.")
        else:
            self._set_status(f"Ustawiono domyślny materiał stropu: {mat.name}.")
        self._invalidate_cache()
        self._refresh_view()

    def _append_floor(self, floor_matrix: np.ndarray, msg_prefix: str):
        if self._num_floors() >= MAX_FLOORS:
            messagebox.showwarning("Limit pięter", f"Maksymalna liczba kondygnacji to {MAX_FLOORS}.")
            return
        mat3d = get_matrix_3d(self.grid_map)
        new_3d = np.concatenate([mat3d, floor_matrix[np.newaxis, :, :]], axis=0)
        self.grid_map.matrix = new_3d
        default_mat = MaterialType(int(getattr(self.grid_map, "floor_material", MaterialType.CONCRETE)))
        if self.grid_map.floor_materials is None:
            self.grid_map.floor_materials = [default_mat] * (new_3d.shape[0] - 1)
        else:
            self.grid_map.floor_materials.append(default_mat)
        self.current_floor = new_3d.shape[0] - 1
        self.selected[:] = False
        self.last_sa_result = None
        self._invalidate_cache()
        self._sync_floor_controls()
        self._set_status(f"{msg_prefix}: utworzono {self._floor_label(self.current_floor)}.")
        self._refresh_view()

    def add_floor(self):
        rows, cols = self._floor_shape()
        self._append_floor(np.zeros((rows, cols), dtype=int), "Dodano puste piętro")

    def copy_floor(self):
        self._append_floor(self._active_floor_matrix().copy(), f"Skopiowano układ z P{self.current_floor}")

    def remove_floor(self):
        if self._num_floors() <= MIN_FLOORS:
            self._set_status("Budynek musi posiadać co najmniej 1 kondygnację.")
            return
        removed = self.current_floor
        kept = np.delete(get_matrix_3d(self.grid_map), removed, axis=0)
        self.grid_map.matrix = kept[0] if kept.shape[0] == 1 else kept

        if self.grid_map.floor_materials is not None:
            fmats = list(self.grid_map.floor_materials)
            if fmats:
                fmats.pop(min(removed, len(fmats) - 1))
            self.grid_map.floor_materials = fmats if kept.shape[0] > 1 else None

        updated_txs: list[Transmitter] = []
        for tx in self.transmitters:
            tz = int(getattr(tx, "z", 0))
            if tz == removed:
                continue
            if tz > removed:
                tx.z = tz - 1
            updated_txs.append(tx)
        self.transmitters = updated_txs

        self.current_floor = max(0, removed - 1)
        self.selected[:] = False
        self.last_sa_result = None
        self._invalidate_cache()
        self._sync_floor_controls()
        self._set_status(f"Usunięto Piętro {removed}. Liczba pięter: {self._num_floors()}.")
        self._refresh_view()

    def _configure_axes_for_size(self, rows: int, cols: int):
        extent = (-0.5, cols - 0.5, rows - 0.5, -0.5)
        self.selected = np.zeros((rows, cols), dtype=bool)
        self.erased_during_drag = np.zeros((rows, cols), dtype=bool)
        self.sel_rgba = np.zeros((rows, cols, 4), dtype=float)

        self.im_walls.set_data(self._active_floor_matrix())
        self.im_walls.set_extent(extent)
        self.im_heat.set_data(np.full((rows, cols), -120.0))
        self.im_heat.set_extent(extent)
        self.im_sel.set_data(self.sel_rgba)
        self.im_sel.set_extent(extent)

        self.ax.set_xlim(-0.5, cols - 0.5)
        self.ax.set_ylim(rows - 0.5, -0.5)
        self.ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        self.ax.set_xticks(range(0, cols, max(1, cols // 8)))
        self.ax.set_yticks(range(0, rows, max(1, rows // 8)))

    def resize_grid(self):
        try:
            new_cols, new_rows = int(self.cols_var.get()), int(self.rows_var.get())
            if not (MIN_GRID_SIZE <= new_cols <= MAX_GRID_SIZE and MIN_GRID_SIZE <= new_rows <= MAX_GRID_SIZE):
                raise ValueError
        except ValueError:
            messagebox.showerror("Błędny rozmiar", f"Podaj liczby całkowite X i Y z zakresu {MIN_GRID_SIZE}–{MAX_GRID_SIZE}.")
            return

        mat3d = get_matrix_3d(self.grid_map)
        num_floors, old_rows, old_cols = mat3d.shape
        new_3d = np.zeros((num_floors, new_rows, new_cols), dtype=int)
        new_3d[:, :min(old_rows, new_rows), :min(old_cols, new_cols)] = mat3d[:, :min(old_rows, new_rows), :min(old_cols, new_cols)]
        self.grid_map.matrix = new_3d[0] if num_floors == 1 else new_3d

        self.transmitters = [
            tx for tx in self.transmitters
            if 0 <= tx.x < new_cols and 0 <= tx.y < new_rows
            and 0 <= int(getattr(tx, "z", 0)) < num_floors
            and new_3d[int(getattr(tx, "z", 0)), tx.y, tx.x] == MaterialType.AIR
        ]
        self.last_sa_result = None
        self._invalidate_cache()
        self._configure_axes_for_size(new_rows, new_cols)
        self._set_status(f"Zmieniono rozmiar piętra na {new_cols}×{new_rows}.")
        self._refresh_view()

    def _on_draw(self, _event):
        self._bg = self.canvas.copy_from_bbox(self.ax.bbox)
        self.ax.draw_artist(self.im_sel)

    def _blit_overlay(self):
        self.sel_rgba[:] = (0.0, 0.0, 0.0, 0.0)
        self.sel_rgba[self.selected] = (0.1, 0.45, 1.0, 0.45)
        if self.erased_during_drag.any():
            self.sel_rgba[self.erased_during_drag] = (0.96, 0.96, 0.96, 0.92)
        if self.rect_anchor is not None and self.rect_current is not None:
            r0, r1 = sorted((self.rect_anchor[0], self.rect_current[0]))
            c0, c1 = sorted((self.rect_anchor[1], self.rect_current[1]))
            color = (0.1, 0.45, 1.0, 0.55) if self.drag_mode == "rect_select" else (0.9, 0.2, 0.2, 0.45)
            self.sel_rgba[r0 : r1 + 1, c0 : c1 + 1] = color

        self.im_sel.set_data(self.sel_rgba)
        if self._bg is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        self.ax.draw_artist(self.im_sel)
        self.canvas.blit(self.ax.bbox)

    def _read_params(self) -> tuple[SimulationParams, int] | None:
        try:
            cell_size, floor_height, params, n_ap = parse_simulation_params(
                self.cell_size_var.get(), self.ptx_var.get(), self.cov_thr_var.get(),
                self.dead_thr_var.get(), self.n_ap_var.get(), self.band_var.get(),
                self.agg_var.get(), self.floor_height_var.get(),
            )
        except ValueError as exc:
            messagebox.showerror("Błędne parametry", str(exc))
            return None
        self.grid_map.cell_size_m = cell_size
        self.grid_map.floor_height_m = floor_height
        return params, n_ap

    def _on_tool_change(self):
        if self.tool_mode.get() == "walls" and self.view_mode != "edit":
            self.view_mode = "edit"
            self.mode_btn.config(text="Pokaż heatmapę (Symulacja)", bg="#a5d6a7")
            self._refresh_view()

    def _event_to_cell(self, event) -> tuple[int, int] | None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return None
        rows, cols = self._floor_shape()
        col, row = int(np.floor(event.xdata + 0.5)), int(np.floor(event.ydata + 0.5))
        return (row, col) if (0 <= row < rows and 0 <= col < cols) else None

    def _handle_ap_click(self, cell: tuple[int, int], button: int):
        row, col = cell
        fl = self.current_floor
        if button == 1:
            if not can_place_transmitter_3d(self.grid_map, col, row, self.transmitters, z=fl):
                msg = (
                    f"Blokada: na ścianie ({col}, {row}, P{fl}) nie można postawić nadajnika."
                    if int(self._active_floor_matrix()[row, col]) != int(MaterialType.AIR)
                    else f"W punkcie ({col}, {row}, P{fl}) stoi już nadajnik."
                )
                self._set_status(msg)
                return
            parsed = self._read_params()
            if parsed is None:
                return
            params, _ = parsed
            self.transmitters.append(
                Transmitter(x=col, y=row, z=fl, power_dbm=params.default_power_dbm, frequency_mhz=params.frequency_mhz)
            )
            self._set_status(f"Dodano nadajnik AP{len(self.transmitters)} w ({col}, {row}, P{fl}).")
            self._refresh_view()
        elif button == 3:
            before = len(self.transmitters)
            self.transmitters = [
                tx for tx in self.transmitters if not (tx.x == col and tx.y == row and int(getattr(tx, "z", 0)) == fl)
            ]
            if len(self.transmitters) < before:
                self._set_status(f"Usunięto nadajnik z ({col}, {row}, P{fl}).")
                self._refresh_view()

    def _apply_brush_line(self, start: tuple[int, int], end: tuple[int, int]):
        floor_mat = self._active_floor_matrix()
        for r, c in _bresenham_cells(start[0], start[1], end[0], end[1]):
            if self.drag_mode == "brush_select":
                self.selected[r, c] = True
            elif self.drag_mode == "brush_erase":
                self.selected[r, c] = False
                floor_mat[r, c] = MaterialType.AIR
                self.erased_during_drag[r, c] = True
        self._blit_overlay()

    def on_press(self, event):
        cell = self._event_to_cell(event)
        if not cell or event.button not in (1, 3):
            return
        if self.tool_mode.get() == "ap":
            self._handle_ap_click(cell, event.button)
            return
        if self.view_mode != "edit":
            return
        if _is_rect_modifier(event):
            self.drag_mode = "rect_select" if event.button == 1 else "rect_erase"
            self.rect_anchor = self.rect_current = cell
            self._blit_overlay()
        else:
            self.drag_mode = "brush_select" if event.button == 1 else "brush_erase"
            self.last_cell = cell
            self._apply_brush_line(cell, cell)

    def on_motion(self, event):
        if self.drag_mode is None or self.tool_mode.get() != "walls" or self.view_mode != "edit":
            return
        cell = self._event_to_cell(event)
        if cell is None:
            return
        if self.drag_mode in ("rect_select", "rect_erase") and cell != self.rect_current:
            self.rect_current = cell
            self._blit_overlay()
        elif self.drag_mode in ("brush_select", "brush_erase") and cell != self.last_cell and self.last_cell is not None:
            self._apply_brush_line(self.last_cell, cell)
            self.last_cell = cell

    def on_release(self, _event):
        if self.drag_mode is None:
            return
        mode, anchor, current = self.drag_mode, self.rect_anchor, self.rect_current
        self.drag_mode = self.last_cell = self.rect_anchor = self.rect_current = None
        floor_mat = self._active_floor_matrix()

        if mode == "rect_select" and anchor is not None and current is not None:
            r0, r1 = sorted((anchor[0], current[0]))
            c0, c1 = sorted((anchor[1], current[1]))
            self.selected[r0 : r1 + 1, c0 : c1 + 1] = True
            self._set_status(f"Zaznaczono prostokąt ({c0},{r0})–({c1},{r1}) na P{self.current_floor}.")
            self._blit_overlay()
        elif mode == "rect_erase" and anchor is not None and current is not None:
            r0, r1 = sorted((anchor[0], current[0]))
            c0, c1 = sorted((anchor[1], current[1]))
            self.selected[r0 : r1 + 1, c0 : c1 + 1] = False
            floor_mat[r0 : r1 + 1, c0 : c1 + 1] = MaterialType.AIR
            self._invalidate_cache()
            self._set_status(f"Wyczyszczono prostokąt ({c0},{r0})–({c1},{r1}) na P{self.current_floor}.")
            self._refresh_view()
        elif mode == "brush_erase":
            self.erased_during_drag[:] = False
            self._invalidate_cache()
            self._refresh_view()

    def fill_selected(self, material: MaterialType):
        if self.view_mode != "edit":
            self._set_status("Przełącz widok na tryb edycji, aby zmieniać ściany.")
            return
        if not self.selected.any():
            self._set_status("Najpierw zaznacz komórki lewym przyciskiem myszy.")
            return
        floor_mat = self._active_floor_matrix()
        floor_mat[self.selected] = int(material)
        if material != MaterialType.AIR:
            fl = self.current_floor
            self.transmitters = [
                tx for tx in self.transmitters
                if int(getattr(tx, "z", 0)) != fl or floor_mat[tx.y, tx.x] == MaterialType.AIR
            ]
        self.selected[:] = False
        self._invalidate_cache()
        self._set_status(f"Wypełniono zaznaczenie na P{self.current_floor}: {material.name} ({int(material)}).")
        self._refresh_view()

    def clear_selection(self):
        self.selected[:] = False
        self._blit_overlay()

    def clear_all(self):
        self._active_floor_matrix()[:] = MaterialType.AIR
        self.selected[:] = False
        self._invalidate_cache()
        self._set_status(f"Wyczyszczono Piętro {self.current_floor} (wszystkie komórki = 0).")
        self._refresh_view()

    def clear_transmitters(self):
        self.transmitters.clear()
        self.last_sa_result = None
        self._set_status("Usunięto wszystkie nadajniki ze wszystkich pięter.")
        self._refresh_view()

    def apply_params(self):
        parsed = self._read_params()
        if parsed is None:
            return
        params, _ = parsed
        for tx in self.transmitters:
            tx.power_dbm = params.default_power_dbm
            tx.frequency_mhz = params.frequency_mhz
        self._invalidate_cache()
        self._set_status("Zaktualizowano parametry symulacji.")
        self._refresh_view()

    def toggle_view_mode(self):
        self.view_mode = "heatmap" if self.view_mode == "edit" else "edit"
        self.selected[:] = False
        if self.view_mode == "heatmap":
            self.mode_btn.config(text="Wróć do edycji ścian", bg="#ffe082")
        else:
            self.mode_btn.config(text="Pokaż heatmapę (Symulacja)", bg="#a5d6a7")
        self._refresh_view()

    def run_greedy(self):
        parsed = self._read_params()
        if parsed is None:
            return
        params, _ = parsed
        self._set_status("Obliczam optymalne miejsce dla kolejnego AP w całym budynku (Greedy 3D)...")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            (bx, by, bz), red_pct, cov_pct = run_greedy_3d(
                self.engine, self.grid_map, self.transmitters, params, layer_cache=self._get_cache_for(params)
            )
        except ValueError as exc:
            self._set_status(str(exc))
            return
        finally:
            self.root.config(cursor="")

        self.transmitters.append(
            Transmitter(x=bx, y=by, z=bz, power_dbm=params.default_power_dbm, frequency_mhz=params.frequency_mhz)
        )
        self.current_floor = bz
        self._sync_floor_controls()
        self.view_mode = "heatmap"
        self.mode_btn.config(text="Wróć do edycji ścian", bg="#ffe082")
        self._set_status(
            f"Greedy dodał AP w ({bx}, {by}, P{bz}) – pokrycie {cov_pct:.1f}%, "
            f"redukcja martwych stref {red_pct:.1f} pp ({(time.perf_counter() - t0) * 1000:.0f} ms)."
        )
        self._refresh_view()

    def run_sa(self):
        parsed = self._read_params()
        if parsed is None:
            return
        params, n_ap = parsed
        self._set_status(f"Optymalizuję rozmieszczenie {n_ap} AP w 3D (Symulowane Wyżarzanie)...")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            coords_3d, sa_res = run_sa_3d(
                self.engine, self.grid_map, n_ap, params, layer_cache=self._get_cache_for(params)
            )
        except ValueError as exc:
            messagebox.showerror("Błąd optymalizacji", str(exc))
            self._set_status(str(exc))
            return
        finally:
            self.root.config(cursor="")

        self.transmitters = [
            Transmitter(x=x, y=y, z=z, power_dbm=params.default_power_dbm, frequency_mhz=params.frequency_mhz)
            for x, y, z in coords_3d
        ]
        self.last_sa_result = sa_res
        self.view_mode = "heatmap"
        self.mode_btn.config(text="Wróć do edycji ścian", bg="#ffe082")
        dist = ", ".join(f"P{f}:{sum(1 for tx in self.transmitters if tx.z == f)}" for f in range(self._num_floors()))
        self._set_status(
            f"SA rozmieściło {len(self.transmitters)} AP ({dist}) w {(time.perf_counter() - t0) * 1000:.0f} ms "
            f"(pokrycie {sa_res.coverage_pct:.1f}%)."
        )
        self._refresh_view()

    def show_3d_view(self):
        if self.last_result is None:
            self._set_status("Brak wyników symulacji do wizualizacji 3D.")
            return
        rssi_raw = self.last_result.rssi_matrix
        rssi_3d = rssi_raw[np.newaxis, :, :] if rssi_raw.ndim == 2 else rssi_raw
        rows, _ = self._floor_shape()

        win = tk.Toplevel(self.root)
        win.title(f"Podgląd 3D i przekrój pionowy – {self.grid_map.name}")
        w3d = min(1460, self.root.winfo_screenwidth() - 40)
        h3d = min(760, self.root.winfo_screenheight() - 80)
        win.geometry(f"{w3d}x{h3d}")

        ctrl = tk.Frame(win, padx=10, pady=4)
        ctrl.pack(fill=tk.X)
        tk.Label(ctrl, text="Płaszczyzna przekroju pionowego X–Z (wiersz Y):", font=("Arial", 9, "bold")).pack(side=tk.LEFT)

        fig = plt.Figure(figsize=(14.0, 6.6))
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        slice_var = tk.IntVar(value=rows // 2)

        def _redraw(_val=None):
            render_3d_overview_figure(fig, self.grid_map, rssi_3d, self.transmitters, slice_var.get())
            canvas.draw_idle()

        tk.Scale(ctrl, from_=0, to=rows - 1, orient=tk.HORIZONTAL, variable=slice_var, length=260, command=_redraw).pack(
            side=tk.LEFT, padx=10
        )
        tk.Label(ctrl, text="(Lewy wykres 3D można obracać myszką)", fg="#455a64", font=("Arial", 8)).pack(side=tk.RIGHT)
        _redraw()

    def show_convergence_chart(self):
        if self.last_sa_result is None or not self.last_sa_result.history_coverage:
            self._set_status("Najpierw uruchom optymalizację SA, aby zobaczyć wykres zbieżności.")
            return
        sa_res = self.last_sa_result
        iters = list(range(len(sa_res.history_coverage)))

        win = tk.Toplevel(self.root)
        win.title("Wykres zbieżności – Symulowane Wyżarzanie 3D")
        win.geometry("620x480")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.5), sharex=True)
        ax1.plot(iters, sa_res.history_coverage, linewidth=1.8, color="#1b7837")
        ax1.set_title("Zbieżność algorytmu Symulowanego Wyżarzania")
        ax1.set_ylabel("Najlepsze pokrycie [%]")
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2.plot(iters, sa_res.history_scores, linewidth=1.8, color="#1f4e79")
        ax2.set_xlabel("Iteracja")
        ax2.set_ylabel("Funkcja celu (Score)")
        ax2.grid(True, linestyle="--", alpha=0.5)

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

    def _load_map_from_path(self, path: str | Path):
        self.grid_map, self.transmitters = load_map_file(path)
        self.current_floor = 0
        rows, cols = self._floor_shape()
        self.cols_var.set(str(cols))
        self.rows_var.set(str(rows))
        self.cell_size_var.set(str(self.grid_map.cell_size_m))
        self.floor_height_var.set(f"{float(getattr(self.grid_map, 'floor_height_m', DEFAULT_FLOOR_HEIGHT_M)):.1f}")
        self.last_sa_result = None
        self._invalidate_cache()
        self._sync_floor_controls()
        self._configure_axes_for_size(rows, cols)
        self._set_status(f"Wczytano mapę: {self.grid_map.name} ({cols}×{rows}, {floors_word(self._num_floors())})")
        self._refresh_view()

    def load_preset_map(self):
        path = self.preset_maps.get(self.preset_var.get())
        if path is None:
            self._set_status("Brak dostępnych gotowych map w katalogu data/maps.")
            return
        try:
            self._load_map_from_path(path)
        except Exception as exc:
            messagebox.showerror("Błąd odczytu", str(exc))

    def load_map(self):
        path = filedialog.askopenfilename(
            initialdir=str(PRESET_MAPS_DIR) if PRESET_MAPS_DIR.exists() else None,
            filetypes=[("Pliki JSON", "*.json")],
        )
        if path:
            try:
                self._load_map_from_path(path)
            except Exception as exc:
                messagebox.showerror("Błąd odczytu", str(exc))

    def save_map(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Pliki JSON", "*.json")])
        if path:
            try:
                save_map_file(path, self.grid_map, self.transmitters)
                self._set_status(f"Zapisano mapę ({floors_word(self._num_floors())}) do: {path}")
            except Exception as exc:
                messagebox.showerror("Błąd zapisu", str(exc))

    def export_csv(self):
        if self.last_result is None:
            self._set_status("Brak wyników symulacji do eksportu.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("Pliki CSV", "*.csv")])
        if not path:
            return
        parsed = self._read_params()
        params = parsed[0] if parsed is not None else None
        try:
            export_simulation_csv(
                path, self.last_result, self.last_sa_result,
                grid_map=self.grid_map, transmitters=self.transmitters, params=params,
            )
            self._set_status(f"Wyeksportowano wyniki CSV do: {path}")
        except Exception as exc:
            messagebox.showerror("Błąd eksportu", str(exc))

    def _clear_overlays(self):
        for txt in self.wall_texts:
            txt.remove()
        self.wall_texts.clear()
        for art in self.ap_artists:
            art.remove()
        self.ap_artists.clear()

    def _draw_transmitters(self):
        fl = self.current_floor
        for idx, tx in enumerate(self.transmitters, start=1):
            tz = int(getattr(tx, "z", 0))
            ch = f" k.{tx.channel}" if tx.channel is not None else ""
            if tz == fl:
                pt = self.ax.scatter([tx.x], [tx.y], marker="*", s=170, color="#111111", edgecolors="white", linewidths=0.8, zorder=6)
                lbl = self.ax.text(
                    tx.x, tx.y - 0.55, f"AP{idx}{ch}", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="black",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#333", alpha=0.88), zorder=7,
                )
            else:
                pt = self.ax.scatter(
                    [tx.x], [tx.y], marker="^" if tz > fl else "v",
                    s=75, color="#37474f", edgecolors="white", linewidths=0.7, alpha=0.5, zorder=5,
                )
                lbl = self.ax.text(
                    tx.x, tx.y + 0.55, f"AP{idx}(P{tz})", ha="center", va="top",
                    fontsize=6.5, color="#37474f", alpha=0.75,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="#90a4ae", alpha=0.55), zorder=5,
                )
            self.ap_artists.extend([pt, lbl])

    def _update_kpi_panel(self, res: SimulationResult, params: SimulationParams):
        fmt = lambda v: "—" if math.isnan(v) else f"{v:.1f} dBm"

        self.kpi_labels["coverage"].config(text=f"Pokrycie: {res.kpi.coverage_percent:.1f}%")
        self.kpi_labels["dead"].config(text=f"Martwe: {res.kpi.dead_zone_percent:.1f}%")
        self.kpi_labels["avg"].config(text=f"Śr. RSSI: {fmt(res.kpi.avg_rssi_dbm)}")
        self.kpi_labels["min"].config(text=f"Min. RSSI: {fmt(res.kpi.min_rssi_dbm)}")
        self.kpi_labels["aps"].config(text=f"AP łącznie: {res.kpi.transmitter_count}")
        self.kpi_labels["conflicts"].config(text=f"Konflikty: {res.channel_conflicts}")

        fl_aps = sum(1 for tx in self.transmitters if int(getattr(tx, "z", 0)) == self.current_floor)
        fkpi: CoverageKPI = (
            calculate_kpi(self.grid_map, res.rssi_matrix, fl_aps, params, floor=self.current_floor)
            if self.grid_map.matrix.ndim == 3
            else res.kpi
        )
        self.kpi_labels["fl_coverage"].config(text=f"Pokrycie: {fkpi.coverage_percent:.1f}%")
        self.kpi_labels["fl_dead"].config(text=f"Martwe: {fkpi.dead_zone_percent:.1f}%")
        self.kpi_labels["fl_avg"].config(text=f"Śr. RSSI: {fmt(fkpi.avg_rssi_dbm)}")
        self.kpi_labels["fl_min"].config(text=f"Min. RSSI: {fmt(fkpi.min_rssi_dbm)}")
        self.kpi_labels["fl_aps"].config(text=f"AP piętra: {fl_aps}")

    def _refresh_view(self):
        self._clear_overlays()
        rows, cols = self._floor_shape()
        num_floors = self._num_floors()
        floor_mat = self._active_floor_matrix()
        floor_tag = f"Piętro {self.current_floor}/{num_floors - 1}" if num_floors > 1 else "Parter"

        parsed = self._read_params()
        if parsed is not None:
            params, _ = parsed
            self.last_result = self.engine.simulate(self.grid_map, self.transmitters, params)
            self._update_kpi_panel(self.last_result, params)

        if self.view_mode == "edit":
            self.ax.set_title(f"{self.grid_map.name} ({cols}×{rows}, {floor_tag}) – Edycja ścian")
            self.im_walls.set_data(floor_mat)
            self.im_walls.set_visible(True)
            self.im_heat.set_visible(False)
            self.cbar.ax.set_visible(False)
        else:
            self.ax.set_title(f"{self.grid_map.name} ({cols}×{rows}, {floor_tag}) – Heatmapa RSSI [dBm]")
            self.im_walls.set_visible(False)
            if self.last_result is not None:
                rssi_floor = (
                    self.last_result.rssi_matrix[self.current_floor]
                    if self.last_result.rssi_matrix.ndim == 3
                    else self.last_result.rssi_matrix
                )
                self.im_heat.set_data(rssi_floor)
            self.im_heat.set_visible(True)
            self.cbar.ax.set_visible(True)

            font_sz = max(5, min(9, int(180 / max(rows, cols))))
            wall_rows, wall_cols = np.where(floor_mat > 0)
            for r, c in zip(wall_rows, wall_cols):
                txt = self.ax.text(
                    c, r, str(floor_mat[r, c]), ha="center", va="center",
                    color="black", fontsize=font_sz, fontweight="bold", zorder=4,
                )
                self.wall_texts.append(txt)

        self._draw_transmitters()
        self.sel_rgba[:] = (0.0, 0.0, 0.0, 0.0)
        self.sel_rgba[self.selected] = (0.1, 0.45, 1.0, 0.45)
        self.im_sel.set_data(self.sel_rgba)
        self.canvas.draw()


def main():
    root = tk.Tk()
    WifiSimulatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
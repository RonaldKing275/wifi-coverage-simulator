import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.model.contracts import (
    AggregationMode,
    FrequencyBand,
    GRID_SIZE,
    GridMap,
    MaterialType,
    SimulationParams,
    SimulationResult,
    Transmitter,
)
from src.gui.mocks import (
    mock_export_csv,
    mock_greedy_suggest,
    mock_load_map,
    mock_save_map,
    mock_simulate,
    mock_simulated_annealing,
)

MATERIAL_CMAP = ListedColormap(["#f5f5f5", "#81d4fa", "#d87a4a", "#455a64"])
SIGNAL_BOUNDS = [-120, -85, -75, -65, -55, 0]
SIGNAL_CMAP = ListedColormap(["#d73027", "#fc8d59", "#fee08b", "#7fbf7b", "#1b7837"])
SIGNAL_NORM = BoundaryNorm(SIGNAL_BOUNDS, SIGNAL_CMAP.N)

MIN_GRID = 6
MAX_GRID = 60


def _bresenham_cells(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    cells = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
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
    if state & (0x0001 | 0x0004):  # Shift lub Ctrl w Tkinter
        return True
    key = (getattr(event, "key", None) or "").lower()
    return "shift" in key or "control" in key or "ctrl" in key


class WifiSimulatorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Symulator Propagacji Wi-Fi (Indoor)")
        self.root.geometry("1200x770")
        self.root.minsize(1000, 680)

        self.grid_map = GridMap(matrix=np.zeros((GRID_SIZE, GRID_SIZE), dtype=int))
        self.transmitters: list[Transmitter] = []
        self.selected = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.erased_during_drag = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)

        self.view_mode = "edit"  # "edit" | "heatmap"
        self.tool_mode = tk.StringVar(value="walls")  # "walls" | "ap"
        self.cols_var = tk.StringVar(value=str(GRID_SIZE))
        self.rows_var = tk.StringVar(value=str(GRID_SIZE))
        self.band_var = tk.StringVar(value="2.4 GHz")
        self.agg_var = tk.StringVar(value="MAX")
        self.cell_size_var = tk.StringVar(value="0.5")
        self.ptx_var = tk.StringVar(value="20.0")
        self.cov_thr_var = tk.StringVar(value="-75.0")
        self.dead_thr_var = tk.StringVar(value="-85.0")
        self.n_ap_var = tk.StringVar(value="3")

        self.drag_mode: str | None = None  # "brush_select" | "brush_erase" | "rect_select" | "rect_erase"
        self.last_cell: tuple[int, int] | None = None
        self.rect_anchor: tuple[int, int] | None = None
        self.rect_current: tuple[int, int] | None = None

        self._bg = None
        self.wall_texts = []
        self.ap_artists = []
        self.last_result: SimulationResult | None = None
        self.last_history: list[float] = []

        self._build_ui()
        self._configure_axes_for_size(GRID_SIZE, GRID_SIZE)
        self._refresh_view()

    def _build_ui(self):
        left = tk.Frame(self.root, padx=10, pady=6, width=295)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        # 1. Narzędzie myszy
        tool_box = tk.LabelFrame(left, text="Narzędzie myszy", padx=6, pady=3)
        tool_box.pack(fill=tk.X, pady=(0, 5))
        tk.Radiobutton(
            tool_box, text="Edycja ścian (LPM zaznacz, PPM czyść)",
            variable=self.tool_mode, value="walls", command=self._on_tool_change,
        ).pack(anchor="w")
        tk.Radiobutton(
            tool_box, text="Nadajniki AP (LPM dodaj, PPM usuń)",
            variable=self.tool_mode, value="ap", command=self._on_tool_change,
        ).pack(anchor="w")
        tk.Label(
            tool_box, text="Shift/Ctrl + LPM lub PPM: prostokąt",
            fg="#455a64", font=("Arial", 8),
        ).pack(anchor="w", padx=(20, 0))

        # 2. Wypełnianie materiałami 0-3
        mat_box = tk.LabelFrame(left, text="Wypełnij zaznaczenie (0–3)", padx=6, pady=4)
        mat_box.pack(fill=tk.X, pady=(0, 5))
        materials = [
            ("Powietrze (0)", MaterialType.AIR, "#e0e0e0", 0, 0),
            ("Szkło/G-K (1)", MaterialType.GLASS, "#81d4fa", 0, 1),
            ("Drewno/Cegła (2)", MaterialType.BRICK, "#d87a4a", 1, 0),
            ("Beton/Żelbet (3)", MaterialType.CONCRETE, "#90a4ae", 1, 1),
        ]
        for label, mat, color, r, c in materials:
            tk.Button(
                mat_box, text=label, bg=color, width=15,
                command=lambda m=mat: self.fill_selected(m),
            ).grid(row=r, column=c, padx=2, pady=2, sticky="ew")

        tk.Button(mat_box, text="Odznacz", command=self.clear_selection).grid(
            row=2, column=0, padx=2, pady=(3, 1), sticky="ew"
        )
        tk.Button(mat_box, text="Wyczyść mapę (0)", bg="#ef9a9a", command=self.clear_all).grid(
            row=2, column=1, padx=2, pady=(3, 1), sticky="ew"
        )
        mat_box.columnconfigure(0, weight=1)
        mat_box.columnconfigure(1, weight=1)

        # 3. Rozmiar siatki
        size_box = tk.LabelFrame(left, text=f"Rozmiar siatki ({MIN_GRID}–{MAX_GRID})", padx=6, pady=4)
        size_box.pack(fill=tk.X, pady=(0, 5))
        tk.Label(size_box, text="X:").pack(side=tk.LEFT)
        tk.Entry(size_box, textvariable=self.cols_var, width=5).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(size_box, text="Y:").pack(side=tk.LEFT)
        tk.Entry(size_box, textvariable=self.rows_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        tk.Button(size_box, text="Zmień rozmiar", command=self.resize_grid).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 4. Parametry symulacji
        param_box = tk.LabelFrame(left, text="Parametry symulacji", padx=6, pady=4)
        param_box.pack(fill=tk.X, pady=(0, 5))

        rows = [
            ("Pasmo:", ttk.Combobox(param_box, textvariable=self.band_var, values=["2.4 GHz", "5 GHz"], state="readonly", width=11)),
            ("Agregacja:", ttk.Combobox(param_box, textvariable=self.agg_var, values=["MAX", "SUM"], state="readonly", width=11)),
            ("Skala kratki [m]:", tk.Entry(param_box, textvariable=self.cell_size_var, width=13)),
            ("Moc Ptx [dBm]:", tk.Entry(param_box, textvariable=self.ptx_var, width=13)),
            ("Próg pokrycia [dBm]:", tk.Entry(param_box, textvariable=self.cov_thr_var, width=13)),
            ("Martwa strefa [dBm]:", tk.Entry(param_box, textvariable=self.dead_thr_var, width=13)),
            ("Liczba AP (SA):", tk.Entry(param_box, textvariable=self.n_ap_var, width=13)),
        ]
        for idx, (lbl, widget) in enumerate(rows):
            tk.Label(param_box, text=lbl, anchor="w").grid(row=idx, column=0, sticky="w", pady=1)
            widget.grid(row=idx, column=1, sticky="e", pady=1)
        param_box.columnconfigure(0, weight=1)

        tk.Button(param_box, text="Zastosuj parametry", command=self.apply_params).grid(
            row=len(rows), column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )

        # 5. Widok i optymalizacja
        act_box = tk.LabelFrame(left, text="Symulacja i optymalizacja", padx=6, pady=4)
        act_box.pack(fill=tk.X, pady=(0, 5))

        self.mode_btn = tk.Button(
            act_box, text="Pokaż heatmapę (Symulacja)", bg="#a5d6a7", command=self.toggle_view_mode
        )
        self.mode_btn.pack(fill=tk.X, pady=1)
        tk.Button(
            act_box, text="Zaproponuj kolejny AP (Greedy)", bg="#bbdefb", command=self.run_greedy
        ).pack(fill=tk.X, pady=1)
        tk.Button(
            act_box, text="Optymalizuj N AP (SA)", bg="#ce93d8", command=self.run_sa
        ).pack(fill=tk.X, pady=1)
        tk.Button(
            act_box, text="Wykres zbieżności SA", command=self.show_convergence_chart
        ).pack(fill=tk.X, pady=1)
        tk.Button(
            act_box, text="Usuń wszystkie AP", command=self.clear_transmitters
        ).pack(fill=tk.X, pady=1)

        # 6. Pliki JSON / CSV
        io_box = tk.LabelFrame(left, text="Pliki", padx=6, pady=4)
        io_box.pack(fill=tk.X)
        tk.Button(io_box, text="Wczytaj", command=self.load_map).grid(row=0, column=0, padx=2, sticky="ew")
        tk.Button(io_box, text="Zapisz", command=self.save_map).grid(row=0, column=1, padx=2, sticky="ew")
        tk.Button(io_box, text="CSV", command=self.export_csv).grid(row=0, column=2, padx=2, sticky="ew")
        for col in range(3):
            io_box.columnconfigure(col, weight=1)

        # Prawa strona: plansza + pasek KPI + status
        right = tk.Frame(self.root, padx=8, pady=6)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(7.0, 6.0))
        self.im_walls = self.ax.imshow(
            self.grid_map.matrix, cmap=MATERIAL_CMAP, vmin=0, vmax=3, interpolation="nearest"
        )
        self.im_heat = self.ax.imshow(
            np.full((GRID_SIZE, GRID_SIZE), -120.0),
            cmap=SIGNAL_CMAP, norm=SIGNAL_NORM, interpolation="nearest", visible=False,
        )
        self.sel_rgba = np.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=float)
        self.im_sel = self.ax.imshow(self.sel_rgba, interpolation="nearest", animated=True)

        self.ax.grid(which="minor", color="#333333", linestyle="-", linewidth=0.4)
        self.ax.tick_params(which="minor", size=0)

        self.cbar = self.fig.colorbar(
            self.im_heat, ax=self.ax, fraction=0.046, pad=0.04,
            boundaries=SIGNAL_BOUNDS, ticks=[-85, -75, -65, -55],
        )
        self.cbar.set_label("RSSI [dBm]")
        self.cbar.ax.set_visible(False)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)

        # Panel KPI na żywo
        kpi_frame = tk.LabelFrame(right, text="Wskaźniki jakości (KPI)", padx=8, pady=4)
        kpi_frame.pack(fill=tk.X, pady=(6, 2))
        self.kpi_labels: dict[str, tk.Label] = {}
        kpi_defs = [
            ("coverage", "Pokrycie: —"),
            ("dead", "Martwe strefy: —"),
            ("avg", "Śr. RSSI: —"),
            ("min", "Min. RSSI: —"),
            ("aps", "Nadajniki: 0"),
            ("conflicts", "Konflikty kanałów: 0"),
        ]
        for idx, (key, text) in enumerate(kpi_defs):
            lbl = tk.Label(kpi_frame, text=text, font=("Arial", 9, "bold"), anchor="w")
            lbl.grid(row=idx // 3, column=idx % 3, sticky="w", padx=10, pady=2)
            self.kpi_labels[key] = lbl
        for col in range(3):
            kpi_frame.columnconfigure(col, weight=1)

        self.status_var = tk.StringVar(
            value="Gotowe. LPM zaznacza, Shift/Ctrl+LPM zaznacza prostokąt, PPM czyści."
        )
        tk.Label(right, textvariable=self.status_var, anchor="w", fg="#37474f").pack(fill=tk.X, pady=(2, 0))

    def _set_status(self, msg: str):
        self.status_var.set(msg)

    def _configure_axes_for_size(self, rows: int, cols: int):
        extent = (-0.5, cols - 0.5, rows - 0.5, -0.5)
        self.selected = np.zeros((rows, cols), dtype=bool)
        self.erased_during_drag = np.zeros((rows, cols), dtype=bool)
        self.sel_rgba = np.zeros((rows, cols, 4), dtype=float)

        self.im_walls.set_data(self.grid_map.matrix)
        self.im_walls.set_extent(extent)
        self.im_heat.set_data(np.full((rows, cols), -120.0))
        self.im_heat.set_extent(extent)
        self.im_sel.set_data(self.sel_rgba)
        self.im_sel.set_extent(extent)

        self.ax.set_xlim(-0.5, cols - 0.5)
        self.ax.set_ylim(rows - 0.5, -0.5)
        self.ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)

        step_x = max(1, cols // 8)
        step_y = max(1, rows // 8)
        self.ax.set_xticks(range(0, cols, step_x))
        self.ax.set_yticks(range(0, rows, step_y))

    def resize_grid(self):
        try:
            new_cols = int(self.cols_var.get())
            new_rows = int(self.rows_var.get())
            if not (MIN_GRID <= new_cols <= MAX_GRID and MIN_GRID <= new_rows <= MAX_GRID):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Błędny rozmiar",
                f"Podaj liczby całkowite X i Y z zakresu od {MIN_GRID} do {MAX_GRID}.",
            )
            return

        old_rows, old_cols = self.grid_map.matrix.shape
        new_matrix = np.zeros((new_rows, new_cols), dtype=int)
        copy_r = min(old_rows, new_rows)
        copy_c = min(old_cols, new_cols)
        new_matrix[:copy_r, :copy_c] = self.grid_map.matrix[:copy_r, :copy_c]

        self.grid_map.matrix = new_matrix
        self.transmitters = [
            tx
            for tx in self.transmitters
            if 0 <= tx.x < new_cols and 0 <= tx.y < new_rows and new_matrix[tx.y, tx.x] == MaterialType.AIR
        ]
        self.last_history.clear()
        self._configure_axes_for_size(new_rows, new_cols)
        self._set_status(f"Zmieniono rozmiar siatki na {new_cols}×{new_rows}.")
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
            if self.drag_mode == "rect_select":
                self.sel_rgba[r0 : r1 + 1, c0 : c1 + 1] = (0.1, 0.45, 1.0, 0.55)
            elif self.drag_mode == "rect_erase":
                self.sel_rgba[r0 : r1 + 1, c0 : c1 + 1] = (0.9, 0.2, 0.2, 0.45)

        self.im_sel.set_data(self.sel_rgba)
        if self._bg is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        self.ax.draw_artist(self.im_sel)
        self.canvas.blit(self.ax.bbox)

    def _read_params(self) -> tuple[SimulationParams, int] | None:
        try:
            cell_size = float(self.cell_size_var.get().replace(",", "."))
            ptx = float(self.ptx_var.get().replace(",", "."))
            cov_thr = float(self.cov_thr_var.get().replace(",", "."))
            dead_thr = float(self.dead_thr_var.get().replace(",", "."))
            n_ap = int(self.n_ap_var.get())
            if cell_size <= 0 or not (-10 <= ptx <= 40) or not (1 <= n_ap <= 20):
                raise ValueError
            if dead_thr > cov_thr:
                raise ValueError("Próg martwej strefy nie może być wyższy niż próg pokrycia.")
        except ValueError as exc:
            messagebox.showerror(
                "Błędne parametry",
                str(exc) if str(exc) else "Sprawdź poprawność liczb (skala > 0, Ptx w [-10, 40], N w [1, 20]).",
            )
            return None

        self.grid_map.cell_size_m = cell_size
        params = SimulationParams(
            frequency_mhz=FrequencyBand.GHZ_2_4 if self.band_var.get() == "2.4 GHz" else FrequencyBand.GHZ_5,
            default_power_dbm=ptx,
            coverage_threshold_dbm=cov_thr,
            dead_zone_threshold_dbm=dead_thr,
            aggregation_mode=AggregationMode.MAX if self.agg_var.get() == "MAX" else AggregationMode.SUM,
        )
        return params, n_ap

    def _on_tool_change(self):
        if self.tool_mode.get() == "walls" and self.view_mode != "edit":
            self.view_mode = "edit"
            self.mode_btn.config(text="Pokaż heatmapę (Symulacja)", bg="#a5d6a7")
            self._refresh_view()

    def _event_to_cell(self, event) -> tuple[int, int] | None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return None
        rows, cols = self.grid_map.matrix.shape
        col = int(np.floor(event.xdata + 0.5))
        row = int(np.floor(event.ydata + 0.5))
        if 0 <= row < rows and 0 <= col < cols:
            return row, col
        return None

    def _handle_ap_click(self, cell: tuple[int, int], button: int):
        row, col = cell
        if button == 1:
            if self.grid_map.matrix[row, col] != MaterialType.AIR:
                self._set_status(f"Blokada: na ścianie ({col}, {row}) nie można postawić nadajnika.")
                return
            if any(tx.x == col and tx.y == row for tx in self.transmitters):
                self._set_status(f"W punkcie ({col}, {row}) stoi już nadajnik.")
                return
            parsed = self._read_params()
            if parsed is None:
                return
            params, _ = parsed
            self.transmitters.append(
                Transmitter(x=col, y=row, power_dbm=params.default_power_dbm, frequency_mhz=params.frequency_mhz)
            )
            self._set_status(f"Dodano nadajnik AP{len(self.transmitters)} w ({col}, {row}).")
            self._refresh_view()
        elif button == 3:
            before = len(self.transmitters)
            self.transmitters = [tx for tx in self.transmitters if not (tx.x == col and tx.y == row)]
            if len(self.transmitters) < before:
                self._set_status(f"Usunięto nadajnik z ({col}, {row}).")
                self._refresh_view()

    def _apply_brush_line(self, start: tuple[int, int], end: tuple[int, int]):
        cells = _bresenham_cells(start[0], start[1], end[0], end[1])
        if self.drag_mode == "brush_select":
            for r, c in cells:
                self.selected[r, c] = True
        elif self.drag_mode == "brush_erase":
            for r, c in cells:
                self.selected[r, c] = False
                self.grid_map.matrix[r, c] = MaterialType.AIR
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
            self.rect_anchor = cell
            self.rect_current = cell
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

        if self.drag_mode in ("rect_select", "rect_erase"):
            if cell != self.rect_current:
                self.rect_current = cell
                self._blit_overlay()
        elif self.drag_mode in ("brush_select", "brush_erase"):
            if cell != self.last_cell and self.last_cell is not None:
                self._apply_brush_line(self.last_cell, cell)
                self.last_cell = cell

    def on_release(self, _event):
        if self.drag_mode is None:
            return

        mode = self.drag_mode
        anchor = self.rect_anchor
        current = self.rect_current

        self.drag_mode = None
        self.last_cell = None
        self.rect_anchor = None
        self.rect_current = None

        if mode == "rect_select" and anchor is not None and current is not None:
            r0, r1 = sorted((anchor[0], current[0]))
            c0, c1 = sorted((anchor[1], current[1]))
            self.selected[r0 : r1 + 1, c0 : c1 + 1] = True
            self._set_status(f"Zaznaczono prostokąt ({c0},{r0})–({c1},{r1}).")
            self._blit_overlay()
        elif mode == "rect_erase" and anchor is not None and current is not None:
            r0, r1 = sorted((anchor[0], current[0]))
            c0, c1 = sorted((anchor[1], current[1]))
            self.selected[r0 : r1 + 1, c0 : c1 + 1] = False
            self.grid_map.matrix[r0 : r1 + 1, c0 : c1 + 1] = MaterialType.AIR
            self._set_status(f"Wyczyszczono prostokąt ({c0},{r0})–({c1},{r1}).")
            self._refresh_view()
        elif mode == "brush_erase":
            self.erased_during_drag[:] = False
            self._refresh_view()

    def fill_selected(self, material: MaterialType):
        if self.view_mode != "edit":
            self._set_status("Przełącz widok na tryb edycji, aby zmieniać ściany.")
            return
        if not self.selected.any():
            self._set_status("Najpierw zaznacz komórki lewym przyciskiem myszy.")
            return
        self.grid_map.matrix[self.selected] = int(material)
        if material != MaterialType.AIR:
            self.transmitters = [
                tx for tx in self.transmitters if self.grid_map.matrix[tx.y, tx.x] == MaterialType.AIR
            ]
        self.selected[:] = False
        self._set_status(f"Wypełniono zaznaczenie materiałem: {material.name} ({int(material)}).")
        self._refresh_view()

    def clear_selection(self):
        self.selected[:] = False
        self._blit_overlay()

    def clear_all(self):
        self.grid_map.matrix[:] = MaterialType.AIR
        self.selected[:] = False
        self._set_status("Wyczyszczono całą mapę (wszystkie komórki = 0).")
        self._refresh_view()

    def clear_transmitters(self):
        self.transmitters.clear()
        self.last_history.clear()
        self._set_status("Usunięto wszystkie nadajniki.")
        self._refresh_view()

    def apply_params(self):
        parsed = self._read_params()
        if parsed is None:
            return
        params, _ = parsed
        for tx in self.transmitters:
            tx.power_dbm = params.default_power_dbm
            tx.frequency_mhz = params.frequency_mhz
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
        suggested = mock_greedy_suggest(self.grid_map, self.transmitters, params)
        if suggested is None:
            self._set_status("Brak wolnych komórek na nowy nadajnik.")
            return
        self.transmitters.append(suggested)
        self.view_mode = "heatmap"
        self.mode_btn.config(text="Wróć do edycji ścian", bg="#ffe082")
        self._set_status(f"Greedy dodał nadajnik w ({suggested.x}, {suggested.y}).")
        self._refresh_view()

    def run_sa(self):
        parsed = self._read_params()
        if parsed is None:
            return
        params, n_ap = parsed
        opt = mock_simulated_annealing(self.grid_map, n_ap, params)
        self.transmitters = opt.transmitters
        self.last_history = opt.history
        self.view_mode = "heatmap"
        self.mode_btn.config(text="Wróć do edycji ścian", bg="#ffe082")
        self._set_status(f"SA rozmieściło {len(self.transmitters)} AP w {opt.elapsed_ms:.1f} ms.")
        self._refresh_view()

    def show_convergence_chart(self):
        if not self.last_history:
            self._set_status("Najpierw uruchom optymalizację SA, aby zobaczyć wykres zbieżności.")
            return
        win = tk.Toplevel(self.root)
        win.title("Wykres zbieżności – Symulowane Wyżarzanie")
        win.geometry("560x400")
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.plot(range(1, len(self.last_history) + 1), self.last_history, marker="o", linewidth=1.8, color="#1f4e79")
        ax.set_title("Zbieżność algorytmu optymalizacji")
        ax.set_xlabel("Iteracja")
        ax.set_ylabel("Pokrycie [%]")
        ax.grid(True, linestyle="--", alpha=0.5)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

    def load_map(self):
        path = filedialog.askopenfilename(filetypes=[("Pliki JSON", "*.json")])
        if not path:
            return
        try:
            self.grid_map, self.transmitters = mock_load_map(path)
            rows, cols = self.grid_map.matrix.shape
            self.cols_var.set(str(cols))
            self.rows_var.set(str(rows))
            self.cell_size_var.set(str(self.grid_map.cell_size_m))
            self._configure_axes_for_size(rows, cols)
            self._set_status(f"Wczytano mapę: {self.grid_map.name} ({cols}×{rows})")
            self._refresh_view()
        except Exception as exc:
            messagebox.showerror("Błąd odczytu", str(exc))

    def save_map(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Pliki JSON", "*.json")])
        if not path:
            return
        try:
            mock_save_map(path, self.grid_map, self.transmitters)
            self._set_status(f"Zapisano mapę do: {path}")
        except Exception as exc:
            messagebox.showerror("Błąd zapisu", str(exc))

    def export_csv(self):
        if self.last_result is None:
            self._set_status("Brak wyników symulacji do eksportu.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("Pliki CSV", "*.csv")])
        if not path:
            return
        try:
            mock_export_csv(path, self.last_result, self.last_history)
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
        for idx, tx in enumerate(self.transmitters, start=1):
            pt = self.ax.scatter(
                [tx.x], [tx.y], marker="*", s=160, color="#111111", edgecolors="white", linewidths=0.8, zorder=5
            )
            ch = f" k.{tx.channel}" if tx.channel is not None else ""
            lbl = self.ax.text(
                tx.x, tx.y - 0.55, f"AP{idx}{ch}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#333", alpha=0.85),
                zorder=6,
            )
            self.ap_artists.extend([pt, lbl])

    def _update_kpi_panel(self, res: SimulationResult):
        self.kpi_labels["coverage"].config(text=f"Pokrycie: {res.kpi.coverage_percent:.1f}%")
        self.kpi_labels["dead"].config(text=f"Martwe strefy: {res.kpi.dead_zone_percent:.1f}%")
        self.kpi_labels["avg"].config(text=f"Śr. RSSI: {res.kpi.avg_rssi_dbm:.1f} dBm")
        self.kpi_labels["min"].config(text=f"Min. RSSI: {res.kpi.min_rssi_dbm:.1f} dBm")
        self.kpi_labels["aps"].config(text=f"Nadajniki: {res.kpi.transmitter_count}")
        self.kpi_labels["conflicts"].config(text=f"Konflikty kanałów: {res.channel_conflicts}")

    def _refresh_view(self):
        self._clear_overlays()
        rows, cols = self.grid_map.matrix.shape
        parsed = self._read_params()
        if parsed is not None:
            params, _ = parsed
            self.last_result = mock_simulate(self.grid_map, self.transmitters, params)
            self._update_kpi_panel(self.last_result)

        if self.view_mode == "edit":
            self.ax.set_title(f"{self.grid_map.name} ({cols}×{rows}) – Edycja ścian")
            self.im_walls.set_data(self.grid_map.matrix)
            self.im_walls.set_visible(True)
            self.im_heat.set_visible(False)
            self.cbar.ax.set_visible(False)
        else:
            self.ax.set_title(f"{self.grid_map.name} ({cols}×{rows}) – Heatmapa RSSI [dBm]")
            self.im_walls.set_visible(False)
            if self.last_result is not None:
                self.im_heat.set_data(self.last_result.rssi_matrix)
            self.im_heat.set_visible(True)
            self.cbar.ax.set_visible(True)

            font_sz = max(5, min(9, int(180 / max(rows, cols))))
            wall_rows, wall_cols = np.where(self.grid_map.matrix > 0)
            for r, c in zip(wall_rows, wall_cols):
                txt = self.ax.text(
                    c, r, str(self.grid_map.matrix[r, c]),
                    ha="center", va="center", color="black", fontsize=font_sz, fontweight="bold", zorder=4,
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
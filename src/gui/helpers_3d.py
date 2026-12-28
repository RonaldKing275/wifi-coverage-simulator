import csv
import inspect
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - rejestruje projekcję 3D

from src.model import (
    AggregationMode,
    DEFAULT_FLOOR_HEIGHT_M,
    FrequencyBand,
    GridMap,
    MAX_FLOORS,
    MAX_GRID_SIZE,
    MAX_POWER_DBM,
    MIN_FLOORS,
    MIN_GRID_SIZE,
    MIN_POWER_DBM,
    MapRepository,
    MapValidationError,
    MaterialType,
    SimulationParams,
    SimulationResult,
    Transmitter,
    can_place_transmitter,
)
from src.propagation import MultiWallEngine, calculate_kpi
from src.optimization import (
    GreedyOptimizer,
    SAResult,
    SimulatedAnnealingOptimizer,
)

MATERIAL_CMAP = ListedColormap(["#f5f5f5", "#81d4fa", "#d87a4a", "#455a64"])
SIGNAL_BOUNDS = [-120, -85, -75, -65, -55, 0]
SIGNAL_CMAP = ListedColormap(["#d73027", "#fc8d59", "#fee08b", "#7fbf7b", "#1b7837"])
SIGNAL_NORM = BoundaryNorm(SIGNAL_BOUNDS, SIGNAL_CMAP.N)


def floors_word(n: int) -> str:
    if n == 1:
        return "1 piętro"
    if 2 <= n <= 4:
        return f"{n} piętra"
    return f"{n} pięter"


def get_matrix_3d(grid_map: GridMap) -> np.ndarray:
    """Zwraca widok 3D o kształcie (F, H, W) dla mapy 2D lub 3D."""
    if grid_map.matrix.ndim == 2:
        return grid_map.matrix[np.newaxis, :, :]
    return grid_map.matrix


def can_place_transmitter_3d(
    grid_map: GridMap,
    x: int,
    y: int,
    transmitters: list[Transmitter] | None = None,
    z: int = 0,
) -> bool:
    """Waliduje możliwość postawienia nadajnika w (x, y, z) dla map 2D oraz 3D."""
    if grid_map.matrix.ndim == 2 and z == 0:
        return can_place_transmitter(grid_map, x, y, transmitters)

    sig = inspect.signature(can_place_transmitter)
    if "z" in sig.parameters:
        return can_place_transmitter(grid_map, x, y, transmitters, z=z)

    mat3d = get_matrix_3d(grid_map)
    num_floors, rows, cols = mat3d.shape
    if not (0 <= z < num_floors and 0 <= y < rows and 0 <= x < cols):
        return False
    if int(mat3d[z, y, x]) != int(MaterialType.AIR):
        return False
    if transmitters is not None:
        for tx in transmitters:
            if tx.x == x and tx.y == y and int(getattr(tx, "z", 0)) == z:
                return False
    return True


def parse_simulation_params(
    cell_size_raw: str,
    ptx_raw: str,
    cov_thr_raw: str,
    dead_thr_raw: str,
    n_ap_raw: str,
    band_raw: str,
    agg_raw: str,
    floor_height_raw: str = str(DEFAULT_FLOOR_HEIGHT_M),
) -> tuple[float, float, SimulationParams, int]:
    cell_size = float(cell_size_raw.replace(",", "."))
    floor_height = float(floor_height_raw.replace(",", "."))
    ptx = float(ptx_raw.replace(",", "."))
    cov_thr = float(cov_thr_raw.replace(",", "."))
    dead_thr = float(dead_thr_raw.replace(",", "."))
    n_ap = int(n_ap_raw)

    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Skala kratki musi być liczbą większą od zera.")
    if not math.isfinite(floor_height) or floor_height <= 0:
        raise ValueError("Wysokość kondygnacji musi być liczbą większą od zera.")
    if not math.isfinite(ptx) or not (MIN_POWER_DBM <= ptx <= MAX_POWER_DBM):
        raise ValueError(f"Moc Ptx musi mieścić się w zakresie [{MIN_POWER_DBM}, {MAX_POWER_DBM}] dBm.")
    if not (math.isfinite(cov_thr) and math.isfinite(dead_thr)):
        raise ValueError("Progi RSSI muszą być skończonymi liczbami.")
    if dead_thr > cov_thr:
        raise ValueError("Próg martwej strefy nie może być wyższy niż próg pokrycia.")
    if not (1 <= n_ap <= 20):
        raise ValueError("Liczba nadajników N musi mieścić się w zakresie od 1 do 20.")

    params = SimulationParams(
        frequency_mhz=FrequencyBand.GHZ_2_4 if band_raw == "2.4 GHz" else FrequencyBand.GHZ_5,
        default_power_dbm=ptx,
        coverage_threshold_dbm=cov_thr,
        dead_zone_threshold_dbm=dead_thr,
        aggregation_mode=AggregationMode.MAX if agg_raw == "MAX" else AggregationMode.SUM,
    )
    return cell_size, floor_height, params, n_ap


def save_map_file(path: str | Path, grid_map: GridMap, transmitters: list[Transmitter]) -> Path:
    """Zapisuje mapę 2D lub 3D w formacie JSON (deleguje do MapRepository, z fallbackiem 3D)."""
    try:
        return MapRepository.save(path, grid_map, transmitters)
    except MapValidationError:
        if grid_map.matrix.ndim != 3:
            raise

    mat3d = grid_map.matrix
    num_floors, rows, cols = mat3d.shape
    if not (MIN_FLOORS <= num_floors <= MAX_FLOORS):
        raise MapValidationError(f"Liczba pięter musi mieścić się w zakresie {MIN_FLOORS}-{MAX_FLOORS}.")
    if not (MIN_GRID_SIZE <= rows <= MAX_GRID_SIZE and MIN_GRID_SIZE <= cols <= MAX_GRID_SIZE):
        raise MapValidationError(f"Rozmiar piętra musi mieścić się w zakresie {MIN_GRID_SIZE}-{MAX_GRID_SIZE}.")

    serialized_tx = []
    for tx in transmitters:
        entry = {
            "x": int(tx.x),
            "y": int(tx.y),
            "z": int(getattr(tx, "z", 0)),
            "power_dbm": float(tx.power_dbm),
            "frequency_mhz": int(tx.frequency_mhz),
        }
        if tx.channel is not None:
            entry["channel"] = int(tx.channel)
        serialized_tx.append(entry)

    payload: dict = {
        "name": grid_map.name,
        "cell_size_m": float(grid_map.cell_size_m),
        "floor_height_m": float(getattr(grid_map, "floor_height_m", DEFAULT_FLOOR_HEIGHT_M)),
        "floor_material": int(getattr(grid_map, "floor_material", MaterialType.CONCRETE)),
        "matrix": mat3d.astype(int).tolist(),
        "transmitters": serialized_tx,
    }
    if grid_map.floor_materials is not None:
        payload["floor_materials"] = [int(m) for m in grid_map.floor_materials]

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_map_file(path: str | Path) -> tuple[GridMap, list[Transmitter]]:
    """Wczytuje mapę 2D lub 3D z pliku JSON (deleguje do MapRepository, z fallbackiem 3D)."""
    try:
        return MapRepository.load(path)
    except MapValidationError:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        arr = np.array(data.get("matrix"), dtype=int)
        if arr.ndim != 3:
            raise

    num_floors, rows, cols = arr.shape
    if not (MIN_FLOORS <= num_floors <= MAX_FLOORS):
        raise MapValidationError(f"Liczba pięter musi mieścić się w zakresie {MIN_FLOORS}-{MAX_FLOORS}.")
    if not (MIN_GRID_SIZE <= rows <= MAX_GRID_SIZE and MIN_GRID_SIZE <= cols <= MAX_GRID_SIZE):
        raise MapValidationError(f"Rozmiar piętra musi mieścić się w zakresie {MIN_GRID_SIZE}-{MAX_GRID_SIZE}.")

    raw_fmat = data.get("floor_material", int(MaterialType.CONCRETE))
    raw_fmats = data.get("floor_materials")
    floor_materials = [MaterialType(int(m)) for m in raw_fmats] if raw_fmats is not None else None

    grid_map = GridMap(
        matrix=arr,
        cell_size_m=float(data.get("cell_size_m", 0.5)),
        name=str(data.get("name", Path(path).stem)),
        floor_height_m=float(data.get("floor_height_m", DEFAULT_FLOOR_HEIGHT_M)),
        floor_material=MaterialType(int(raw_fmat)),
        floor_materials=floor_materials,
    )

    transmitters: list[Transmitter] = []
    for item in data.get("transmitters", []):
        tx = Transmitter(
            x=int(item["x"]),
            y=int(item["y"]),
            z=int(item.get("z", 0)),
            power_dbm=float(item.get("power_dbm", 20.0)),
            frequency_mhz=FrequencyBand(int(item.get("frequency_mhz", int(FrequencyBand.GHZ_2_4)))),
            channel=item.get("channel"),
        )
        if not can_place_transmitter_3d(grid_map, tx.x, tx.y, transmitters, z=tx.z):
            raise MapValidationError(f"Nieprawidłowa pozycja nadajnika ({tx.x}, {tx.y}, z={tx.z}) w pliku 3D.")
        transmitters.append(tx)

    return grid_map, transmitters


def _optimizer_supports_native_3d() -> bool:
    try:
        cands = GreedyOptimizer.get_valid_candidates(np.zeros((2, 2, 2), dtype=int), [])
        return bool(cands) and len(cands[0]) == 3
    except Exception:
        return False


def make_cached_evaluator(
    engine: MultiWallEngine,
    grid_map: GridMap,
    params: SimulationParams,
    layer_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
    stacked_floor_height: int | None = None,
):
    """Adapter spinający MultiWallEngine z modułem optymalizacji (2D, natywne 3D i projekcja 3D->2D)."""
    cache = layer_cache if layer_cache is not None else {}

    def _decode(coord) -> tuple[int, int, int]:
        if len(coord) == 3:
            return int(coord[0]), int(coord[1]), int(coord[2])
        x, y_raw = int(coord[0]), int(coord[1])
        if stacked_floor_height is not None:
            return x, y_raw % stacked_floor_height, y_raw // stacked_floor_height
        return x, y_raw, 0

    def evaluate_fn(_grid: np.ndarray, coords) -> tuple[float, float, float]:
        if not coords:
            return 0.0, 100.0, engine.NO_SIGNAL_DBM
        layers = []
        for coord in coords:
            key = _decode(coord)
            if key not in cache:
                tx = Transmitter(
                    x=key[0], y=key[1], z=key[2],
                    power_dbm=params.default_power_dbm,
                    frequency_mhz=params.frequency_mhz,
                )
                cache[key] = engine.simulate_single_transmitter(grid_map, tx, params)
            layers.append(cache[key])

        stacked = np.stack(layers, axis=0)
        if params.aggregation_mode == AggregationMode.SUM:
            rssi = 10.0 * np.log10(np.maximum(np.sum(np.power(10.0, stacked / 10.0), axis=0), 1e-12))
        else:
            rssi = np.max(stacked, axis=0)

        kpi = calculate_kpi(grid_map, rssi, len(coords), params)
        avg_rssi = engine.NO_SIGNAL_DBM if math.isnan(kpi.avg_rssi_dbm) else kpi.avg_rssi_dbm
        return kpi.coverage_percent, kpi.dead_zone_percent, avg_rssi

    return evaluate_fn


def run_greedy_3d(
    engine: MultiWallEngine,
    grid_map: GridMap,
    transmitters: list[Transmitter],
    params: SimulationParams,
    layer_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
    step: int | None = None,
) -> tuple[tuple[int, int, int], float, float]:
    """Uruchamia GreedyOptimizer dla mapy 2D lub 3D. Zwraca ((x, y, z), redukcja_martwych, pokrycie)."""
    mat3d = get_matrix_3d(grid_map)
    num_floors, rows, cols = mat3d.shape
    total_cells = mat3d.size
    if step is None:
        step = (
            1 if total_cells <= 625
            else (3 if total_cells <= 1300 else (5 if total_cells <= 2500 else max(6, total_cells // 350)))
        )

    if num_floors == 1:
        eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache)
        res = GreedyOptimizer(eval_fn).suggest_next_transmitter(
            mat3d[0], [(tx.x, tx.y) for tx in transmitters], step=step
        )
        return (int(res.best_position[0]), int(res.best_position[1]), 0), res.dead_zone_reduction_pct, res.coverage_pct

    if _optimizer_supports_native_3d():
        eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache)
        res = GreedyOptimizer(eval_fn).suggest_next_transmitter(
            mat3d, [(tx.x, tx.y, int(getattr(tx, "z", 0))) for tx in transmitters], step=step
        )
        bx, by, bz = res.best_position
        return (int(bx), int(by), int(bz)), res.dead_zone_reduction_pct, res.coverage_pct

    stacked_grid = mat3d.reshape(num_floors * rows, cols)
    existing_proj = [(tx.x, int(getattr(tx, "z", 0)) * rows + tx.y) for tx in transmitters]
    eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache, stacked_floor_height=rows)
    res = GreedyOptimizer(eval_fn).suggest_next_transmitter(stacked_grid, existing_proj, step=step)
    bx, by_proj = int(res.best_position[0]), int(res.best_position[1])
    return (bx, by_proj % rows, by_proj // rows), res.dead_zone_reduction_pct, res.coverage_pct


def run_sa_3d(
    engine: MultiWallEngine,
    grid_map: GridMap,
    num_transmitters: int,
    params: SimulationParams,
    layer_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
    max_iterations: int | None = None,
    seed: int = 42,
) -> tuple[list[tuple[int, int, int]], SAResult]:
    """Uruchamia SimulatedAnnealingOptimizer dla mapy 2D lub 3D. Zwraca (lista (x, y, z), SAResult)."""
    mat3d = get_matrix_3d(grid_map)
    num_floors, rows, cols = mat3d.shape
    if max_iterations is None:
        max_iterations = 260 if mat3d.size <= 1200 else 180

    if num_floors == 1:
        eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache)
        sa_res = SimulatedAnnealingOptimizer(eval_fn, max_iterations=max_iterations, seed=seed).optimize(
            mat3d[0], num_transmitters
        )
        return [(int(x), int(y), 0) for x, y in sa_res.best_positions], sa_res

    if _optimizer_supports_native_3d():
        eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache)
        sa_res = SimulatedAnnealingOptimizer(eval_fn, max_iterations=max_iterations, seed=seed).optimize(
            mat3d, num_transmitters
        )
        return [(int(x), int(y), int(z)) for x, y, z in sa_res.best_positions], sa_res

    stacked_grid = mat3d.reshape(num_floors * rows, cols)
    eval_fn = make_cached_evaluator(engine, grid_map, params, layer_cache, stacked_floor_height=rows)
    sa_res = SimulatedAnnealingOptimizer(eval_fn, max_iterations=max_iterations, seed=seed).optimize(
        stacked_grid, num_transmitters
    )
    return [(int(x), int(yp) % rows, int(yp) // rows) for x, yp in sa_res.best_positions], sa_res


def export_simulation_csv(
    path: str | Path,
    result: SimulationResult,
    sa_result: SAResult | None = None,
    grid_map: GridMap | None = None,
    transmitters: list[Transmitter] | None = None,
    params: SimulationParams | None = None,
) -> None:
    """Eksportuje metryki KPI budynku, per piętro, listę AP oraz przebieg zbieżności SA."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["coverage_percent", f"{result.kpi.coverage_percent:.2f}"])
        writer.writerow(["dead_zone_percent", f"{result.kpi.dead_zone_percent:.2f}"])
        writer.writerow(["avg_rssi_dbm", "" if math.isnan(result.kpi.avg_rssi_dbm) else f"{result.kpi.avg_rssi_dbm:.2f}"])
        writer.writerow(["min_rssi_dbm", "" if math.isnan(result.kpi.min_rssi_dbm) else f"{result.kpi.min_rssi_dbm:.2f}"])
        writer.writerow(["transmitter_count", result.kpi.transmitter_count])
        writer.writerow(["channel_conflicts", result.channel_conflicts])

        if grid_map is not None and grid_map.matrix.ndim == 3:
            writer.writerow([])
            writer.writerow(["floor", "coverage_percent", "dead_zone_percent", "avg_rssi_dbm", "min_rssi_dbm", "ap_count"])
            for fl in range(grid_map.matrix.shape[0]):
                fl_aps = sum(1 for tx in (transmitters or []) if int(getattr(tx, "z", 0)) == fl)
                fkpi = calculate_kpi(grid_map, result.rssi_matrix, fl_aps, params, floor=fl)
                writer.writerow([
                    fl, f"{fkpi.coverage_percent:.2f}", f"{fkpi.dead_zone_percent:.2f}",
                    "" if math.isnan(fkpi.avg_rssi_dbm) else f"{fkpi.avg_rssi_dbm:.2f}",
                    "" if math.isnan(fkpi.min_rssi_dbm) else f"{fkpi.min_rssi_dbm:.2f}",
                    fl_aps,
                ])

        if transmitters:
            writer.writerow([])
            writer.writerow(["ap_id", "x", "y", "z", "power_dbm", "frequency_mhz", "channel"])
            for idx, tx in enumerate(transmitters, start=1):
                writer.writerow([
                    f"AP{idx}", tx.x, tx.y, int(getattr(tx, "z", 0)),
                    f"{tx.power_dbm:.1f}", int(tx.frequency_mhz),
                    "" if tx.channel is None else tx.channel,
                ])

        if sa_result is not None and sa_result.history_coverage:
            writer.writerow([])
            writer.writerow(["iteration", "best_score", "best_coverage_pct", "temperature"])
            for idx, (s, c, t) in enumerate(
                zip(sa_result.history_scores, sa_result.history_coverage, sa_result.history_temperatures)
            ):
                writer.writerow([idx, f"{s:.4f}", f"{c:.2f}", f"{t:.4f}"])


def render_3d_overview_figure(
    fig: plt.Figure,
    grid_map: GridMap,
    rssi_3d: np.ndarray,
    transmitters: list[Transmitter],
    slice_y: int,
) -> None:
    """Rysuje wielowarstwowy widok 3D pięter oraz pionowy przekrój X–Z dla zadanego wiersza Y."""
    fig.clear()
    mat3d = get_matrix_3d(grid_map)
    num_floors, rows, cols = mat3d.shape
    floor_h = float(getattr(grid_map, "floor_height_m", DEFAULT_FLOOR_HEIGHT_M))
    slice_y = max(0, min(rows - 1, int(slice_y)))

    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.22, 1.0],
        left=0.03, right=0.93, top=0.90, bottom=0.10, wspace=0.30,
    )
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    xx, yy = np.meshgrid(np.arange(cols + 1) - 0.5, np.arange(rows + 1) - 0.5)

    for z in range(num_floors):
        zz = np.full_like(xx, z * floor_h, dtype=float)
        rgba = SIGNAL_CMAP(SIGNAL_NORM(rssi_3d[z]))
        rgba[..., 3] = 0.78 if num_floors > 1 else 0.92
        wall_mask = mat3d[z] > 0
        if wall_mask.any():
            rgba[wall_mask, :3] *= 0.45
            rgba[wall_mask, 3] = 0.95
        ax3d.plot_surface(
            xx, yy, zz, facecolors=rgba, rstride=1, cstride=1,
            shade=False, linewidth=0.0, antialiased=False,
        )

    for idx, tx in enumerate(transmitters, start=1):
        tz = int(getattr(tx, "z", 0))
        ax3d.scatter(
            [tx.x], [tx.y], [tz * floor_h + 0.35],
            marker="*", s=140, color="#111111", edgecolors="white", linewidths=0.7, depthshade=False,
        )
        ax3d.text(
            tx.x, tx.y, tz * floor_h + 0.65, f"AP{idx}(P{tz})",
            fontsize=7.5, fontweight="bold", color="black",
        )

    ax3d.set_title(f"Widok warstwowy 3D ({floors_word(num_floors)}) – oś Z: wysokość [m]", pad=12)
    ax3d.set_xlabel("X [kratki]", labelpad=10)
    ax3d.set_ylabel("Y [kratki]", labelpad=10)
    ax3d.set_zlabel("")
    ax3d.set_xlim(-0.5, cols - 0.5)
    ax3d.set_ylim(rows - 0.5, -0.5)
    ax3d.set_zlim(-0.2, max(floor_h, num_floors * floor_h))
    ax3d.set_zticks([z * floor_h for z in range(num_floors)])
    ax3d.set_zticklabels([f"P{z} ({z * floor_h:g} m)" for z in range(num_floors)], fontsize=8.5)
    ax3d.tick_params(axis="x", labelsize=8.5, pad=4)
    ax3d.tick_params(axis="y", labelsize=8.5, pad=4)
    ax3d.tick_params(axis="z", labelsize=8.5, pad=8)
    ax3d.set_box_aspect((1.0, 1.0, 0.72), zoom=0.86)
    ax3d.view_init(elev=26, azim=-55)

    ax_sec = fig.add_subplot(gs[0, 1])
    im = ax_sec.imshow(
        rssi_3d[:, slice_y, :], cmap=SIGNAL_CMAP, norm=SIGNAL_NORM,
        origin="lower", aspect="auto", interpolation="nearest",
    )
    ax_sec.set_title(f"Przekrój pionowy X–Z (wiersz Y = {slice_y})", pad=10)
    ax_sec.set_xlabel("X [kratki]")
    ax_sec.set_ylabel("Kondygnacja (Z)")
    ax_sec.set_yticks(range(num_floors))
    ax_sec.set_yticklabels([f"Piętro {z} ({z * floor_h:g} m)" for z in range(num_floors)])

    floor_mats = getattr(grid_map, "floor_materials", None)
    default_slab = MaterialType(int(getattr(grid_map, "floor_material", MaterialType.CONCRETE)))
    for z in range(num_floors - 1):
        slab_mat = (
            MaterialType(int(floor_mats[z]))
            if floor_mats is not None and z < len(floor_mats)
            else default_slab
        )
        ax_sec.axhline(z + 0.5, color="#111111", linewidth=2.2, linestyle="--")
        ax_sec.text(
            cols - 0.6, z + 0.5, f"Strop: {slab_mat.name}",
            ha="right", va="bottom", fontsize=7.5, color="#111111",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
        )

    for z in range(num_floors):
        for x in range(cols):
            val = int(mat3d[z, slice_y, x])
            if val > 0:
                ax_sec.text(x, z, str(val), ha="center", va="center", color="black", fontsize=7.5, fontweight="bold")

    for idx, tx in enumerate(transmitters, start=1):
        tz = int(getattr(tx, "z", 0))
        if abs(tx.y - slice_y) <= 1:
            alpha = 1.0 if tx.y == slice_y else 0.45
            ax_sec.scatter([tx.x], [tz], marker="*", s=160, color="#111111", edgecolors="white", alpha=alpha, zorder=6)
            ax_sec.text(
                tx.x, tz + 0.2, f"AP{idx}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                alpha=alpha, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#333", alpha=0.8 * alpha), zorder=7,
            )

    cbar = fig.colorbar(
        im, ax=ax_sec, fraction=0.046, pad=0.04, boundaries=SIGNAL_BOUNDS, ticks=[-85, -75, -65, -55]
    )
    cbar.set_label("RSSI [dBm]")
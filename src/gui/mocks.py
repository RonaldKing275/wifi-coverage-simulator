import csv
import json
import time
from pathlib import Path
import numpy as np

from src.model.contracts import (
    AggregationMode,
    CoverageKPI,
    FrequencyBand,
    GridMap,
    MaterialType,
    OptimizationResult,
    SimulationParams,
    SimulationResult,
    Transmitter,
)

MOCK_LOSS_2_4 = (0.0, 3.0, 6.0, 12.0)
MOCK_LOSS_5_0 = (0.0, 5.0, 10.0, 18.0)


def _mock_wall_loss(matrix: np.ndarray, x0: int, y0: int, x1: int, y1: int, loss_tuple: tuple[float, ...]) -> float:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    total = 0.0
    while x != x1 or y != y1:
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
        total += loss_tuple[int(matrix[y, x])]
    return total


def mock_simulate(
    grid_map: GridMap,
    transmitters: list[Transmitter],
    params: SimulationParams,
) -> SimulationResult:
    rows, cols = grid_map.matrix.shape
    free_mask = grid_map.matrix == MaterialType.AIR

    if not transmitters:
        rssi = np.full((rows, cols), -120.0, dtype=float)
        kpi = CoverageKPI(
            coverage_percent=0.0,
            dead_zone_percent=100.0 if free_mask.any() else 0.0,
            avg_rssi_dbm=-120.0,
            min_rssi_dbm=-120.0,
            transmitter_count=0,
        )
        return SimulationResult(rssi_matrix=rssi, kpi=kpi, channel_conflicts=0)

    freq_mhz = int(params.frequency_mhz)
    fspl_const = 20.0 * np.log10(freq_mhz) - 27.55
    loss_tuple = MOCK_LOSS_2_4 if params.frequency_mhz == FrequencyBand.GHZ_2_4 else MOCK_LOSS_5_0
    channels = (1, 6, 11)

    yy, xx = np.indices((rows, cols))
    layers = []
    for idx, tx in enumerate(transmitters):
        if params.frequency_mhz == FrequencyBand.GHZ_2_4:
            tx.channel = channels[idx % len(channels)]
        else:
            tx.channel = 36 + (idx * 4)

        dist_m = np.maximum(np.hypot(xx - tx.x, yy - tx.y) * grid_map.cell_size_m, 1.0)
        fspl = 20.0 * np.log10(dist_m) + fspl_const

        wall_loss = np.zeros((rows, cols), dtype=float)
        if np.any(grid_map.matrix > 0):
            for r in range(rows):
                for c in range(cols):
                    wall_loss[r, c] = _mock_wall_loss(grid_map.matrix, tx.x, tx.y, c, r, loss_tuple)

        layers.append(tx.power_dbm - fspl - wall_loss)

    stack = np.stack(layers, axis=0)
    if params.aggregation_mode == AggregationMode.SUM:
        total_mw = np.sum(10.0 ** (stack / 10.0), axis=0)
        rssi = 10.0 * np.log10(np.maximum(total_mw, 1e-12))
    else:
        rssi = np.max(stack, axis=0)

    if free_mask.any():
        free_rssi = rssi[free_mask]
        coverage_pct = float(np.mean(free_rssi >= params.coverage_threshold_dbm) * 100.0)
        dead_pct = float(np.mean(free_rssi < params.dead_zone_threshold_dbm) * 100.0)
        avg_rssi = float(np.mean(free_rssi))
        min_rssi = float(np.min(free_rssi))
    else:
        coverage_pct = dead_pct = 0.0
        avg_rssi = min_rssi = -120.0

    kpi = CoverageKPI(
        coverage_percent=coverage_pct,
        dead_zone_percent=dead_pct,
        avg_rssi_dbm=avg_rssi,
        min_rssi_dbm=min_rssi,
        transmitter_count=len(transmitters),
    )
    conflicts = max(0, len(transmitters) - 3) if params.frequency_mhz == FrequencyBand.GHZ_2_4 else 0
    return SimulationResult(rssi_matrix=rssi, kpi=kpi, channel_conflicts=conflicts)


def mock_greedy_suggest(
    grid_map: GridMap,
    transmitters: list[Transmitter],
    params: SimulationParams,
) -> Transmitter | None:
    rows, cols = grid_map.matrix.shape
    occupied = {(tx.x, tx.y) for tx in transmitters}
    free_cells = [
        (c, r)
        for r in range(rows)
        for c in range(cols)
        if grid_map.matrix[r, c] == MaterialType.AIR and (c, r) not in occupied
    ]
    if not free_cells:
        return None

    if not transmitters:
        bx, by = min(free_cells, key=lambda p: np.hypot(p[0] - cols / 2, p[1] - rows / 2))
    else:
        current = mock_simulate(grid_map, transmitters, params).rssi_matrix
        bx, by = min(free_cells, key=lambda p: current[p[1], p[0]])

    return Transmitter(
        x=bx,
        y=by,
        power_dbm=params.default_power_dbm,
        frequency_mhz=params.frequency_mhz,
    )


def mock_simulated_annealing(
    grid_map: GridMap,
    n_transmitters: int,
    params: SimulationParams,
) -> OptimizationResult:
    t0 = time.perf_counter()
    rows, cols = grid_map.matrix.shape
    free_cells = [
        (c, r)
        for r in range(rows)
        for c in range(cols)
        if grid_map.matrix[r, c] == MaterialType.AIR
    ]
    rng = np.random.default_rng()
    count = min(n_transmitters, len(free_cells))
    if count == 0:
        return OptimizationResult(transmitters=[], history=[], elapsed_ms=0.0)

    best_txs: list[Transmitter] = []
    best_score = -1.0
    history: list[float] = []

    for _ in range(25):
        chosen_idx = rng.choice(len(free_cells), size=count, replace=False)
        candidate = [
            Transmitter(
                x=free_cells[i][0],
                y=free_cells[i][1],
                power_dbm=params.default_power_dbm,
                frequency_mhz=params.frequency_mhz,
            )
            for i in chosen_idx
        ]
        res = mock_simulate(grid_map, candidate, params)
        score = res.kpi.coverage_percent
        if score > best_score:
            best_score = score
            best_txs = candidate
        history.append(best_score)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return OptimizationResult(transmitters=best_txs, history=history, elapsed_ms=elapsed_ms)


def mock_save_map(path: str | Path, grid_map: GridMap, transmitters: list[Transmitter]) -> None:
    payload = {
        "name": grid_map.name,
        "cell_size_m": grid_map.cell_size_m,
        "matrix": grid_map.matrix.tolist(),
        "transmitters": [
            {
                "x": tx.x,
                "y": tx.y,
                "power_dbm": tx.power_dbm,
                "frequency_mhz": int(tx.frequency_mhz),
            }
            for tx in transmitters
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def mock_load_map(path: str | Path) -> tuple[GridMap, list[Transmitter]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = np.array(data["matrix"], dtype=int)
    if matrix.ndim != 2 or not (6 <= matrix.shape[0] <= 60 and 6 <= matrix.shape[1] <= 60):
        raise ValueError(f"Nieprawidłowy rozmiar macierzy: {matrix.shape} (dozwolone 6–60).")
    grid_map = GridMap(
        matrix=matrix,
        cell_size_m=float(data.get("cell_size_m", 0.5)),
        name=str(data.get("name", Path(path).stem)),
    )
    transmitters = [
        Transmitter(
            x=int(t["x"]),
            y=int(t["y"]),
            power_dbm=float(t.get("power_dbm", 20.0)),
            frequency_mhz=FrequencyBand(int(t.get("frequency_mhz", 2400))),
        )
        for t in data.get("transmitters", [])
    ]
    return grid_map, transmitters


def mock_export_csv(path: str | Path, result: SimulationResult, history: list[float]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["coverage_percent", f"{result.kpi.coverage_percent:.2f}"])
        writer.writerow(["dead_zone_percent", f"{result.kpi.dead_zone_percent:.2f}"])
        writer.writerow(["avg_rssi_dbm", f"{result.kpi.avg_rssi_dbm:.2f}"])
        writer.writerow(["min_rssi_dbm", f"{result.kpi.min_rssi_dbm:.2f}"])
        writer.writerow(["transmitter_count", result.kpi.transmitter_count])
        writer.writerow(["channel_conflicts", result.channel_conflicts])
        if history:
            writer.writerow([])
            writer.writerow(["iteration", "best_coverage_percent"])
            for i, val in enumerate(history, start=1):
                writer.writerow([i, f"{val:.2f}"])
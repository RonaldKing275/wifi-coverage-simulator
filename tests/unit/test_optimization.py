import numpy as np
import pytest

from src.optimization import (
    GreedyOptimizer,
    SimulatedAnnealingOptimizer,
    BenchmarkRunner,
)


def mock_evaluate(grid: np.ndarray, transmitters):
    """Prosta atrapa propagacji: im bliżej AP, tym silniejszy sygnał."""
    free_y, free_x = np.where(grid == 0)
    if len(transmitters) == 0:
        return 0.0, 100.0, -95.0

    best_rssi = np.full(len(free_x), -100.0)
    for tx_x, tx_y in transmitters:
        dist = np.sqrt((free_x - tx_x) ** 2 + (free_y - tx_y) ** 2)
        rssi = -40.0 - 5.0 * dist
        best_rssi = np.maximum(best_rssi, rssi)

    cov = float(np.mean(best_rssi >= -75.0) * 100.0)
    dead = float(np.mean(best_rssi < -85.0) * 100.0)
    mean_rssi = float(np.mean(best_rssi))
    return cov, dead, mean_rssi


def _sample_grid() -> np.ndarray:
    grid = np.zeros((10, 10), dtype=int)
    grid[5, :] = 3  # ściana żelbetowa w poprzek
    return grid


def test_greedy_improves_or_keeps_coverage():
    grid = _sample_grid()
    opt = GreedyOptimizer(mock_evaluate)
    res1 = opt.suggest_next_transmitter(grid, [])
    assert res1.coverage_pct > 0.0
    assert grid[res1.best_position[1], res1.best_position[0]] == 0

    res2 = opt.suggest_next_transmitter(grid, res1.all_transmitters)
    assert res2.coverage_pct >= res1.coverage_pct
    assert grid[res2.best_position[1], res2.best_position[0]] == 0


def test_sa_never_places_on_walls_or_outside():
    grid = _sample_grid()
    sa = SimulatedAnnealingOptimizer(mock_evaluate, max_iterations=40, seed=1)
    res = sa.optimize(grid, num_transmitters=2)
    assert len(res.best_positions) == 2
    assert len(res.history_scores) > 1
    for x, y in res.best_positions:
        assert 0 <= x < grid.shape[1]
        assert 0 <= y < grid.shape[0]
        assert grid[y, x] == 0


def test_benchmark_exports_csv(tmp_path):
    grid = _sample_grid()
    runner = BenchmarkRunner(mock_evaluate)
    conv_file = tmp_path / "conv.csv"
    res_file = tmp_path / "bench.csv"

    rows = runner.run_comparison(
        grid, num_transmitters=2, map_name="test", sa_iterations=25, convergence_csv_path=conv_file
    )
    runner.export_results_csv(rows, res_file)

    assert len(rows) == 2
    assert res_file.exists()
    assert conv_file.exists()

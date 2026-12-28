import csv
import math
from pathlib import Path
import numpy as np
import pytest

from src.model import (
    AggregationMode,
    FrequencyBand,
    GridMap,
    MapRepository,
    MaterialType,
    SimulationParams,
    Transmitter,
    can_place_transmitter,
)
from src.propagation import MultiWallEngine
from src.optimization import GreedyOptimizer, SimulatedAnnealingOptimizer
from src.gui.app import (
    export_simulation_csv,
    make_cached_evaluator,
    parse_simulation_params,
)

MAPS_DIR = Path(__file__).resolve().parents[2] / "data" / "maps"


def test_e2e_preset_maps_load_and_simulate_with_channels():
    engine = MultiWallEngine()
    map_files = MapRepository.list_maps(MAPS_DIR)
    assert len(map_files) == 4

    for path in map_files:
        grid_map, transmitters = MapRepository.load(path)
        result = engine.simulate(grid_map, transmitters, SimulationParams())
        assert result.rssi_matrix.shape == grid_map.matrix.shape
        assert 0.0 <= result.kpi.coverage_percent <= 100.0
        assert 0.0 <= result.kpi.dead_zone_percent <= 100.0
        assert result.kpi.transmitter_count == len(transmitters)
        assert not math.isnan(result.kpi.avg_rssi_dbm)
        assert all(tx.channel in (1, 6, 11) for tx in transmitters)


def test_e2e_edit_walls_place_ap_save_reload_and_simulate(tmp_path: Path):
    engine = MultiWallEngine()
    grid_map = GridMap(
        matrix=np.zeros((16, 20), dtype=int), cell_size_m=0.5, name="Test E2E"
    )
    grid_map.matrix[:, 10] = int(MaterialType.CONCRETE)

    assert not can_place_transmitter(grid_map, 10, 5)
    assert can_place_transmitter(grid_map, 4, 8)

    txs = [Transmitter(x=4, y=8, power_dbm=20.0, frequency_mhz=FrequencyBand.GHZ_2_4)]
    assert not can_place_transmitter(grid_map, 4, 8, txs)

    saved_file = tmp_path / "custom_floor.json"
    MapRepository.save(saved_file, grid_map, txs)
    loaded_map, loaded_txs = MapRepository.load(saved_file)

    assert np.array_equal(loaded_map.matrix, grid_map.matrix)
    assert len(loaded_txs) == 1
    assert (loaded_txs[0].x, loaded_txs[0].y) == (4, 8)

    res = engine.simulate(loaded_map, loaded_txs, SimulationParams())
    assert res.rssi_matrix[8, 6] > res.rssi_matrix[8, 12]


def test_e2e_band_channels_and_aggregation_behavior():
    engine = MultiWallEngine()
    grid_map, _ = MapRepository.load(MAPS_DIR / "zelbet.json")
    txs = [
        Transmitter(x=3, y=3, power_dbm=20.0),
        Transmitter(x=18, y=18, power_dbm=20.0),
    ]

    res_24 = engine.simulate(
        grid_map, txs, SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)
    )
    assert all(tx.channel in (1, 6, 11) for tx in txs)

    res_50 = engine.simulate(
        grid_map, txs, SimulationParams(frequency_mhz=FrequencyBand.GHZ_5)
    )
    assert all(tx.channel is None for tx in txs)
    assert res_24.kpi.avg_rssi_dbm > res_50.kpi.avg_rssi_dbm

    res_max = engine.simulate(
        grid_map, txs, SimulationParams(aggregation_mode=AggregationMode.MAX)
    )
    res_sum = engine.simulate(
        grid_map, txs, SimulationParams(aggregation_mode=AggregationMode.SUM)
    )
    assert res_sum.kpi.avg_rssi_dbm >= res_max.kpi.avg_rssi_dbm


def test_e2e_empty_and_full_wall_map_handling():
    engine = MultiWallEngine()
    empty_map = GridMap(matrix=np.zeros((10, 10), dtype=int))
    res_empty = engine.simulate(empty_map, [], SimulationParams())
    assert res_empty.kpi.coverage_percent == 0.0
    assert res_empty.kpi.dead_zone_percent == 100.0

    full_wall = GridMap(matrix=np.full((8, 8), int(MaterialType.CONCRETE), dtype=int))
    res_wall = engine.simulate(full_wall, [], SimulationParams())
    assert res_wall.kpi.coverage_percent == 0.0
    assert math.isnan(res_wall.kpi.avg_rssi_dbm)
    assert math.isnan(res_wall.kpi.min_rssi_dbm)


def test_e2e_real_greedy_and_sa_with_csv_export(tmp_path: Path):
    engine = MultiWallEngine()
    grid_map, _ = MapRepository.load(MAPS_DIR / "zelbet.json")
    params = SimulationParams()

    cache: dict[tuple[int, int], np.ndarray] = {}
    eval_fn = make_cached_evaluator(engine, grid_map, params, cache)

    greedy = GreedyOptimizer(eval_fn)
    g_res = greedy.suggest_next_transmitter(grid_map.matrix, [], step=2)
    bx, by = g_res.best_position
    assert grid_map.matrix[by, bx] == MaterialType.AIR
    assert g_res.coverage_pct > 50.0

    sa = SimulatedAnnealingOptimizer(eval_fn, max_iterations=40, seed=42)
    sa_res = sa.optimize(grid_map.matrix, num_transmitters=3)
    assert len(sa_res.best_positions) == 3
    assert len(sa_res.history_coverage) > 1
    assert sa_res.coverage_pct > 85.0

    txs = [Transmitter(x=x, y=y) for x, y in sa_res.best_positions]
    sim_res = engine.simulate(grid_map, txs, params)
    assert all(tx.channel in (1, 6, 11) for tx in txs)

    csv_path = tmp_path / "results.csv"
    export_simulation_csv(csv_path, sim_res, sa_res)
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    keys = {r[0] for r in rows if r}
    assert {
        "coverage_percent",
        "dead_zone_percent",
        "avg_rssi_dbm",
        "min_rssi_dbm",
        "channel_conflicts",
        "iteration",
    }.issubset(keys)


def test_gui_parameter_validation_accepts_valid_and_rejects_invalid():
    cell_size, params, n_ap = parse_simulation_params(
        "0,5", "20", "-75", "-85", "3", "2.4 GHz", "MAX"
    )
    assert cell_size == 0.5
    assert params.frequency_mhz == FrequencyBand.GHZ_2_4
    assert params.aggregation_mode == AggregationMode.MAX
    assert n_ap == 3

    with pytest.raises(ValueError):
        parse_simulation_params("-1", "20", "-75", "-85", "3", "2.4 GHz", "MAX")

    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "50", "-75", "-85", "3", "2.4 GHz", "MAX")

    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "20", "-85", "-70", "3", "2.4 GHz", "MAX")

    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "20", "-75", "-85", "0", "2.4 GHz", "MAX")

    with pytest.raises(ValueError):
        parse_simulation_params("abc", "20", "-75", "-85", "3", "2.4 GHz", "MAX")
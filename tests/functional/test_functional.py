import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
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
)
from src.propagation import MultiWallEngine, calculate_kpi
from src.gui.helpers_3d import (
    can_place_transmitter_3d,
    export_simulation_csv,
    load_map_file,
    parse_simulation_params,
    render_3d_overview_figure,
    run_greedy_3d,
    run_sa_3d,
    save_map_file,
)

MAPS_DIR = Path(__file__).resolve().parents[2] / "data" / "maps"


def test_e2e_preset_maps_load_and_simulate_with_channels():
    engine = MultiWallEngine()
    map_files = MapRepository.list_maps(MAPS_DIR)
    assert len(map_files) == 4

    for path in map_files:
        grid_map, transmitters = load_map_file(path)
        result = engine.simulate(grid_map, transmitters, SimulationParams())
        assert result.rssi_matrix.shape == grid_map.matrix.shape
        assert 0.0 <= result.kpi.coverage_percent <= 100.0
        assert 0.0 <= result.kpi.dead_zone_percent <= 100.0
        assert result.kpi.transmitter_count == len(transmitters)
        assert not math.isnan(result.kpi.avg_rssi_dbm)
        assert all(tx.channel in (1, 6, 11) for tx in transmitters)


def test_e2e_edit_walls_place_ap_save_reload_and_simulate_2d(tmp_path: Path):
    engine = MultiWallEngine()
    grid_map = GridMap(matrix=np.zeros((16, 20), dtype=int), cell_size_m=0.5, name="Test E2E 2D")
    grid_map.matrix[:, 10] = int(MaterialType.CONCRETE)

    assert not can_place_transmitter_3d(grid_map, 10, 5, z=0)
    assert can_place_transmitter_3d(grid_map, 4, 8, z=0)

    txs = [Transmitter(x=4, y=8, z=0, power_dbm=20.0, frequency_mhz=FrequencyBand.GHZ_2_4)]
    assert not can_place_transmitter_3d(grid_map, 4, 8, txs, z=0)

    saved_file = tmp_path / "custom_floor_2d.json"
    save_map_file(saved_file, grid_map, txs)
    loaded_map, loaded_txs = load_map_file(saved_file)

    assert np.array_equal(loaded_map.matrix, grid_map.matrix)
    assert len(loaded_txs) == 1
    assert (loaded_txs[0].x, loaded_txs[0].y, loaded_txs[0].z) == (4, 8, 0)

    res = engine.simulate(loaded_map, loaded_txs, SimulationParams())
    assert res.rssi_matrix[8, 6] > res.rssi_matrix[8, 12]


def test_e2e_band_channels_and_aggregation_behavior():
    engine = MultiWallEngine()
    grid_map, _ = load_map_file(MAPS_DIR / "zelbet.json")
    txs = [
        Transmitter(x=3, y=3, z=0, power_dbm=20.0),
        Transmitter(x=18, y=18, z=0, power_dbm=20.0),
    ]

    res_24 = engine.simulate(grid_map, txs, SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4))
    assert all(tx.channel in (1, 6, 11) for tx in txs)

    res_50 = engine.simulate(grid_map, txs, SimulationParams(frequency_mhz=FrequencyBand.GHZ_5))
    assert all(tx.channel is None for tx in txs)
    assert res_24.kpi.avg_rssi_dbm > res_50.kpi.avg_rssi_dbm

    res_max = engine.simulate(grid_map, txs, SimulationParams(aggregation_mode=AggregationMode.MAX))
    res_sum = engine.simulate(grid_map, txs, SimulationParams(aggregation_mode=AggregationMode.SUM))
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


def test_e2e_3d_multifloor_save_reload_simulate_channels_and_render(tmp_path: Path):
    engine = MultiWallEngine()
    mat3d = np.zeros((3, 12, 12), dtype=int)
    mat3d[0, :, 6] = int(MaterialType.CONCRETE)
    mat3d[1, 6, :] = int(MaterialType.BRICK)
    mat3d[2, :, 4] = int(MaterialType.GLASS)

    grid_map = GridMap(
        matrix=mat3d,
        cell_size_m=1.0,
        name="Biuro 3P",
        floor_height_m=3.0,
        floor_material=MaterialType.CONCRETE,
        floor_materials=[MaterialType.CONCRETE, MaterialType.BRICK],
    )

    assert not can_place_transmitter_3d(grid_map, 6, 3, z=0)
    assert can_place_transmitter_3d(grid_map, 6, 3, z=1)

    txs = [
        Transmitter(x=2, y=2, z=0, power_dbm=20.0),
        Transmitter(x=2, y=2, z=2, power_dbm=20.0),
    ]
    assert can_place_transmitter_3d(grid_map, 2, 2, txs, z=1)
    assert not can_place_transmitter_3d(grid_map, 2, 2, txs, z=0)

    saved_3d = tmp_path / "office_3d.json"
    save_map_file(saved_3d, grid_map, txs)
    loaded_map, loaded_txs = load_map_file(saved_3d)

    assert loaded_map.matrix.shape == (3, 12, 12)
    assert loaded_map.floor_height_m == 3.0
    assert [int(m) for m in loaded_map.floor_materials] == [
        int(MaterialType.CONCRETE),
        int(MaterialType.BRICK),
    ]
    assert [(t.x, t.y, t.z) for t in loaded_txs] == [(2, 2, 0), (2, 2, 2)]

    params = SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)
    res = engine.simulate(loaded_map, loaded_txs, params)
    assert res.rssi_matrix.shape == (3, 12, 12)
    assert all(tx.channel in (1, 6, 11) for tx in loaded_txs)

    kpi_f0 = calculate_kpi(loaded_map, res.rssi_matrix, 1, params, floor=0)
    kpi_f1 = calculate_kpi(loaded_map, res.rssi_matrix, 0, params, floor=1)
    assert 0.0 <= kpi_f0.coverage_percent <= 100.0
    assert 0.0 <= kpi_f1.coverage_percent <= 100.0

    fig = plt.Figure(figsize=(8, 4))
    render_3d_overview_figure(fig, loaded_map, res.rssi_matrix, loaded_txs, slice_y=5)
    assert len(fig.axes) >= 2


def test_e2e_3d_greedy_and_sa_optimization_with_csv_export(tmp_path: Path):
    engine = MultiWallEngine()
    mat3d = np.zeros((2, 12, 12), dtype=int)
    mat3d[0, :, 6] = int(MaterialType.CONCRETE)
    mat3d[1, :, 6] = int(MaterialType.CONCRETE)
    grid_map = GridMap(
        matrix=mat3d,
        cell_size_m=1.5,
        name="Budynek 2P",
        floor_height_m=3.5,
        floor_material=MaterialType.CONCRETE,
        floor_materials=[MaterialType.CONCRETE],
    )
    params = SimulationParams(frequency_mhz=FrequencyBand.GHZ_5)
    cache: dict[tuple[int, int, int], np.ndarray] = {}

    (bx, by, bz), _red, g_cov = run_greedy_3d(
        engine, grid_map, [], params, layer_cache=cache, step=2
    )
    assert 0 <= bz < 2
    assert grid_map.matrix[bz, by, bx] == MaterialType.AIR
    assert g_cov > 20.0

    coords_3d, sa_res = run_sa_3d(
        engine, grid_map, num_transmitters=3, params=params, layer_cache=cache, max_iterations=45, seed=7
    )
    assert len(coords_3d) == 3
    assert len(set(coords_3d)) == 3
    for x, y, z in coords_3d:
        assert 0 <= z < 2
        assert grid_map.matrix[z, y, x] == MaterialType.AIR
    assert sa_res.coverage_pct > g_cov

    txs = [Transmitter(x=x, y=y, z=z) for x, y, z in coords_3d]
    sim_res = engine.simulate(grid_map, txs, params)

    csv_path = tmp_path / "results_3d.csv"
    export_simulation_csv(
        csv_path, sim_res, sa_res, grid_map=grid_map, transmitters=txs, params=params
    )
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    keys = {r[0] for r in rows if r}
    assert {
        "coverage_percent",
        "dead_zone_percent",
        "avg_rssi_dbm",
        "min_rssi_dbm",
        "channel_conflicts",
        "floor",
        "ap_id",
        "iteration",
    }.issubset(keys)


def test_gui_parameter_validation_accepts_valid_and_rejects_invalid():
    cell_size, floor_h, params, n_ap = parse_simulation_params(
        "0,5", "20", "-75", "-85", "3", "2.4 GHz", "MAX", "3,2"
    )
    assert cell_size == 0.5
    assert floor_h == 3.2
    assert params.frequency_mhz == FrequencyBand.GHZ_2_4
    assert params.aggregation_mode == AggregationMode.MAX
    assert n_ap == 3

    with pytest.raises(ValueError):
        parse_simulation_params("-1", "20", "-75", "-85", "3", "2.4 GHz", "MAX", "3.0")
    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "20", "-75", "-85", "3", "2.4 GHz", "MAX", "0")
    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "50", "-75", "-85", "3", "2.4 GHz", "MAX", "3.0")
    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "20", "-85", "-70", "3", "2.4 GHz", "MAX", "3.0")
    with pytest.raises(ValueError):
        parse_simulation_params("0.5", "20", "-75", "-85", "0", "2.4 GHz", "MAX", "3.0")
    with pytest.raises(ValueError):
        parse_simulation_params("abc", "20", "-75", "-85", "3", "2.4 GHz", "MAX", "3.0")
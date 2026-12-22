import math
import numpy as np

from src.model.contracts import (
    AggregationMode,
    FrequencyBand,
    GridMap,
    MaterialType,
    SimulationParams,
    SimulationResult,
    Transmitter,
)

from src.propagation import (
    ChannelAssigner,
    MultiWallEngine,
    bresenham_line,
    bresenham_line_3d,
    calculate_kpi,
)

########################### ENGINE ###########################
def test_free_space_loss_matches_manual_calculation():
    engine = MultiWallEngine()
    speed_of_light_mps = 299_792_458.0

    test_cases = [
        (1.0, 2400.0),
        (1.0, 5000.0),
        (10.0, 2400.0),
        (10.0, 5000.0),
    ]

    for distance_m, freq_mhz in test_cases:
        freq_hz = freq_mhz * 1e6
        expected_db = 20.0 * math.log10(
            (4.0 * math.pi * distance_m * freq_hz) / speed_of_light_mps
        )
        actual_db = engine.free_space_loss_db(distance_m, freq_mhz)

        assert math.isclose(actual_db, expected_db, abs_tol=1e-2)

def test_no_log_zero_error_at_transmitter_cell_2d():
    grid = GridMap(cell_size_m=1.0)
    tx = Transmitter(x=5, y=5, power_dbm=20.0)
    engine = MultiWallEngine()

    result = engine.simulate(grid, [tx], SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4))

    assert isinstance(result, SimulationResult)
    assert result.rssi_matrix.shape == (24, 24)
    assert np.isfinite(result.rssi_matrix[5, 5])
    assert math.isclose(result.rssi_matrix[5, 5], -20.0542, abs_tol=1e-3)

def test_concrete_wall_attenuates_more_than_glass():
    engine = MultiWallEngine()
    tx = Transmitter(x=2, y=10, power_dbm=20.0)
    params = SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)

    grid_glass = GridMap(cell_size_m=1.0)
    grid_glass.matrix[10, 5] = int(MaterialType.GLASS)  # 3 dB

    grid_concrete = GridMap(cell_size_m=1.0)
    grid_concrete.matrix[10, 5] = int(MaterialType.CONCRETE)  # 12 dB

    rssi_glass = engine.compute_rssi_matrix(grid_glass, [tx], params)
    rssi_concrete = engine.compute_rssi_matrix(grid_concrete, [tx], params)

    assert math.isclose(rssi_glass[10, 8] - rssi_concrete[10, 8], 9.0, abs_tol=1e-6)

def test_multi_floor_propagation_and_floor_material_attenuation():
    engine = MultiWallEngine()
    params = SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)

    tx = Transmitter(x=5, y=5, power_dbm=20.0)
    tx.z = 0  # dynamiczne dodanie atrybutu piętra

    grid_brick_floor = GridMap(matrix=np.zeros((2, 24, 24), dtype=int), cell_size_m=1.0)
    grid_brick_floor.floor_height_m = 3.0
    grid_brick_floor.floor_material = MaterialType.BRICK  # 6 dB @ 2.4GHz

    grid_concrete_floor = GridMap(matrix=np.zeros((2, 24, 24), dtype=int), cell_size_m=1.0)
    grid_concrete_floor.floor_height_m = 3.0
    grid_concrete_floor.floor_material = MaterialType.CONCRETE  # 12 dB @ 2.4GHz

    rssi_brick = engine.compute_rssi_matrix(grid_brick_floor, [tx], params)
    rssi_concrete = engine.compute_rssi_matrix(grid_concrete_floor, [tx], params)

    assert rssi_brick.shape == (2, 24, 24)
    expected_fs = engine.free_space_loss_db(3.0, 2400.0)
    assert math.isclose(rssi_brick[1, 5, 5], 20.0 - expected_fs - 6.0, abs_tol=1e-6)
    assert math.isclose(rssi_concrete[1, 5, 5], 20.0 - expected_fs - 12.0, abs_tol=1e-6)
    assert math.isclose(rssi_brick[1, 5, 5] - rssi_concrete[1, 5, 5], 6.0, abs_tol=1e-6)

def test_multi_floor_custom_slab_materials_across_three_floors():
    engine = MultiWallEngine()
    params = SimulationParams(frequency_mhz=FrequencyBand.GHZ_5)
    tx = Transmitter(x=4, y=4, power_dbm=20.0)
    tx.z = 0

    grid = GridMap(matrix=np.zeros((3, 10, 10), dtype=int), cell_size_m=1.0)
    grid.floor_height_m = 3.0
    grid.floor_materials = [MaterialType.BRICK, MaterialType.CONCRETE]  # 10 dB + 18 dB @ 5GHz

    rssi = engine.compute_rssi_matrix(grid, [tx], params)

    expected_fs = engine.free_space_loss_db(6.0, 5000.0)
    assert math.isclose(rssi[2, 4, 4], 20.0 - expected_fs - 28.0, abs_tol=1e-6)

def test_aggregation_sum_two_equal_sources_adds_3db():
    grid = GridMap(cell_size_m=1.0)
    tx1 = Transmitter(x=5, y=10, power_dbm=20.0)
    tx2 = Transmitter(x=15, y=10, power_dbm=20.0)
    engine = MultiWallEngine()

    rssi_max = engine.compute_rssi_matrix(
        grid, [tx1, tx2], SimulationParams(aggregation_mode=AggregationMode.MAX)
    )
    rssi_sum = engine.compute_rssi_matrix(
        grid, [tx1, tx2], SimulationParams(aggregation_mode=AggregationMode.SUM)
    )

    predicted_log = 10 * math.log10(2)
    assert math.isclose(rssi_sum[10, 10] - rssi_max[10, 10], predicted_log, abs_tol=1e-3)

def test_engine_simulate_assigns_channels_in_2_4ghz_and_clears_in_5ghz():
    grid = GridMap(cell_size_m=1.0)
    tx1 = Transmitter(x=4, y=5, power_dbm=20.0)
    tx2 = Transmitter(x=8, y=7, power_dbm=20.0)
    engine = MultiWallEngine()

    res_24 = engine.simulate(
        grid, [tx1, tx2], SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)
    )
    assert res_24.channel_conflicts == 0
    assert {tx1.channel, tx2.channel} == {1, 6}

    res_5 = engine.simulate(
        grid, [tx1, tx2], SimulationParams(frequency_mhz=FrequencyBand.GHZ_5)
    )
    assert res_5.channel_conflicts == 0
    assert tx1.channel is None and tx2.channel is None

    # więcej transmiterów żeby zasymulować konflikt
    tx3 = Transmitter(x=4, y=8, power_dbm=20.0)
    tx4 = Transmitter(x=8, y=9, power_dbm=20.0)

    txs = [tx1, tx2, tx3, tx4]
    res_24_conf = engine.simulate(
        grid, txs, SimulationParams(frequency_mhz=FrequencyBand.GHZ_2_4)
    )
    
    channels = [tx.channel for tx in txs]
    assert res_24_conf.channel_conflicts == 1
    assert set(channels) == {1, 6, 11}


########################### LINES ###########################
def test_bresenham_2d_and_3d_no_duplicates():
    pts_2d = list(bresenham_line(0, 0, 4, 2))
    assert pts_2d[0] == (0, 0) and pts_2d[-1] == (4, 2)
    assert len(pts_2d) == len(set(pts_2d))

    pts_3d = list(bresenham_line_3d(0, 0, 0, 4, 2, 2))
    assert pts_3d[0] == (0, 0, 0) and pts_3d[-1] == (4, 2, 2)
    assert len(pts_3d) == len(set(pts_3d))


########################### KPI ###########################
def test_kpi_metrics_3d_whole_building_and_per_floor():
    matrix = np.zeros((2, 4, 4), dtype=int)
    matrix[0, 0, :] = int(MaterialType.CONCRETE)  # 4 ściany na piętrze 0 (12 wolnych)
    grid = GridMap(matrix=matrix, cell_size_m=1.0)

    rssi = np.full((2, 4, 4), -60.0)
    rssi[0, 0, :] = -110.0  # ściany (ignorowane)
    rssi[1, :, :] = -90.0   # całe piętro 1 w martwej strefie (16 wolnych)

    kpi_floor0 = calculate_kpi(grid, rssi, transmitter_count=1, floor=0)
    kpi_floor1 = calculate_kpi(grid, rssi, transmitter_count=1, floor=1)
    kpi_all = calculate_kpi(grid, rssi, transmitter_count=1)

    assert kpi_floor0.coverage_percent == 100.0
    assert kpi_floor1.dead_zone_percent == 100.0
    assert math.isclose(kpi_all.coverage_percent, (12 / 28) * 100.0, abs_tol=1e-6)
    assert math.isclose(kpi_floor0.avg_rssi_dbm, -60.0)
    assert math.isclose(kpi_floor0.min_rssi_dbm, -60.0)

    from src.propagation import ChannelAssigner


########################### Channels ###########################
def test_channel_assigner_separates_interfering_transmitters():
    grid = GridMap(cell_size_m=1.0)
    # 3 nadajniki w otwartej przestrzeni (wzajemny RSSI >> -85 dBm) -> klika K3
    tx1 = Transmitter(x=4, y=4, power_dbm=20.0)
    tx2 = Transmitter(x=10, y=4, power_dbm=20.0)
    tx3 = Transmitter(x=7, y=9, power_dbm=20.0)

    assigner = ChannelAssigner()
    conflicts = assigner.assign(grid, [tx1, tx2, tx3])

    assigned = {tx1.channel, tx2.channel, tx3.channel}
    assert conflicts == 0
    assert assigned == {1, 6, 11}

def test_channel_assigner_reuses_channel_behind_thick_concrete_walls():
    grid = GridMap(cell_size_m=1.0)
    # 4 warstwy betonu (4 * 12 dB = 48 dB) na dystansie 18 m -> RSSI ≈ -93.16 dBm < -85 dBm
    for wall_x in (8, 9, 10, 11):
        grid.matrix[:, wall_x] = int(MaterialType.CONCRETE)

    tx1 = Transmitter(x=2, y=10, power_dbm=20.0)
    tx2 = Transmitter(x=20, y=10, power_dbm=20.0)

    assigner = ChannelAssigner()
    conflicts = assigner.assign(grid, [tx1, tx2])

    assert conflicts == 0
    assert tx1.channel == 1
    assert tx2.channel == 1

def test_channel_assigner_reports_conflict_when_clique_exceeds_three():
    grid = GridMap(cell_size_m=1.0)
    # 4 nadajniki blisko siebie (klika K4 -> stopień 3, tylko 3 kanały {1, 6, 11})
    transmitters = [
        Transmitter(x=5, y=5, power_dbm=20.0),
        Transmitter(x=8, y=5, power_dbm=20.0),
        Transmitter(x=5, y=8, power_dbm=20.0),
        Transmitter(x=8, y=8, power_dbm=20.0),
    ]

    assigner = ChannelAssigner()
    conflicts = assigner.assign(grid, transmitters)

    channels = [tx.channel for tx in transmitters]
    assert conflicts == 1
    assert set(channels) == {1, 6, 11}

def test_channel_assigner_detects_cross_floor_interference_in_3d():
    grid = GridMap(matrix=np.zeros((2, 16, 16), dtype=int), cell_size_m=1.0)
    
    # dodane parametry obsługujące wysokość
    grid.floor_height_m = 3.0
    grid.floor_material = MaterialType.BRICK  # 6 dB @ 2.4 GHz -> RSSI ≈ -35.6 dBm > -85 dBm

    tx_ground = Transmitter(x=5, y=5, power_dbm=20.0)
    tx_ground.z = 0
    tx_first = Transmitter(x=5, y=5, power_dbm=20.0)
    tx_first.z = 1

    assigner = ChannelAssigner()
    conflicts = assigner.assign(grid, [tx_ground, tx_first])

    assert conflicts == 0
    assert tx_ground.channel != tx_first.channel
    assert {tx_ground.channel, tx_first.channel} == {1, 6}
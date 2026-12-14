import json
from pathlib import Path
import numpy as np
import pytest

from src.model import (
    FrequencyBand,
    GRID_SIZE,
    GridMap,
    MapRepository,
    MapValidationError,
    MaterialType,
    Transmitter,
    can_place_transmitter,
    get_attenuation_db,
    is_transmitter_allowed,
    validate_grid_map,
    validate_transmitter,
    validate_transmitters,
)


def test_default_grid_map_and_transmitter():
    grid = GridMap()
    tx = Transmitter(x=2, y=3)

    assert grid.matrix.shape == (GRID_SIZE, GRID_SIZE)
    assert np.all(grid.matrix == MaterialType.AIR)
    assert grid.cell_size_m == 0.5
    assert grid.name == "Nowa mapa"

    assert tx.x == 2
    assert tx.y == 3
    assert tx.power_dbm == 20.0
    assert tx.frequency_mhz == FrequencyBand.GHZ_2_4
    assert tx.channel is None


def test_material_attenuation_values_2_4_and_5_ghz():
    assert get_attenuation_db(MaterialType.AIR, FrequencyBand.GHZ_2_4) == 0.0
    assert get_attenuation_db(MaterialType.GLASS, FrequencyBand.GHZ_2_4) == 3.0
    assert get_attenuation_db(MaterialType.BRICK, FrequencyBand.GHZ_2_4) == 6.0
    assert get_attenuation_db(MaterialType.CONCRETE, FrequencyBand.GHZ_2_4) == 12.0

    assert get_attenuation_db(MaterialType.AIR, FrequencyBand.GHZ_5) == 0.0
    assert get_attenuation_db(MaterialType.GLASS, FrequencyBand.GHZ_5) == 5.0
    assert get_attenuation_db(MaterialType.BRICK, FrequencyBand.GHZ_5) == 10.0
    assert get_attenuation_db(MaterialType.CONCRETE, FrequencyBand.GHZ_5) == 18.0

    with pytest.raises(ValueError):
        get_attenuation_db(99, FrequencyBand.GHZ_2_4)
    with pytest.raises(ValueError):
        get_attenuation_db(True, FrequencyBand.GHZ_2_4)


def test_is_transmitter_allowed_only_on_air():
    assert is_transmitter_allowed(MaterialType.AIR) is True
    assert is_transmitter_allowed(MaterialType.GLASS) is False
    assert is_transmitter_allowed(MaterialType.BRICK) is False
    assert is_transmitter_allowed(MaterialType.CONCRETE) is False
    assert is_transmitter_allowed(True) is False


def test_validate_grid_map_sizes():
    standard = GridMap()
    validate_grid_map(standard, strict_size=True)

    custom = GridMap(matrix=np.zeros((10, 15), dtype=int), cell_size_m=1.0, name="Biuro")
    validate_grid_map(custom, strict_size=False)

    with pytest.raises(MapValidationError):
        validate_grid_map(custom, strict_size=True)


def test_validate_grid_map_rejects_invalid_data():
    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(matrix=np.zeros((24,), dtype=int)))

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(matrix=np.zeros((5, 5), dtype=int)))

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(matrix=np.zeros((61, 24), dtype=int)))

    bad_codes = GridMap()
    bad_codes.matrix[0, 0] = 4
    with pytest.raises(MapValidationError):
        validate_grid_map(bad_codes)

    negative_codes = GridMap()
    negative_codes.matrix[3, 3] = -1
    with pytest.raises(MapValidationError):
        validate_grid_map(negative_codes)

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(matrix=np.zeros((24, 24), dtype=float)))

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(cell_size_m=0.0))

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(cell_size_m=-1.0))

    with pytest.raises(MapValidationError):
        validate_grid_map(GridMap(name="   "))


def test_validate_transmitter_blocks_walls_and_bounds():
    grid = GridMap()
    grid.matrix[2, 3] = int(MaterialType.GLASS)
    grid.matrix[4, 5] = int(MaterialType.BRICK)
    grid.matrix[6, 7] = int(MaterialType.CONCRETE)

    validate_transmitter(grid, Transmitter(x=1, y=1))
    assert can_place_transmitter(grid, 1, 1) is True

    for wx, wy in [(3, 2), (5, 4), (7, 6)]:
        assert can_place_transmitter(grid, wx, wy) is False
        with pytest.raises(MapValidationError):
            validate_transmitter(grid, Transmitter(x=wx, y=wy))

    for bx, by in [(-1, 0), (0, -1), (24, 0), (0, 24)]:
        assert can_place_transmitter(grid, bx, by) is False
        with pytest.raises(MapValidationError):
            validate_transmitter(grid, Transmitter(x=bx, y=by))

    with pytest.raises(MapValidationError):
        validate_transmitter(grid, Transmitter(x=1, y=1, power_dbm=50.0))

    with pytest.raises(MapValidationError):
        validate_transmitter(grid, Transmitter(x=1, y=1, channel=0))


def test_validate_transmitters_rejects_duplicates():
    grid = GridMap()
    tx1 = Transmitter(x=4, y=4)
    tx2 = Transmitter(x=4, y=4)

    assert can_place_transmitter(grid, 4, 4, [tx1]) is False
    assert can_place_transmitter(grid, 5, 5, [tx1]) is True

    with pytest.raises(MapValidationError):
        validate_transmitters(grid, [tx1, tx2])


def test_repository_save_and_load_roundtrip(tmp_path: Path):
    grid = GridMap(cell_size_m=0.75, name="Testowe piętro")
    grid.matrix[0, :] = int(MaterialType.CONCRETE)
    grid.matrix[5, 5] = int(MaterialType.GLASS)
    grid.matrix[8, 10] = int(MaterialType.BRICK)

    txs = [
        Transmitter(x=3, y=3, power_dbm=18.5, frequency_mhz=FrequencyBand.GHZ_2_4, channel=6),
        Transmitter(x=12, y=12, power_dbm=20.0, frequency_mhz=FrequencyBand.GHZ_5),
    ]

    file_path = tmp_path / "test_map.json"
    MapRepository.save(file_path, grid, txs, strict_size=True)
    loaded_grid, loaded_txs = MapRepository.load(file_path, strict_size=True)

    assert loaded_grid.name == "Testowe piętro"
    assert loaded_grid.cell_size_m == 0.75
    assert np.array_equal(loaded_grid.matrix, grid.matrix)
    assert len(loaded_txs) == 2
    assert loaded_txs[0].x == 3 and loaded_txs[0].y == 3
    assert loaded_txs[0].power_dbm == 18.5
    assert loaded_txs[0].frequency_mhz == FrequencyBand.GHZ_2_4
    assert loaded_txs[0].channel == 6
    assert loaded_txs[1].frequency_mhz == FrequencyBand.GHZ_5
    assert loaded_txs[1].channel is None


def test_repository_load_invalid_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        MapRepository.load(tmp_path / "brak.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{niepoprawny json", encoding="utf-8")
    with pytest.raises(MapValidationError):
        MapRepository.load(broken)

    no_matrix = tmp_path / "no_matrix.json"
    no_matrix.write_text(json.dumps({"name": "Brak macierzy"}), encoding="utf-8")
    with pytest.raises(MapValidationError):
        MapRepository.load(no_matrix)

    ragged = tmp_path / "ragged.json"
    ragged.write_text(json.dumps({"matrix": [[0, 0], [0]]}), encoding="utf-8")
    with pytest.raises(MapValidationError):
        MapRepository.load(ragged)

    tx_on_wall = tmp_path / "tx_on_wall.json"
    matrix = [[0] * 24 for _ in range(24)]
    matrix[5][5] = 3
    tx_on_wall.write_text(
        json.dumps({"name": "Zły AP", "matrix": matrix, "transmitters": [{"x": 5, "y": 5}]}),
        encoding="utf-8",
    )
    with pytest.raises(MapValidationError):
        MapRepository.load(tx_on_wall)


def test_preset_maps_are_valid_24x24():
    maps_dir = Path(__file__).resolve().parents[2] / "data" / "maps"
    files = MapRepository.list_maps(maps_dir)
    names = {p.name for p in files}

    assert {"mieszkanie.json", "biuro.json", "hala.json", "zelbet.json"}.issubset(names)

    for path in files:
        grid_map, transmitters = MapRepository.load(path, strict_size=True)
        assert grid_map.matrix.shape == (GRID_SIZE, GRID_SIZE)
        assert np.any(grid_map.matrix == MaterialType.AIR)
        assert np.any(grid_map.matrix > 0)
        assert len(transmitters) >= 1
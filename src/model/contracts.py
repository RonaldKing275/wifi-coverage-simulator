from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Optional
import numpy as np

GRID_SIZE = 24
MIN_FLOORS = 1
MAX_FLOORS = 10
DEFAULT_FLOOR_HEIGHT_M = 3.0


class MaterialType(IntEnum):
    AIR = 0       # Wolna przestrzeń (0 dB)
    GLASS = 1     # Szkło / płyta G-K (3 dB / 5 dB)
    BRICK = 2     # Drewno / cegła (6 dB / 10 dB)
    CONCRETE = 3  # Beton / żelbet (12 dB / 18 dB)


class FrequencyBand(int, Enum):
    GHZ_2_4 = 2400
    GHZ_5 = 5000


class AggregationMode(str, Enum):
    MAX = "max"   # Najsilniejszy punkt dostępowy (domyślny)
    SUM = "sum"   # Suma mocy w skali liniowej mW


@dataclass
class Transmitter:
    x: int
    y: int
    power_dbm: float = 20.0
    frequency_mhz: FrequencyBand = FrequencyBand.GHZ_2_4
    channel: Optional[int] = None
    z: int = 0


@dataclass
class GridMap:
    matrix: np.ndarray = field(
        default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    )
    cell_size_m: float = 0.5
    name: str = "Nowa mapa"
    floor_height_m: float = DEFAULT_FLOOR_HEIGHT_M
    floor_material: MaterialType = MaterialType.CONCRETE
    floor_materials: Optional[list[MaterialType | int]] = None

    @property
    def num_floors(self) -> int:
        return 1 if self.matrix.ndim == 2 else int(self.matrix.shape[0])

    @property
    def is_3d(self) -> bool:
        return self.matrix.ndim == 3


@dataclass
class SimulationParams:
    frequency_mhz: FrequencyBand = FrequencyBand.GHZ_2_4
    default_power_dbm: float = 20.0
    coverage_threshold_dbm: float = -75.0
    dead_zone_threshold_dbm: float = -85.0
    aggregation_mode: AggregationMode = AggregationMode.MAX


@dataclass
class CoverageKPI:
    coverage_percent: float
    dead_zone_percent: float
    avg_rssi_dbm: float
    min_rssi_dbm: float
    transmitter_count: int


@dataclass
class SimulationResult:
    rssi_matrix: np.ndarray   # macierz 2D (H, W) lub 3D (F, H, W) w dBm
    kpi: CoverageKPI
    channel_conflicts: int = 0


@dataclass
class OptimizationResult:
    transmitters: list[Transmitter]
    history: list[float]      # historia funkcji celu do wykresu zbieżności
    elapsed_ms: float
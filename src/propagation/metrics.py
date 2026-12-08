from __future__ import annotations

import numpy as np

from src.model.contracts import (
    CoverageKPI,
    GridMap,
    MaterialType,
    SimulationParams,
)


def calculate_kpi(
    grid_map: GridMap,
    rssi_matrix: np.ndarray,
    transmitter_count: int,
    params: SimulationParams | None = None,
    floor: int | None = None,
) -> CoverageKPI:
    """
    Oblicza wskaźniki KPI wyłącznie dla komórek (MaterialType.AIR == 0).
    Obsługuje mapy 2D oraz 3D.
    """
    params = params or SimulationParams()
    matrix = grid_map.matrix
    values = rssi_matrix

    if floor is not None:
        if matrix.ndim != 3:
            raise ValueError("Parametr `floor` wymaga macierzy 3D (shape: [F, H, W]).")
        matrix = matrix[floor]
        values = values[floor]

    free_mask = matrix == int(MaterialType.AIR)
    free_values = values[free_mask]

    if free_values.size == 0:
        return CoverageKPI(
            coverage_percent=0.0,
            dead_zone_percent=0.0,
            avg_rssi_dbm=float("nan"),
            min_rssi_dbm=float("nan"),
            transmitter_count=transmitter_count,
        )

    covered = np.sum(free_values >= params.coverage_threshold_dbm)
    dead_zones = np.sum(free_values < params.dead_zone_threshold_dbm)
    total_free = free_values.size

    return CoverageKPI(
        coverage_percent=float((covered / total_free) * 100.0),
        dead_zone_percent=float((dead_zones / total_free) * 100.0),
        avg_rssi_dbm=float(np.mean(free_values)),
        min_rssi_dbm=float(np.min(free_values)),
        transmitter_count=transmitter_count,
    )
from __future__ import annotations

import math
from typing import Sequence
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
from .metrics import calculate_kpi
from .raytracing import bresenham_line_3d

# Tłumienie przegród L_m [dB]
MATERIAL_ATTENUATION_DB: dict[FrequencyBand, dict[MaterialType, float]] = {
    FrequencyBand.GHZ_2_4: {
        MaterialType.AIR: 0.0,
        MaterialType.GLASS: 3.0,
        MaterialType.BRICK: 6.0,
        MaterialType.CONCRETE: 12.0,
    },
    FrequencyBand.GHZ_5: {
        MaterialType.AIR: 0.0,
        MaterialType.GLASS: 5.0,
        MaterialType.BRICK: 10.0,
        MaterialType.CONCRETE: 18.0,
    },
}


class MultiWallEngine:
    """
    Silnik propagacji wewnątrzbudynkowej COST 231 Multi-Wall (Keenan-Motley).
    Obsługuje mapy 2D (pojedyncza kondygnacja) oraz 3D (wiele pięter z tłumieniem stropów).
    """

    MIN_DISTANCE_M = 1.0
    NO_SIGNAL_DBM = -120.0
    DEFAULT_FLOOR_HEIGHT_M = 3.0
    DEFAULT_FLOOR_MATERIAL = MaterialType.CONCRETE

    def free_space_loss_db(self, distance_m: float, frequency_mhz: float) -> float:
        # Dla d < 1.0 m przyjmuje się d = 1.0 m
        d_eff = max(distance_m, self.MIN_DISTANCE_M)
        return 20.0 * math.log10(d_eff) + 20.0 * math.log10(frequency_mhz) - 27.55

    def wall_attenuation_db(
        self,
        matrix_3d: np.ndarray,
        x0: int,
        y0: int,
        z0: int,
        x1: int,
        y1: int,
        z1: int,
        attenuation_table: dict[MaterialType, float],
    ) -> float:
        """Sumuje tłumienie komórek ścian przeciętych przez odcinek 3D."""
        total_loss = 0.0
        for cx, cy, cz in bresenham_line_3d(x0, y0, z0, x1, y1, z1):
            if cx == x0 and cy == y0 and cz == z0:
                continue  # pomijamy nadajnika
            material = MaterialType(int(matrix_3d[cz, cy, cx]))
            if material != MaterialType.AIR:
                total_loss += attenuation_table[material]
        return total_loss

    def floor_attenuation_db(
        self,
        grid_map: GridMap,
        z0: int,
        z1: int,
        attenuation_table: dict[MaterialType, float],
    ) -> float:
        """
        Oblicza tłumienie stropów między kondygnacją z0 a z1 na podstawie MaterialType.
        Obsługuje opcjonalne pola na GridMap:
          - `floor_materials`: lista materiałów kolejnych stropów
          - `floor_material`: pojedynczy materiał dla wszystkich stropów
        """
        if z0 == z1:
            return 0.0

        low, high = (z0, z1) if z0 < z1 else (z1, z0)
        floor_materials: Sequence[int] | None = getattr(grid_map, "floor_materials", None)

        if floor_materials is not None:
            return sum(
                attenuation_table[MaterialType(int(floor_materials[f]))]
                for f in range(low, high)
            )

        single_material = MaterialType(
            int(getattr(grid_map, "floor_material", self.DEFAULT_FLOOR_MATERIAL))
        )
        return (high - low) * attenuation_table[single_material]

    @staticmethod
    def _as_3d(matrix: np.ndarray) -> tuple[np.ndarray, bool]:
        if matrix.ndim == 2:
            return matrix[np.newaxis, :, :], True
        if matrix.ndim == 3:
            return matrix, False
        raise ValueError(f"Macierz mapy musi być 2D lub 3D, otrzymano ndim={matrix.ndim}")

    def simulate_single_transmitter(
        self,
        grid_map: GridMap,
        tx: Transmitter,
        params: SimulationParams,
    ) -> np.ndarray:
        """Wyznacza macierz RSSI [dBm] dla pojedynczego nadajnika (2D lub 3D)."""
        matrix_3d, is_2d = self._as_3d(grid_map.matrix)
        num_floors, height, width = matrix_3d.shape

        band = params.frequency_mhz
        freq_mhz = float(band.value)
        attenuation_table = MATERIAL_ATTENUATION_DB[band]
        floor_height_m = float(getattr(grid_map, "floor_height_m", self.DEFAULT_FLOOR_HEIGHT_M))
        tx_z = int(getattr(tx, "z", 0))

        if not (0 <= tx_z < num_floors):
            raise ValueError(f"Piętro nadajnika z={tx_z} poza zakresem [0, {num_floors - 1}]")

        rssi_3d = np.empty((num_floors, height, width), dtype=np.float64)

        for z in range(num_floors):
            l_floors = self.floor_attenuation_db(grid_map, tx_z, z, attenuation_table)
            dz_m = (z - tx_z) * floor_height_m

            for y in range(height):
                dy_m = (y - tx.y) * grid_map.cell_size_m
                for x in range(width):
                    dx_m = (x - tx.x) * grid_map.cell_size_m
                    distance_m = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)

                    l_fs = self.free_space_loss_db(distance_m, freq_mhz)
                    l_walls = self.wall_attenuation_db(
                        matrix_3d, tx.x, tx.y, tx_z, x, y, z, attenuation_table
                    )
                    rssi_3d[z, y, x] = tx.power_dbm - (l_fs + l_walls + l_floors)

        return rssi_3d[0] if is_2d else rssi_3d

    def compute_rssi_matrix(
        self,
        grid_map: GridMap,
        transmitters: Sequence[Transmitter],
        params: SimulationParams | None = None,
    ) -> np.ndarray:
        """
        Wyznacza wynikową macierz RSSI [dBm] (2D lub 3D) z agregacją MAX lub SUM.
        """
        params = params or SimulationParams()
        self._as_3d(grid_map.matrix)  # walidacja wymiaru

        if not transmitters:
            return np.full(grid_map.matrix.shape, self.NO_SIGNAL_DBM, dtype=np.float64)

        maps = [
            self.simulate_single_transmitter(grid_map, tx, params)
            for tx in transmitters
        ]
        stacked = np.stack(maps, axis=0)

        if params.aggregation_mode == AggregationMode.MAX:
            return np.max(stacked, axis=0)

        if params.aggregation_mode == AggregationMode.SUM:
            linear_mw = np.power(10.0, stacked / 10.0)
            total_mw = np.sum(linear_mw, axis=0)
            return 10.0 * np.log10(total_mw)

        raise ValueError(f"Nieznany tryb agregacji: {params.aggregation_mode}")

    def simulate(
        self,
        grid_map: GridMap,
        transmitters: Sequence[Transmitter],
        params: SimulationParams | None = None,
    ) -> SimulationResult:
        """
        Pełna symulacja propagacji: zwraca SimulationResult (macierz RSSI + KPI + konflikty kanałow).
        Dla pasma 2.4 GHz uruchamia automatyczny przydział kanałów {1, 6, 11}.
        """
        from .channels import ChannelAssigner

        params = params or SimulationParams()
        rssi_matrix = self.compute_rssi_matrix(grid_map, transmitters, params)
        kpi = calculate_kpi(grid_map, rssi_matrix, len(transmitters), params)

        if params.frequency_mhz == FrequencyBand.GHZ_2_4:
            assigner = ChannelAssigner(
                engine=self,
                interference_threshold_dbm=params.dead_zone_threshold_dbm
            )
            conflicts = assigner.assign(grid_map, transmitters)
        else:
            for t in transmitters:
                t.channel = None
            conflicts = 0

        return SimulationResult(
            rssi_matrix=rssi_matrix,
            kpi=kpi,
            channel_conflicts=conflicts,
        )
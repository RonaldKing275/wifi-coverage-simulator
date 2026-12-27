from __future__ import annotations

from collections.abc import Sequence
import math
import numpy as np

from src.model import (
    AggregationMode,
    FrequencyBand,
    GridMap,
    MATERIAL_ATTENUATION,
    MAX_GRID_SIZE,
    MAX_POWER_DBM,
    MIN_GRID_SIZE,
    MIN_POWER_DBM,
    MapValidationError,
    MaterialType,
    SimulationParams,
    SimulationResult,
    Transmitter,
    VALID_MATERIAL_CODES,
    is_transmitter_allowed,
    validate_grid_map,
    validate_transmitters,
)
from .metrics import calculate_kpi
from .raytracing import bresenham_line_3d


class MultiWallEngine:
    """
    Silnik propagacji wewnątrzbudynkowej COST 231 Multi-Wall (Keenan-Motley).
    Obsługuje mapy 2D (pojedyncza kondygnacja) oraz 3D (wiele pięter z tłumieniem stropów).
    """

    MIN_DISTANCE_M = 1.0
    NO_SIGNAL_DBM = -120.0
    DEFAULT_FLOOR_HEIGHT_M = 3.0
    DEFAULT_FLOOR_MATERIAL = MaterialType.CONCRETE

    @staticmethod
    def _resolve_band(frequency: FrequencyBand | int) -> FrequencyBand:
        if isinstance(frequency, bool):
            raise MapValidationError("Nieprawidłowe pasmo częstotliwości.")
        try:
            return FrequencyBand(int(frequency))
        except (ValueError, TypeError) as exc:
            raise MapValidationError(
                f"Nieobsługiwane pasmo częstotliwości: {frequency}"
            ) from exc

    @staticmethod
    def _as_3d(matrix: np.ndarray) -> tuple[np.ndarray, bool]:
        if matrix.ndim == 2:
            return matrix[np.newaxis, :, :], True
        if matrix.ndim == 3:
            return matrix, False
        raise MapValidationError(
            f"Macierz mapy musi być 2D lub 3D, otrzymano {matrix.ndim}D."
        )

    def validate_inputs(
        self,
        grid_map: GridMap,
        transmitters: Sequence[Transmitter],
    ) -> None:
        """
        Dla 2D deleguje pełną walidację do src.model.validation.
        Dla 3D sprawdza tylko granice indeksów (do czasu rozszerzenia src/model o 3D).
        """
        matrix_3d, is_2d = self._as_3d(grid_map.matrix)
        if is_2d:
            validate_grid_map(grid_map)
            validate_transmitters(grid_map, list(transmitters))
            return

        # TODO: usunąć po dodaniu obsługi 3D w src/model/validation.py
        num_floors, rows, cols = matrix_3d.shape
        for tx in transmitters:
            tx_z = int(getattr(tx, "z", 0))
            if not (0 <= tx.x < cols and 0 <= tx.y < rows and 0 <= tx_z < num_floors):
                raise MapValidationError(
                    f"Nadajnik ({tx.x}, {tx.y}, z={tx_z}) poza granicami mapy "
                    f"{cols}x{rows}x{num_floors}."
                )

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
                continue  # pomijamy komórkę nadajnika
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
        floor_materials: Sequence[int] | None = getattr(
            grid_map, "floor_materials", None
        )

        if floor_materials is not None:
            return sum(
                attenuation_table[MaterialType(int(floor_materials[f]))]
                for f in range(low, high)
            )

        single_material = MaterialType(
            int(getattr(grid_map, "floor_material", self.DEFAULT_FLOOR_MATERIAL))
        )
        return (high - low) * attenuation_table[single_material]

    def simulate_single_transmitter(
        self,
        grid_map: GridMap,
        tx: Transmitter,
        params: SimulationParams,
        *,
        validate: bool = True,
    ) -> np.ndarray:
        """Wyznacza macierz RSSI [dBm] dla pojedynczego nadajnika (2D lub 3D)."""
        if validate:
            self.validate_inputs(grid_map, [tx])

        matrix_3d, is_2d = self._as_3d(grid_map.matrix)
        num_floors, height, width = matrix_3d.shape

        band = self._resolve_band(params.frequency_mhz)
        freq_mhz = float(band.value)
        attenuation_table = MATERIAL_ATTENUATION[band]
        floor_height_m = float(
            getattr(grid_map, "floor_height_m", self.DEFAULT_FLOOR_HEIGHT_M)
        )
        tx_z = int(getattr(tx, "z", 0))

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
        *,
        validate: bool = True,
    ) -> np.ndarray:
        """
        Wyznacza wynikową macierz RSSI [dBm] (2D lub 3D) z agregacją MAX lub SUM.
        """
        params = params or SimulationParams()
        self._resolve_band(params.frequency_mhz)
        if validate:
            self.validate_inputs(grid_map, transmitters)
        else:
            self._as_3d(grid_map.matrix)

        if not transmitters:
            return np.full(grid_map.matrix.shape, self.NO_SIGNAL_DBM, dtype=np.float64)

        maps = [
            self.simulate_single_transmitter(grid_map, tx, params, validate=False)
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
        band = self._resolve_band(params.frequency_mhz)
        rssi_matrix = self.compute_rssi_matrix(
            grid_map, transmitters, params, validate=True
        )
        kpi = calculate_kpi(grid_map, rssi_matrix, len(transmitters), params)

        if band == FrequencyBand.GHZ_2_4:
            assigner = ChannelAssigner(engine=self)
            conflicts = assigner.assign(grid_map, transmitters, validate=False)
        else:
            for tx in transmitters:
                tx.channel = None
            conflicts = 0

        return SimulationResult(
            rssi_matrix=rssi_matrix,
            kpi=kpi,
            channel_conflicts=conflicts,
        )
from __future__ import annotations

from collections.abc import Sequence
import math

from src.model import (
    FrequencyBand,
    GridMap,
    MATERIAL_ATTENUATION,
    MapValidationError,
    Transmitter,
)
from .engine import MultiWallEngine

CHANNELS_2_4_GHZ: tuple[int, ...] = (1, 6, 11)
DEFAULT_INTERFERENCE_THRESHOLD_DBM = -85.0


class ChannelAssigner:
    """
    Automatyczny przydział niepokrywających się kanałów 2.4 GHz {1, 6, 11}
    metodą zachłannego kolorowania grafu kolizji (Welsh-Powell).
    """

    def __init__(
        self,
        engine: MultiWallEngine | None = None,
        interference_threshold_dbm: float = DEFAULT_INTERFERENCE_THRESHOLD_DBM,
        channels: Sequence[int] = CHANNELS_2_4_GHZ,
    ) -> None:
        if not channels:
            raise ValueError("Pula dostępnych kanałów nie może być pusta.")
        self.engine = engine or MultiWallEngine()
        self.interference_threshold_dbm = interference_threshold_dbm
        self.channels = tuple(channels)

    def point_to_point_rssi_dbm(
        self,
        grid_map: GridMap,
        source: Transmitter,
        target: Transmitter,
    ) -> float:
        """
        Oblicza moc sygnału [dBm] odbieranego w pozycji nadajnika `target`
        od nadajnika `source` w paśmie 2.4 GHz (z uwzględnieniem ścian i stropów).
        """
        matrix_3d, _ = self.engine._as_3d(grid_map.matrix)
        num_floors, height, width = matrix_3d.shape

        src_z = int(getattr(source, "z", 0))
        dst_z = int(getattr(target, "z", 0))

        for label, x, y, z in (
            ("źródłowego", source.x, source.y, src_z),
            ("docelowego", target.x, target.y, dst_z),
        ):
            if not (0 <= x < width and 0 <= y < height and 0 <= z < num_floors):
                raise MapValidationError(
                    f"Współrzędne nadajnika {label} ({x}, {y}, z={z}) poza granicami mapy."
                )

        freq_mhz = float(FrequencyBand.GHZ_2_4.value)
        attenuation_table = MATERIAL_ATTENUATION[FrequencyBand.GHZ_2_4]
        floor_height_m = float(
            getattr(grid_map, "floor_height_m", self.engine.DEFAULT_FLOOR_HEIGHT_M)
        )

        dx_m = (target.x - source.x) * grid_map.cell_size_m
        dy_m = (target.y - source.y) * grid_map.cell_size_m
        dz_m = (dst_z - src_z) * floor_height_m
        distance_m = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)

        l_fs = self.engine.free_space_loss_db(distance_m, freq_mhz)
        l_walls = self.engine.wall_attenuation_db(
            matrix_3d,
            source.x,
            source.y,
            src_z,
            target.x,
            target.y,
            dst_z,
            attenuation_table,
        )
        l_floors = self.engine.floor_attenuation_db(
            grid_map, src_z, dst_z, attenuation_table
        )

        return source.power_dbm - (l_fs + l_walls + l_floors)

    def build_interference_graph(
        self,
        grid_map: GridMap,
        transmitters: Sequence[Transmitter],
    ) -> dict[int, set[int]]:
        """
        Buduje nieskierowany graf kolizji dla nadajników.
        Krawędź (i, j) dodawana jest, gdy poziom sygnału między AP przekracza próg zakłóceń.
        """
        n = len(transmitters)
        adjacency: dict[int, set[int]] = {i: set() for i in range(n)}

        for i in range(n):
            for j in range(i + 1, n):
                rssi_i_to_j = self.point_to_point_rssi_dbm(
                    grid_map, transmitters[i], transmitters[j]
                )
                rssi_j_to_i = self.point_to_point_rssi_dbm(
                    grid_map, transmitters[j], transmitters[i]
                )
                if max(rssi_i_to_j, rssi_j_to_i) > self.interference_threshold_dbm:
                    adjacency[i].add(j)
                    adjacency[j].add(i)

        return adjacency

    def assign(
        self,
        grid_map: GridMap,
        transmitters: Sequence[Transmitter],
        *,
        validate: bool = True,
    ) -> int:
        """
        Przydziela kanały z puli {1, 6, 11} bezpośrednio do pola `tx.channel`
        oraz zwraca liczbę nierozwiązywalnych konfliktów kanałowych.
        """
        if validate:
            self.engine.validate_inputs(grid_map, transmitters)

        n = len(transmitters)
        if n == 0:
            return 0

        adjacency = self.build_interference_graph(grid_map, transmitters)

        # Sortowanie malejąco po stopniu wierzchołka (heurystyka Welsh-Powell)
        order = sorted(range(n), key=lambda idx: (-len(adjacency[idx]), idx))
        assigned: dict[int, int] = {}

        for idx in order:
            neighbor_channels = [
                assigned[nb] for nb in adjacency[idx] if nb in assigned
            ]
            used_set = set(neighbor_channels)

            # Wybierz pierwszy wolny kanał z {1, 6, 11}
            free_channel = next(
                (ch for ch in self.channels if ch not in used_set),
                None,
            )

            if free_channel is not None:
                assigned[idx] = free_channel
            else:
                # Klika > 3: wybierz kanał używany przez najmniejszą liczbę sąsiadów
                assigned[idx] = min(
                    self.channels,
                    key=lambda ch: neighbor_channels.count(ch),
                )

        for idx, tx in enumerate(transmitters):
            tx.channel = assigned[idx]

        # Zlicz pary kolidujących sąsiadów, które musiały dostać ten sam kanał
        conflicts = sum(
            1
            for u in range(n)
            for v in adjacency[u]
            if u < v and assigned[u] == assigned[v]
        )
        return conflicts
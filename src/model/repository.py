import json
from pathlib import Path
import numpy as np

from src.model.contracts import FrequencyBand, GridMap, Transmitter
from src.model.validation import MapValidationError, validate_grid_map, validate_transmitters


def _parse_matrix(raw_matrix) -> np.ndarray:
    if not isinstance(raw_matrix, list) or not raw_matrix:
        raise MapValidationError("Pole 'matrix' musi być niepustą listą wierszy.")
    row_len = None
    for row in raw_matrix:
        if not isinstance(row, list) or not row:
            raise MapValidationError("Każdy wiersz w 'matrix' musi być niepustą listą.")
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            raise MapValidationError("Wszystkie wiersze macierzy muszą mieć taką samą długość.")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, int):
                raise MapValidationError("Komórki macierzy muszą być liczbami całkowitymi.")
    return np.array(raw_matrix, dtype=int)


def _parse_transmitter(item) -> Transmitter:
    if not isinstance(item, dict):
        raise MapValidationError("Każdy nadajnik w JSON musi być obiektem.")
    if "x" not in item or "y" not in item:
        raise MapValidationError("Nadajnik musi zawierać pola 'x' oraz 'y'.")

    x = item["x"]
    y = item["y"]
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, int) or not isinstance(y, int):
        raise MapValidationError("Współrzędne nadajnika 'x' i 'y' muszą być liczbami całkowitymi.")

    raw_power = item.get("power_dbm", 20.0)
    if isinstance(raw_power, bool) or not isinstance(raw_power, (int, float)):
        raise MapValidationError("Pole 'power_dbm' nadajnika musi być liczbą.")

    raw_freq = item.get("frequency_mhz", int(FrequencyBand.GHZ_2_4))
    if isinstance(raw_freq, bool) or not isinstance(raw_freq, int):
        raise MapValidationError("Pole 'frequency_mhz' nadajnika musi być liczbą całkowitą.")
    try:
        frequency = FrequencyBand(raw_freq)
    except ValueError as exc:
        raise MapValidationError(f"Nieobsługiwane pasmo częstotliwości: {raw_freq}.") from exc

    channel = item.get("channel")
    if channel is not None and (isinstance(channel, bool) or not isinstance(channel, int)):
        raise MapValidationError("Pole 'channel' nadajnika musi być liczbą całkowitą lub null.")

    return Transmitter(
        x=x,
        y=y,
        power_dbm=float(raw_power),
        frequency_mhz=frequency,
        channel=channel,
    )


class MapRepository:
    @staticmethod
    def save(
        path: str | Path,
        grid_map: GridMap,
        transmitters: list[Transmitter] | None = None,
        strict_size: bool = False,
    ) -> Path:
        tx_list = list(transmitters) if transmitters is not None else []
        validate_grid_map(grid_map, strict_size=strict_size)
        validate_transmitters(grid_map, tx_list)

        serialized_tx = []
        for tx in tx_list:
            entry = {
                "x": int(tx.x),
                "y": int(tx.y),
                "power_dbm": float(tx.power_dbm),
                "frequency_mhz": int(tx.frequency_mhz),
            }
            if tx.channel is not None:
                entry["channel"] = int(tx.channel)
            serialized_tx.append(entry)

        payload = {
            "name": grid_map.name,
            "cell_size_m": float(grid_map.cell_size_m),
            "matrix": grid_map.matrix.astype(int).tolist(),
            "transmitters": serialized_tx,
        }

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @staticmethod
    def load(path: str | Path, strict_size: bool = False) -> tuple[GridMap, list[Transmitter]]:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku mapy: {source}")

        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MapValidationError(f"Nieprawidłowy format JSON w pliku: {source}") from exc

        if not isinstance(data, dict):
            raise MapValidationError("Plik mapy musi zawierać obiekt JSON.")

        if "matrix" not in data:
            raise MapValidationError("Brak wymaganego pola 'matrix' w pliku mapy.")

        matrix = _parse_matrix(data["matrix"])

        raw_cell_size = data.get("cell_size_m", 0.5)
        if isinstance(raw_cell_size, bool) or not isinstance(raw_cell_size, (int, float)):
            raise MapValidationError("Pole 'cell_size_m' musi być liczbą.")

        raw_name = data.get("name", source.stem)
        if not isinstance(raw_name, str):
            raise MapValidationError("Pole 'name' musi być tekstem.")

        grid_map = GridMap(
            matrix=matrix,
            cell_size_m=float(raw_cell_size),
            name=raw_name,
        )
        validate_grid_map(grid_map, strict_size=strict_size)

        raw_transmitters = data.get("transmitters", [])
        if not isinstance(raw_transmitters, list):
            raise MapValidationError("Pole 'transmitters' musi być listą.")

        transmitters = [_parse_transmitter(item) for item in raw_transmitters]
        validate_transmitters(grid_map, transmitters)

        return grid_map, transmitters

    @staticmethod
    def list_maps(directory: str | Path) -> list[Path]:
        folder = Path(directory)
        if not folder.exists() or not folder.is_dir():
            return []
        return sorted(folder.glob("*.json"))
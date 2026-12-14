import math
import numpy as np

from src.model.contracts import FrequencyBand, GRID_SIZE, GridMap, MaterialType, Transmitter
from src.model.materials import is_transmitter_allowed

MIN_GRID_SIZE = 6
MAX_GRID_SIZE = 60
MIN_POWER_DBM = -10.0
MAX_POWER_DBM = 40.0
VALID_MATERIAL_CODES = tuple(int(m) for m in MaterialType)


class MapValidationError(ValueError):
    pass


def validate_grid_map(grid_map: GridMap, strict_size: bool = False) -> None:
    if not isinstance(grid_map, GridMap):
        raise MapValidationError("Oczekiwano obiektu GridMap.")

    matrix = grid_map.matrix
    if not isinstance(matrix, np.ndarray):
        raise MapValidationError("Macierz mapy musi być tablicą numpy.")

    if matrix.ndim != 2:
        raise MapValidationError(f"Macierz mapy musi być 2D, otrzymano {matrix.ndim}D.")

    rows, cols = matrix.shape
    if strict_size:
        if rows != GRID_SIZE or cols != GRID_SIZE:
            raise MapValidationError(
                f"Wymagany rozmiar mapy to {GRID_SIZE}x{GRID_SIZE}, otrzymano {cols}x{rows}."
            )
    else:
        if not (MIN_GRID_SIZE <= rows <= MAX_GRID_SIZE and MIN_GRID_SIZE <= cols <= MAX_GRID_SIZE):
            raise MapValidationError(
                f"Rozmiar mapy musi mieścić się w zakresie {MIN_GRID_SIZE}-{MAX_GRID_SIZE}."
            )

    if matrix.dtype == np.bool_ or not np.issubdtype(matrix.dtype, np.integer):
        raise MapValidationError("Macierz mapy musi zawierać liczby całkowite.")

    if not np.isin(matrix, VALID_MATERIAL_CODES).all():
        raise MapValidationError("Macierz zawiera nieprawidłowe kody materiałów (dozwolone 0-3).")

    if isinstance(grid_map.cell_size_m, bool) or not isinstance(grid_map.cell_size_m, (int, float)):
        raise MapValidationError("Skala komórki musi być liczbą.")

    if not math.isfinite(grid_map.cell_size_m) or grid_map.cell_size_m <= 0:
        raise MapValidationError("Skala komórki musi być większa od zera.")

    if not isinstance(grid_map.name, str) or not grid_map.name.strip():
        raise MapValidationError("Nazwa mapy nie może być pusta.")


def validate_transmitter(grid_map: GridMap, tx: Transmitter) -> None:
    if not isinstance(tx, Transmitter):
        raise MapValidationError("Oczekiwano obiektu Transmitter.")

    if isinstance(tx.x, bool) or isinstance(tx.y, bool) or not isinstance(tx.x, int) or not isinstance(tx.y, int):
        raise MapValidationError("Współrzędne nadajnika muszą być liczbami całkowitymi.")

    rows, cols = grid_map.matrix.shape
    if not (0 <= tx.x < cols and 0 <= tx.y < rows):
        raise MapValidationError(
            f"Nadajnik ({tx.x}, {tx.y}) znajduje się poza granicami siatki {cols}x{rows}."
        )

    cell_value = int(grid_map.matrix[tx.y, tx.x])
    if not is_transmitter_allowed(cell_value):
        raise MapValidationError(
            f"Nie można postawić nadajnika na ścianie w punkcie ({tx.x}, {tx.y})."
        )

    if isinstance(tx.power_dbm, bool) or not isinstance(tx.power_dbm, (int, float)):
        raise MapValidationError("Moc nadawania musi być liczbą.")

    if not math.isfinite(tx.power_dbm) or not (MIN_POWER_DBM <= tx.power_dbm <= MAX_POWER_DBM):
        raise MapValidationError(
            f"Moc nadawania musi mieścić się w zakresie [{MIN_POWER_DBM}, {MAX_POWER_DBM}] dBm."
        )

    if isinstance(tx.frequency_mhz, bool):
        raise MapValidationError("Nieprawidłowe pasmo częstotliwości.")

    try:
        FrequencyBand(int(tx.frequency_mhz))
    except (ValueError, TypeError) as exc:
        raise MapValidationError("Nieobsługiwane pasmo częstotliwości.") from exc

    if tx.channel is not None:
        if isinstance(tx.channel, bool) or not isinstance(tx.channel, int) or tx.channel <= 0:
            raise MapValidationError("Numer kanału musi być dodatnią liczbą całkowitą.")


def validate_transmitters(grid_map: GridMap, transmitters: list[Transmitter]) -> None:
    seen = set()
    for tx in transmitters:
        validate_transmitter(grid_map, tx)
        pos = (tx.x, tx.y)
        if pos in seen:
            raise MapValidationError(f"Zduplikowana pozycja nadajnika w punkcie ({tx.x}, {tx.y}).")
        seen.add(pos)


def can_place_transmitter(
    grid_map: GridMap,
    x: int,
    y: int,
    transmitters: list[Transmitter] | None = None,
) -> bool:
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, int) or not isinstance(y, int):
        return False
    if grid_map.matrix.ndim != 2:
        return False
    rows, cols = grid_map.matrix.shape
    if not (0 <= x < cols and 0 <= y < rows):
        return False
    if not is_transmitter_allowed(int(grid_map.matrix[y, x])):
        return False
    if transmitters is not None:
        for tx in transmitters:
            if tx.x == x and tx.y == y:
                return False
    return True
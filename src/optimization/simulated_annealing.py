from dataclasses import dataclass
import math
import random
from typing import Callable, List, Sequence, Tuple
import numpy as np

Coord = Tuple[int, int]
EvalFn = Callable[[np.ndarray, Sequence[Coord]], Tuple[float, float, float]]


@dataclass
class SAResult:
    best_positions: List[Coord]
    best_score: float
    coverage_pct: float
    dead_zone_pct: float
    mean_rssi: float
    history_scores: List[float]
    history_coverage: List[float]
    history_temperatures: List[float]


class SimulatedAnnealingOptimizer:
    """Globalna optymalizacja rozmieszczenia N nadajników metodą Symulowanego Wyżarzania."""

    def __init__(
        self,
        evaluate_fn: EvalFn,
        initial_temp: float = 100.0,
        cooling_rate: float = 0.985,
        min_temp: float = 0.1,
        max_iterations: int = 300,
        rssi_weight: float = 0.1,
        seed: int | None = 42,
    ) -> None:
        self.evaluate_fn = evaluate_fn
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
        self.max_iterations = max_iterations
        self.rssi_weight = rssi_weight
        self.rng = random.Random(seed)

    def _objective(self, cov_pct: float, dead_pct: float, mean_rssi: float) -> float:
        """Funkcja celu (maksymalizowana): pokrycie + kara za martwe strefy + waga średniego RSSI."""
        # Normalizacja mean_rssi z przedziału ok. [-100, -30] do wartości dodatnich
        rssi_norm = max(0.0, mean_rssi + 100.0)
        return cov_pct - 0.5 * dead_pct + self.rssi_weight * rssi_norm

    @staticmethod
    def _free_cells(grid: np.ndarray) -> List[Coord]:
        height, width = grid.shape
        return [
            (x, y)
            for y in range(height)
            for x in range(width)
            if grid[y, x] == 0
        ]

    def optimize(self, grid: np.ndarray, num_transmitters: int) -> SAResult:
        free_cells = self._free_cells(grid)
        if num_transmitters <= 0:
            raise ValueError("Liczba nadajników N musi być większa od 0.")
        if len(free_cells) < num_transmitters:
            raise ValueError("Za mało wolnych komórek na mapie dla zadanej liczby nadajników.")

        # Losowa konfiguracja startowa
        current_pos: List[Coord] = self.rng.sample(free_cells, num_transmitters)
        curr_cov, curr_dead, curr_rssi = self.evaluate_fn(grid, current_pos)
        curr_score = self._objective(curr_cov, curr_dead, curr_rssi)

        best_pos = list(current_pos)
        best_metrics = (curr_cov, curr_dead, curr_rssi)
        best_score = curr_score

        history_scores: List[float] = [curr_score]
        history_coverage: List[float] = [curr_cov]
        history_temperatures: List[float] = [self.initial_temp]

        temp = self.initial_temp

        for _ in range(self.max_iterations):
            if temp < self.min_temp:
                break

            # Losowy ruch jednego z nadajników na inne wolne pole
            idx = self.rng.randrange(num_transmitters)
            occupied = set(current_pos)
            available = [c for c in free_cells if c not in occupied]
            if not available:
                break

            new_pos = list(current_pos)
            new_pos[idx] = self.rng.choice(available)

            new_cov, new_dead, new_rssi = self.evaluate_fn(grid, new_pos)
            new_score = self._objective(new_cov, new_dead, new_rssi)

            delta = new_score - curr_score
            # Lepsze zawsze akceptowane; gorsze z prawdopodobieństwem exp(delta / T)
            if delta >= 0 or self.rng.random() < math.exp(delta / temp):
                current_pos = new_pos
                curr_score = new_score
                curr_cov, curr_dead, curr_rssi = new_cov, new_dead, new_rssi

                if new_score > best_score:
                    best_pos = list(new_pos)
                    best_score = new_score
                    best_metrics = (new_cov, new_dead, new_rssi)

            history_scores.append(best_score)
            history_coverage.append(best_metrics[0])
            history_temperatures.append(temp)

            temp *= self.cooling_rate

        return SAResult(
            best_positions=best_pos,
            best_score=best_score,
            coverage_pct=best_metrics[0],
            dead_zone_pct=best_metrics[1],
            mean_rssi=best_metrics[2],
            history_scores=history_scores,
            history_coverage=history_coverage,
            history_temperatures=history_temperatures,
        )

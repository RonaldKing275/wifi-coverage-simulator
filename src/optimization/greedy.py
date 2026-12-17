from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple
import numpy as np

Coord = Tuple[int, int]  # (x, y) -> w macierzy grid[y, x]
EvalFn = Callable[[np.ndarray, Sequence[Coord]], Tuple[float, float, float]]
# EvalFn(grid, transmitters) -> (coverage_pct, dead_zone_pct, mean_rssi)


@dataclass
class GreedyResult:
    best_position: Coord
    coverage_pct: float
    dead_zone_pct: float
    mean_rssi: float
    dead_zone_reduction_pct: float
    all_transmitters: List[Coord]


class GreedyOptimizer:
    """Algorytm zachłanny dobierający optymalną lokalizację kolejnego nadajnika (AP)."""

    def __init__(self, evaluate_fn: EvalFn) -> None:
        self.evaluate_fn = evaluate_fn

    @staticmethod
    def get_valid_candidates(
        grid: np.ndarray, existing_transmitters: Sequence[Coord]
    ) -> List[Coord]:
        """Zwraca wszystkie wolne komórki (kod 0) niezajęte przez istniejące nadajniki."""
        occupied = set(existing_transmitters)
        height, width = grid.shape
        candidates: List[Coord] = []
        for y in range(height):
            for x in range(width):
                if grid[y, x] == 0 and (x, y) not in occupied:
                    candidates.append((x, y))
        return candidates

    def suggest_next_transmitter(
        self,
        grid: np.ndarray,
        existing_transmitters: Sequence[Coord],
        step: int = 1,
    ) -> GreedyResult:
        """
        Znajduje najlepszą lokalizację kolejnego nadajnika.
        step > 1 pozwala przyspieszyć skanowanie (sprawdza co step-tą komórkę).
        """
        base_cov, base_dead, base_mean = self.evaluate_fn(grid, existing_transmitters)
        candidates = self.get_valid_candidates(grid, existing_transmitters)
        if not candidates:
            raise ValueError("Brak wolnych komórek na mapie do postawienia nadajnika.")

        if step > 1:
            candidates = candidates[::step]

        best_pos: Coord | None = None
        best_metrics = (base_cov, base_dead, base_mean)
        best_score = (float("-inf"), float("-inf"), float("-inf"))

        for cand in candidates:
            trial_tx = list(existing_transmitters) + [cand]
            cov, dead, mean_rssi = self.evaluate_fn(grid, trial_tx)

            # Priorytet: 1) największa redukcja martwych stref, 2) wyższe pokrycie, 3) wyższy średni RSSI
            dead_reduction = base_dead - dead
            score = (round(dead_reduction, 6), round(cov, 6), mean_rssi)

            if score > best_score:
                best_score = score
                best_pos = cand
                best_metrics = (cov, dead, mean_rssi)

        assert best_pos is not None
        cov, dead, mean_rssi = best_metrics
        return GreedyResult(
            best_position=best_pos,
            coverage_pct=cov,
            dead_zone_pct=dead,
            mean_rssi=mean_rssi,
            dead_zone_reduction_pct=max(0.0, base_dead - dead),
            all_transmitters=list(existing_transmitters) + [best_pos],
        )

    def place_n_transmitters(
        self, grid: np.ndarray, n: int, step: int = 1
    ) -> List[GreedyResult]:
        """Sekwencyjnie rozmieszcza N nadajników i zwraca historię kroków."""
        tx_list: List[Coord] = []
        history: List[GreedyResult] = []
        for _ in range(n):
            res = self.suggest_next_transmitter(grid, tx_list, step=step)
            history.append(res)
            tx_list = res.all_transmitters
        return history

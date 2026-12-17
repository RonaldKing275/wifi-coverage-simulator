import csv
from dataclasses import dataclass, asdict
from pathlib import Path
import time
from typing import List
import numpy as np

from .greedy import GreedyOptimizer, EvalFn
from .simulated_annealing import SimulatedAnnealingOptimizer


@dataclass
class BenchmarkRow:
    map_name: str
    method: str
    num_transmitters: int
    coverage_pct: float
    dead_zone_pct: float
    mean_rssi: float
    elapsed_sec: float
    positions: str


class BenchmarkRunner:
    """Porównuje algorytm zachłanny i Symulowane Wyżarzanie oraz eksportuje wyniki do CSV."""

    def __init__(self, evaluate_fn: EvalFn) -> None:
        self.evaluate_fn = evaluate_fn

    def run_comparison(
        self,
        grid: np.ndarray,
        num_transmitters: int,
        map_name: str = "mapa",
        sa_iterations: int = 300,
        seed: int = 42,
        convergence_csv_path: str | Path | None = None,
    ) -> List[BenchmarkRow]:
        results: List[BenchmarkRow] = []

        # 1. Greedy
        greedy = GreedyOptimizer(self.evaluate_fn)
        t0 = time.perf_counter()
        greedy_history = greedy.place_n_transmitters(grid, num_transmitters)
        greedy_time = time.perf_counter() - t0
        last_g = greedy_history[-1]
        results.append(
            BenchmarkRow(
                map_name=map_name,
                method="Greedy",
                num_transmitters=num_transmitters,
                coverage_pct=round(last_g.coverage_pct, 2),
                dead_zone_pct=round(last_g.dead_zone_pct, 2),
                mean_rssi=round(last_g.mean_rssi, 2),
                elapsed_sec=round(greedy_time, 4),
                positions=str(last_g.all_transmitters),
            )
        )

        # 2. Simulated Annealing
        sa = SimulatedAnnealingOptimizer(
            self.evaluate_fn, max_iterations=sa_iterations, seed=seed
        )
        t1 = time.perf_counter()
        sa_res = sa.optimize(grid, num_transmitters)
        sa_time = time.perf_counter() - t1
        results.append(
            BenchmarkRow(
                map_name=map_name,
                method="SimulatedAnnealing",
                num_transmitters=num_transmitters,
                coverage_pct=round(sa_res.coverage_pct, 2),
                dead_zone_pct=round(sa_res.dead_zone_pct, 2),
                mean_rssi=round(sa_res.mean_rssi, 2),
                elapsed_sec=round(sa_time, 4),
                positions=str(sa_res.best_positions),
            )
        )

        if convergence_csv_path is not None:
            self.export_convergence_csv(
                sa_res.history_scores,
                sa_res.history_coverage,
                sa_res.history_temperatures,
                convergence_csv_path,
            )

        return results

    @staticmethod
    def export_results_csv(rows: List[BenchmarkRow], output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(BenchmarkRow.__dataclass_fields__.keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    @staticmethod
    def export_convergence_csv(
        scores: List[float],
        coverage: List[float],
        temperatures: List[float],
        output_path: str | Path,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "best_score", "best_coverage_pct", "temperature"])
            for i, (s, c, t) in enumerate(zip(scores, coverage, temperatures)):
                writer.writerow([i, round(s, 4), round(c, 2), round(t, 4)])

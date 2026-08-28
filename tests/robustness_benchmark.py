from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raman_solver import RamanSolver, SolverConfig  # noqa: E402


def stress_design(
    sample_count: int, seed: int, power_low: float, power_high: float
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    wavelength_low = np.array([1240, 1330, 1400, 1425, 1440, 1455, 1490], dtype=float)
    wavelength_high = np.array([1290, 1390, 1440, 1455, 1470, 1490, 1520], dtype=float)
    wavelengths = rng.uniform(wavelength_low, wavelength_high, size=(sample_count, 7))
    powers = np.exp(
        rng.uniform(np.log(power_low), np.log(power_high), size=(sample_count, 7))
    )
    operating_rows = np.arange(sample_count) % 3 == 0
    operating_low = np.array([1.0, 0.05, 0.15, 0.10, 0.10, 0.08, 0.015])
    operating_high = np.array([2.0, 0.30, 0.65, 0.40, 0.30, 0.15, 0.095])
    powers[operating_rows] = rng.uniform(
        operating_low, operating_high, size=(operating_rows.sum(), 7)
    )
    if sample_count >= 8:
        rows = np.arange(7, sample_count, 11)
        powers[rows, rows % 7] = 0.0
    return wavelengths, powers


def configured(seconds: float, evaluations: int) -> SolverConfig:
    config = SolverConfig.from_file(ROOT / "configs" / "default.toml")
    payload = config.to_dict()
    payload["shooting"]["robust_fallback"] = True
    payload["shooting"]["max_function_evaluations"] = evaluations
    payload["runtime"]["max_sample_seconds"] = seconds
    payload["runtime"]["fail_fast"] = False
    payload["runtime"]["return_best_on_failure"] = False
    return SolverConfig.from_mapping(payload)


def run(
    sample_count: int,
    seed: int,
    seconds: float,
    evaluations: int,
    workers: int,
    power_low: float,
    power_high: float,
) -> dict:
    wavelengths, powers = stress_design(sample_count, seed, power_low, power_high)
    result = RamanSolver(configured(seconds, evaluations)).solve_batch(
        wavelengths, powers, backend="cpu", workers=workers
    )
    failed = np.flatnonzero(~result.converged)
    reasons = Counter(str(result.termination_reason[index]) for index in failed)
    return {
        "sample_count": sample_count,
        "seed": seed,
        "max_sample_seconds": seconds,
        "max_function_evaluations": evaluations,
        "workers": workers,
        "power_low_w": power_low,
        "power_high_w": power_high,
        "summary": result.summary(),
        "failed_indices": failed.tolist(),
        "failed_termination_reasons": dict(sorted(reasons.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exercise bounded shooting over a deterministic stress design."
    )
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--evaluations", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--power-low", type=float, default=1.0e-10)
    parser.add_argument("--power-high", type=float, default=0.8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.samples,
                args.seed,
                args.seconds,
                args.evaluations,
                args.workers,
                args.power_low,
                args.power_high,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

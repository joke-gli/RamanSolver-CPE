from __future__ import annotations

import argparse
import json
import sys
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
    # Broad but physically useful powers: normal cases plus difficult dynamic ranges.
    powers = np.exp(
        rng.uniform(np.log(power_low), np.log(power_high), size=(sample_count, 7))
    )
    normal = np.arange(sample_count) % 3 == 0
    normal_low = np.array([1.0, 0.05, 0.15, 0.10, 0.10, 0.08, 0.015])
    normal_high = np.array([2.0, 0.30, 0.65, 0.40, 0.30, 0.15, 0.095])
    powers[normal] = rng.uniform(normal_low, normal_high, size=(normal.sum(), 7))
    # Exercise zero-power handling without creating an artificial singular Jacobian.
    if sample_count >= 8:
        rows = np.arange(7, sample_count, 11)
        powers[rows, rows % 7] = 0.0
    return wavelengths, powers


def configured(*, robust: bool, seconds: float, primary_evaluations: int) -> SolverConfig:
    base = SolverConfig.from_file(ROOT / "configs" / "default.toml")
    payload = base.to_dict()
    payload["shooting"]["robust_fallback"] = robust
    payload["shooting"]["max_function_evaluations"] = (
        primary_evaluations * 2 if robust else primary_evaluations
    )
    payload["shooting"]["primary_evaluation_fraction"] = 0.5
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
    primary = RamanSolver(configured(robust=False, seconds=seconds, primary_evaluations=evaluations)).solve_batch(
        wavelengths, powers, backend="cpu", workers=workers
    )
    robust = RamanSolver(configured(robust=True, seconds=seconds, primary_evaluations=evaluations)).solve_batch(
        wavelengths, powers, backend="cpu", workers=workers
    )
    improved = np.flatnonzero(robust.converged & ~primary.converged)
    regressed = np.flatnonzero(primary.converged & ~robust.converged)
    both = primary.converged & robust.converged
    max_gain_difference = (
        float(np.max(np.abs(primary.gain_db[both] - robust.gain_db[both])))
        if both.any()
        else None
    )
    return {
        "sample_count": sample_count,
        "seed": seed,
        "max_sample_seconds": seconds,
        "primary_function_evaluations": evaluations,
        "robust_total_function_evaluations": evaluations * 2,
        "workers": workers,
        "power_low_w": power_low,
        "power_high_w": power_high,
        "primary": primary.summary(),
        "robust": robust.summary(),
        "newly_converged_indices": improved.tolist(),
        "regressed_indices": regressed.tolist(),
        "both_converged_gain_max_abs_difference_db": max_gain_difference,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare primary and two-stage bounded shooting.")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--evaluations", type=int, default=256)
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

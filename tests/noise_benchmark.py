from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raman_solver import PumpConfiguration, RamanSolver, SolverConfig  # noqa: E402
from raman_solver.noise import compute_noise_numpy  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark bounded ASE/DRS/NF post-processing")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "tests" / "data" / "matlab_reference_case.json",
    )
    parser.add_argument(
        "--legacy-mat",
        type=Path,
        default=ROOT / "tests" / "matlab" / "legacy_noise_audit.mat",
    )
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    config = SolverConfig.from_file(ROOT / "configs" / "default.toml")
    solver = RamanSolver(config)
    pumps = PumpConfiguration.backward(reference["wavelength_nm"], reference["power_w"])
    baseline = solver.solve(pumps)
    bias, matrix = solver._main_rate_system(pumps)
    initial = np.concatenate((baseline.pump_launch_power_w, solver.signal_input_power_w))
    wavelength = np.concatenate((pumps.backward_wavelength_nm, solver.signal_wavelength_nm))
    noise_config = config.with_noise(
        calculate_ase=True,
        calculate_drs=True,
        calculate_nf=True,
    ).noise

    times = []
    noise = None
    for _ in range(max(1, args.repeat)):
        started = time.perf_counter()
        noise = compute_noise_numpy(
            config=noise_config,
            bias=bias,
            matrix=matrix,
            initial_power_w=initial,
            wavelength_nm=wavelength,
            signal_start=pumps.backward_count,
            length_m=config.fiber.length_m,
            rayleigh_per_m=config.fiber.gamma,
            signal_output_power_w=baseline.signal_output_power_w,
            pump_off_output_power_w=solver._pump_off_power_w,
            signal_input_power_w=solver.signal_input_power_w,
        )
        times.append(time.perf_counter() - started)

    legacy_seconds = None
    if args.legacy_mat.is_file():
        from scipy.io import loadmat

        legacy = loadmat(args.legacy_mat, squeeze_me=True)
        legacy_seconds = float(np.asarray(legacy["ase_elapsed_seconds"]).reshape(-1)[0])
    median = float(np.median(times))
    payload = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeat": len(times),
        "new_ase_drs_nf_median_seconds": median,
        "new_minimum_seconds": float(np.min(times)),
        "new_maximum_seconds": float(np.max(times)),
        "legacy_matlab_ase_only_seconds": legacy_seconds,
        "legacy_to_new_speedup": (
            None if legacy_seconds is None else legacy_seconds / median
        ),
        "ase_forward_psd_min_w_per_hz": float(
            np.min(noise.ase_forward_psd_w_per_hz)
        ),
        "ase_forward_psd_max_w_per_hz": float(
            np.max(noise.ase_forward_psd_w_per_hz)
        ),
        "nf_min_db": float(np.min(noise.noise_figure_db)),
        "nf_max_db": float(np.max(noise.noise_figure_db)),
        "drs_to_signal_min_db": float(np.min(noise.drs_to_signal_db)),
        "drs_to_signal_max_db": float(np.max(noise.drs_to_signal_db)),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

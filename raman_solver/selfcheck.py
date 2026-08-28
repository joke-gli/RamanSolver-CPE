from __future__ import annotations

from typing import Any

import numpy as np

from .config import SolverConfig
from .solver import RamanSolver

EXAMPLE_WAVELENGTHS_NM = np.array(
    [
        1266.8883,
        1358.1908,
        1435.6361,
        1440.1204,
        1455.8704,
        1469.6014,
        1506.7535,
    ],
    dtype=np.float64,
)
EXAMPLE_POWERS_W = np.array(
    [
        1.3809972,
        0.14294079,
        0.32639858,
        0.28060567,
        0.16425169,
        0.12048778,
        0.05447641,
    ],
    dtype=np.float64,
)


def run_self_check(config: SolverConfig | None = None) -> dict[str, Any]:
    """Exercise deterministic and noise invariants without external outputs."""
    solver = RamanSolver(config)
    gain_only = solver.solve_backward(EXAMPLE_WAVELENGTHS_NM, EXAMPLE_POWERS_W)
    complete = solver.solve_backward(
        EXAMPLE_WAVELENGTHS_NM,
        EXAMPLE_POWERS_W,
        calculations=["gain", "ase", "drs", "nf"],
    )
    noise = complete.noise
    checks = {
        "gain_run_converged": bool(gain_only.converged),
        "complete_run_converged": bool(complete.converged),
        "boundary_residual_within_tolerance": bool(
            gain_only.shooting_error < solver.config.shooting.tolerance
            and complete.shooting_error < solver.config.shooting.tolerance
        ),
        "finite_positive_signal_output": bool(
            np.isfinite(complete.signal_output_power_w).all()
            and (complete.signal_output_power_w > 0.0).all()
        ),
        "finite_gain_spectrum": bool(np.isfinite(complete.gain_db).all()),
        "deterministic_outputs_unchanged_by_noise": bool(
            np.array_equal(gain_only.gain_db, complete.gain_db)
            and np.array_equal(
                gain_only.pump_launch_power_w, complete.pump_launch_power_w
            )
            and gain_only.shooting_error == complete.shooting_error
        ),
        "noise_outputs_present": bool(noise is not None),
        "finite_noise_outputs": bool(
            noise is not None
            and np.isfinite(noise.ase_forward_psd_w_per_hz).all()
            and np.isfinite(noise.double_rayleigh_forward_power_w).all()
            and np.isfinite(noise.noise_figure_db).all()
        ),
        "nonnegative_ase_and_drs": bool(
            noise is not None
            and (noise.ase_forward_psd_w_per_hz >= 0.0).all()
            and (noise.double_rayleigh_forward_power_w >= 0.0).all()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "diagnostics": {
            "signal_points": int(solver.config.signal.count),
            "pump_count": int(EXAMPLE_WAVELENGTHS_NM.size),
            "shooting_residual_w": float(complete.shooting_error),
            "shooting_tolerance_w": float(solver.config.shooting.tolerance),
            "shooting_method": complete.metadata.get("shooting_method"),
            "function_evaluations": int(
                complete.metadata.get("function_evaluations", 0)
            ),
        },
    }

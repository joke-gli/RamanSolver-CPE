from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import SolverConfig
from .models import PumpConfiguration, make_json_safe
from .solver import RamanSolver

DEFAULT_CONFIG = Path(__file__).resolve().parent / "data" / "default.toml"


class SingleSolveRequest(BaseModel):
    backward_wavelength_nm: list[float] = Field(default_factory=list)
    backward_power_w: list[float] = Field(default_factory=list)
    forward_wavelength_nm: list[float] = Field(default_factory=list)
    forward_power_w: list[float] = Field(default_factory=list)
    calculations: list[str] | None = None


class BatchSolveRequest(BaseModel):
    wavelength_nm: list[list[float]]
    power_w: list[list[float]]
    backend: str = "cpu"
    workers: int = 0
    batch_size: int = 256
    calculations: list[str] | None = None


@lru_cache(maxsize=1)
def get_solver() -> RamanSolver:
    config_path = Path(os.environ.get("RAMAN_SOLVER_CONFIG", DEFAULT_CONFIG))
    return RamanSolver(SolverConfig.from_file(config_path))


app = FastAPI(
    title="RamanSolve Fast API",
    version="0.3.0",
    description="MATLAB-compatible Raman gain solver with optional ASE, DRS and NF.",
)


@app.get("/health")
def health() -> dict:
    solver = get_solver()
    return {
        "status": "ok",
        "signal_points": solver.config.signal.count,
        "fiber_length_m": solver.config.fiber.length_m,
        "default_dtype": solver.config.runtime.dtype,
    }


@app.post("/solve")
def solve(request: SingleSolveRequest) -> dict:
    try:
        pumps = PumpConfiguration(
            backward_wavelength_nm=request.backward_wavelength_nm,
            backward_power_w=request.backward_power_w,
            forward_wavelength_nm=request.forward_wavelength_nm,
            forward_power_w=request.forward_power_w,
        )
        return get_solver().solve(
            pumps, calculations=request.calculations
        ).to_dict(json_safe=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/batch")
def batch(request: BatchSolveRequest) -> dict:
    try:
        result = get_solver().solve_batch(
            request.wavelength_nm,
            request.power_w,
            backend=request.backend,
            workers=request.workers,
            batch_size=request.batch_size,
            calculations=request.calculations,
        )
        payload = {
            "summary": result.summary(),
            "signal_wavelength_nm": result.signal_wavelength_nm.tolist(),
            "gain_db": result.gain_db.tolist(),
            "pump_launch_power_w": result.pump_launch_power_w.tolist(),
            "shooting_error": result.shooting_error.tolist(),
            "shooting_iterations": result.shooting_iterations.tolist(),
            "converged": result.converged.tolist(),
            "errors": result.errors,
        }
        for name in (
            "reference_bandwidth_hz",
            "ase_forward_psd_w_per_hz",
            "ase_backward_psd_w_per_hz",
            "ase_forward_power_w",
            "ase_backward_power_w",
            "single_rayleigh_backward_power_w",
            "double_rayleigh_forward_power_w",
            "noise_figure_db",
            "effective_noise_figure_db",
            "span_noise_figure_db",
            "ase_osnr_db",
            "drs_to_signal_db",
        ):
            values = getattr(result, name)
            if values is not None:
                payload[name] = values.tolist()
        return make_json_safe(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"{type(exc).__name__}: {exc}") from exc

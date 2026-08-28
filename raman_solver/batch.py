from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import SolverConfig


@dataclass
class BatchSimulationResult:
    signal_wavelength_nm: np.ndarray
    gain_db: np.ndarray
    pump_launch_power_w: np.ndarray
    shooting_error: np.ndarray
    shooting_iterations: np.ndarray
    converged: np.ndarray
    elapsed_seconds: float
    backend: str
    per_sample_seconds: np.ndarray
    errors: list[str | None]
    reference_bandwidth_hz: np.ndarray | None = None
    ase_forward_psd_w_per_hz: np.ndarray | None = None
    ase_backward_psd_w_per_hz: np.ndarray | None = None
    ase_forward_power_w: np.ndarray | None = None
    ase_backward_power_w: np.ndarray | None = None
    single_rayleigh_backward_power_w: np.ndarray | None = None
    double_rayleigh_forward_power_w: np.ndarray | None = None
    noise_figure_db: np.ndarray | None = None
    effective_noise_figure_db: np.ndarray | None = None
    span_noise_figure_db: np.ndarray | None = None
    ase_osnr_db: np.ndarray | None = None
    drs_to_signal_db: np.ndarray | None = None

    def to_frame(self, source: pd.DataFrame | None = None) -> pd.DataFrame:
        payload: dict[str, Any] = {}
        if source is not None:
            for column in source.columns:
                payload[str(column)] = source[column].to_numpy()
        for index in range(self.gain_db.shape[1]):
            payload[f"gain{index + 1}"] = self.gain_db[:, index]
        for index in range(self.pump_launch_power_w.shape[1]):
            payload[f"launch_power{index + 1}"] = self.pump_launch_power_w[:, index]
        optional_spectra = (
            ("ase_psd", self.ase_forward_psd_w_per_hz),
            ("ase_backward_psd", self.ase_backward_psd_w_per_hz),
            ("ase_power", self.ase_forward_power_w),
            ("ase_backward_power", self.ase_backward_power_w),
            ("srb_power", self.single_rayleigh_backward_power_w),
            ("drs_power", self.double_rayleigh_forward_power_w),
            ("nf", self.noise_figure_db),
            ("effective_nf", self.effective_noise_figure_db),
            ("span_nf", self.span_noise_figure_db),
            ("ase_osnr", self.ase_osnr_db),
            ("drs_to_signal", self.drs_to_signal_db),
        )
        for prefix, values in optional_spectra:
            if values is None:
                continue
            for index in range(values.shape[1]):
                payload[f"{prefix}{index + 1}"] = values[:, index]
        payload["shooting_error"] = self.shooting_error
        payload["shooting_iterations"] = self.shooting_iterations
        payload["converged"] = self.converged
        payload["status"] = [
            "converged"
            if ok
            else ("timeout" if "timeout" in (message or "").lower() else "failed")
            for ok, message in zip(self.converged, self.errors, strict=True)
        ]
        payload["sample_seconds"] = self.per_sample_seconds
        payload["error_message"] = [value or "" for value in self.errors]
        return pd.DataFrame(payload)

    def summary(self) -> dict[str, Any]:
        finite = np.isfinite(self.gain_db).all(axis=1)
        finite_shooting_error = self.shooting_error[np.isfinite(self.shooting_error)]
        reasons: dict[str, int] = {}
        for converged, message in zip(self.converged, self.errors, strict=True):
            if converged:
                continue
            key = message or "unknown_failure"
            reasons[key] = reasons.get(key, 0) + 1
        return {
            "sample_count": len(self.gain_db),
            "signal_count": self.gain_db.shape[1],
            "backend": self.backend,
            "elapsed_seconds": self.elapsed_seconds,
            "samples_per_second": len(self.gain_db) / max(self.elapsed_seconds, 1e-12),
            "converged_count": int(self.converged.sum()),
            "converged_rate": float(self.converged.mean()) if len(self.converged) else 0.0,
            "failed_count": int((~self.converged).sum()),
            "timeout_count": sum(
                1 for value in self.errors if "timeout" in (value or "").lower()
            ),
            "finite_output_count": int(finite.sum()),
            "ase_calculated": self.ase_forward_power_w is not None,
            "drs_calculated": self.double_rayleigh_forward_power_w is not None,
            "nf_calculated": self.noise_figure_db is not None,
            "reference_bandwidth_hz_min": (
                None
                if self.reference_bandwidth_hz is None
                else float(np.min(self.reference_bandwidth_hz))
            ),
            "reference_bandwidth_hz_max": (
                None
                if self.reference_bandwidth_hz is None
                else float(np.max(self.reference_bandwidth_hz))
            ),
            "maximum_shooting_error": (
                float(np.max(finite_shooting_error))
                if len(finite_shooting_error)
                else None
            ),
            "failure_reasons": reasons,
        }


def _solve_numpy_chunk_impl(
    config_payload: dict[str, Any],
    start_index: int,
    wavelengths: np.ndarray,
    powers: np.ndarray,
):
    from .solver import RamanSolver

    config = SolverConfig.from_mapping(config_payload, base_dir=Path.cwd())
    solver = RamanSolver(config)
    count = len(wavelengths)
    signal_count = config.signal.count
    pump_count = wavelengths.shape[1]
    gains = np.full((count, signal_count), np.nan, dtype=np.float64)
    launches = np.full((count, pump_count), np.nan, dtype=np.float64)
    shooting_error = np.full(count, np.nan, dtype=np.float64)
    iterations = np.zeros(count, dtype=np.int64)
    converged = np.zeros(count, dtype=bool)
    seconds = np.zeros(count, dtype=np.float64)
    errors: list[str | None] = [None] * count
    noise_fields = (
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
    )
    noise_payload: dict[str, np.ndarray | None] = {name: None for name in noise_fields}
    reference_bandwidth: np.ndarray | None = None
    for index in range(count):
        started = time.perf_counter()
        try:
            result = solver.solve_backward(wavelengths[index], powers[index])
            gains[index] = result.gain_db
            launches[index] = result.pump_launch_power_w
            shooting_error[index] = result.shooting_error
            iterations[index] = result.shooting_iterations
            converged[index] = result.converged
            if result.noise is not None:
                reference_bandwidth = result.noise.reference_bandwidth_hz.copy()
                for name in noise_fields:
                    values = getattr(result.noise, name)
                    if values is None:
                        continue
                    if noise_payload[name] is None:
                        noise_payload[name] = np.full(
                            (count, signal_count), np.nan, dtype=np.float64
                        )
                    noise_payload[name][index] = values
            if not result.converged:
                errors[index] = str(
                    result.metadata.get("termination_reason", "shooting_not_converged")
                )
        except Exception as exc:  # keep per-row failure information for long jobs
            if config.runtime.fail_fast:
                raise
            errors[index] = f"{type(exc).__name__}: {exc}"
        seconds[index] = time.perf_counter() - started
    return (
        start_index,
        gains,
        launches,
        shooting_error,
        iterations,
        converged,
        seconds,
        errors,
        reference_bandwidth,
        noise_payload,
    )


def _solve_numpy_chunk(
    config_payload: dict[str, Any],
    start_index: int,
    wavelengths: np.ndarray,
    powers: np.ndarray,
):
    """Keep each process to one BLAS thread; samples provide the parallelism."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - optional optimization
        return _solve_numpy_chunk_impl(config_payload, start_index, wavelengths, powers)
    with threadpool_limits(limits=1):
        return _solve_numpy_chunk_impl(config_payload, start_index, wavelengths, powers)


def solve_backward_batch(
    config: SolverConfig,
    wavelength_nm: np.ndarray,
    power_w: np.ndarray,
    *,
    backend: str | None = None,
    workers: int | None = None,
    batch_size: int | None = None,
    calculations: Iterable[str] | None = None,
) -> BatchSimulationResult:
    if calculations is not None:
        selected = {str(name).strip().lower() for name in calculations}
        unknown = selected - {"gain", "ase", "drs", "nf"}
        if unknown:
            raise ValueError(f"Unknown calculation items: {sorted(unknown)}")
        config = config.with_noise(
            calculate_ase="ase" in selected,
            calculate_drs="drs" in selected,
            calculate_nf="nf" in selected,
        )
    wavelengths = np.asarray(wavelength_nm, dtype=np.float64)
    powers = np.asarray(power_w, dtype=np.float64)
    if wavelengths.ndim != 2 or powers.shape != wavelengths.shape:
        raise ValueError("wavelength_nm and power_w must be equally shaped [samples, pumps] arrays.")
    if wavelengths.shape[0] == 0 or wavelengths.shape[1] == 0:
        raise ValueError("Batch input must contain at least one sample and one pump.")
    if not np.isfinite(wavelengths).all() or not np.isfinite(powers).all():
        raise ValueError("Batch input contains NaN or infinite values.")
    if np.any(wavelengths <= 0) or np.any(powers < 0):
        raise ValueError("Wavelengths must be positive and powers non-negative.")
    if workers is not None and workers < 0:
        raise ValueError("workers must be non-negative; use 0 for automatic selection.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive.")
    backend = (backend or config.runtime.backend).lower()
    started = time.perf_counter()

    if backend in {"torch", "cuda"}:
        from .core_torch import TorchBatchSolver

        device = config.runtime.device
        if backend == "cuda" and device == "auto":
            device = "cuda:0"
        torch_config = config.with_runtime(backend="torch", device=device)
        solver = TorchBatchSolver(torch_config)
        chunk_size = max(1, batch_size or config.runtime.batch_size)
        sample_count, pump_count = wavelengths.shape
        signal_count = config.signal.count
        gains = np.full((sample_count, signal_count), np.nan, dtype=np.float64)
        launches = np.full((sample_count, pump_count), np.nan, dtype=np.float64)
        shooting_error = np.full(sample_count, np.nan, dtype=np.float64)
        iterations = np.zeros(sample_count, dtype=np.int64)
        converged = np.zeros(sample_count, dtype=bool)
        per_sample = np.zeros(sample_count, dtype=np.float64)
        errors: list[str | None] = [None] * sample_count
        torch_noise_names = (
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
        )
        torch_noise: dict[str, np.ndarray | None] = {
            name: None for name in torch_noise_names
        }
        reference_bandwidth_holder: list[np.ndarray | None] = [None]

        def solve_torch_range(start: int, stop: int) -> None:
            try:
                chunk = solver.solve_backward_batch(
                    wavelengths[start:stop], powers[start:stop]
                )
                gains[start:stop] = chunk.gain_db
                launches[start:stop] = chunk.pump_launch_power_w
                shooting_error[start:stop] = chunk.shooting_error
                iterations[start:stop] = chunk.shooting_iterations
                converged[start:stop] = chunk.converged
                per_sample[start:stop] = chunk.elapsed_seconds / max(stop - start, 1)
                if chunk.reference_bandwidth_hz is not None:
                    reference_bandwidth_holder[0] = chunk.reference_bandwidth_hz
                for name in torch_noise_names:
                    values = getattr(chunk, name)
                    if values is None:
                        continue
                    if torch_noise[name] is None:
                        torch_noise[name] = np.full(
                            (sample_count, signal_count), np.nan, dtype=np.float64
                        )
                    torch_noise[name][start:stop] = values
                for local, ok in enumerate(chunk.converged):
                    if not ok:
                        errors[start + local] = "torch_shooting_not_converged"
            except Exception as exc:
                # Bisect bad/OOM chunks so one pathological sample cannot discard peers.
                if stop - start > 1:
                    middle = start + (stop - start) // 2
                    solve_torch_range(start, middle)
                    solve_torch_range(middle, stop)
                    return
                errors[start] = f"{type(exc).__name__}: {exc}"

        for start in range(0, sample_count, chunk_size):
            solve_torch_range(start, min(start + chunk_size, sample_count))

        failed_indices = np.flatnonzero(~converged)
        fallback_count = 0
        if config.shooting.robust_fallback and len(failed_indices):
            fallback_config = config.with_runtime(
                backend="numpy", device="auto", fail_fast=False
            )
            fallback = solve_backward_batch(
                fallback_config,
                wavelengths[failed_indices],
                powers[failed_indices],
                backend="numpy",
                workers=1,
                batch_size=1,
            )
            for local, global_index in enumerate(failed_indices):
                per_sample[global_index] += fallback.per_sample_seconds[local]
                iterations[global_index] += fallback.shooting_iterations[local]
                shooting_error[global_index] = fallback.shooting_error[local]
                launches[global_index] = fallback.pump_launch_power_w[local]
                if fallback.converged[local]:
                    gains[global_index] = fallback.gain_db[local]
                    converged[global_index] = True
                    errors[global_index] = None
                    fallback_count += 1
                    if fallback.reference_bandwidth_hz is not None:
                        reference_bandwidth_holder[0] = fallback.reference_bandwidth_hz
                    for name in torch_noise_names:
                        values = getattr(fallback, name)
                        if values is None:
                            continue
                        if torch_noise[name] is None:
                            torch_noise[name] = np.full(
                                (sample_count, signal_count), np.nan, dtype=np.float64
                            )
                        torch_noise[name][global_index] = values[local]
                else:
                    errors[global_index] = (
                        f"{errors[global_index] or 'torch_failed'}; "
                        f"numpy_fallback={fallback.errors[local] or 'not_converged'}"
                    )
        return BatchSimulationResult(
            signal_wavelength_nm=solver.signal_wavelength.detach().cpu().numpy(),
            gain_db=gains,
            pump_launch_power_w=launches,
            shooting_error=shooting_error,
            shooting_iterations=iterations,
            converged=converged,
            elapsed_seconds=time.perf_counter() - started,
            backend=(
                f"torch:{solver.device}:{str(solver.dtype).removeprefix('torch.')}"
                f"+numpy_fallback:{fallback_count}"
            ),
            per_sample_seconds=per_sample,
            errors=errors,
            reference_bandwidth_hz=reference_bandwidth_holder[0],
            **torch_noise,
        )

    if backend not in {"numpy", "cpu"}:
        raise ValueError(f"Unsupported batch backend: {backend}")
    requested_workers = config.runtime.workers if workers is None else workers
    if requested_workers <= 0:
        # Avoid spawning dozens of processes by surprise on large workstations.
        # Users can still request a larger explicit value after benchmarking.
        requested_workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    requested_workers = min(requested_workers, max(len(wavelengths), 1))
    chunk_size = max(1, batch_size or max(1, len(wavelengths) // (requested_workers * 4)))
    jobs = [
        (start, wavelengths[start : start + chunk_size], powers[start : start + chunk_size])
        for start in range(0, len(wavelengths), chunk_size)
    ]
    payload = config.with_runtime(backend="numpy").to_dict()
    if requested_workers == 1:
        outputs = [_solve_numpy_chunk(payload, *job) for job in jobs]
    else:
        outputs = []
        with ProcessPoolExecutor(max_workers=requested_workers) as executor:
            futures = [executor.submit(_solve_numpy_chunk, payload, *job) for job in jobs]
            for future in as_completed(futures):
                outputs.append(future.result())
    outputs.sort(key=lambda item: item[0])
    gains = np.concatenate([item[1] for item in outputs])
    launches = np.concatenate([item[2] for item in outputs])
    shooting_error = np.concatenate([item[3] for item in outputs])
    iterations = np.concatenate([item[4] for item in outputs])
    converged = np.concatenate([item[5] for item in outputs])
    per_sample = np.concatenate([item[6] for item in outputs])
    errors = [message for item in outputs for message in item[7]]
    reference_bandwidth = next((item[8] for item in outputs if item[8] is not None), None)
    noise_payload: dict[str, np.ndarray | None] = {}
    noise_names = outputs[0][9].keys()
    for name in noise_names:
        available = any(item[9][name] is not None for item in outputs)
        if not available:
            noise_payload[name] = None
            continue
        chunks = []
        for item in outputs:
            values = item[9][name]
            if values is None:
                values = np.full((len(item[1]), config.signal.count), np.nan)
            chunks.append(values)
        noise_payload[name] = np.concatenate(chunks)
    signal_wavelength = np.linspace(
        config.signal.wavelength_start_nm,
        config.signal.wavelength_stop_nm,
        config.signal.count,
        dtype=np.float64,
    )
    return BatchSimulationResult(
        signal_wavelength_nm=signal_wavelength,
        gain_db=gains,
        pump_launch_power_w=launches,
        shooting_error=shooting_error,
        shooting_iterations=iterations,
        converged=converged,
        elapsed_seconds=time.perf_counter() - started,
        backend=f"numpy:{requested_workers}_processes",
        per_sample_seconds=per_sample,
        errors=errors,
        reference_bandwidth_hz=reference_bandwidth,
        **noise_payload,
    )


def infer_pump_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    wavelength_indices = {
        int(match.group(1))
        for column in frame.columns
        if (match := re.fullmatch(r"lambda([1-9]\d*)", str(column)))
    }
    power_indices = {
        int(match.group(1))
        for column in frame.columns
        if (match := re.fullmatch(r"power([1-9]\d*)", str(column)))
    }
    if not wavelength_indices and not power_indices:
        raise ValueError("Input must contain lambda1..lambdaN and power1..powerN columns.")
    if wavelength_indices != power_indices:
        raise ValueError(
            "Every lambdaN column must have exactly one matching powerN column."
        )
    expected = set(range(1, max(wavelength_indices) + 1))
    if wavelength_indices != expected:
        raise ValueError("Pump columns must be consecutive from lambda1/power1.")
    wavelengths = [f"lambda{index}" for index in sorted(wavelength_indices)]
    powers = [f"power{index}" for index in sorted(power_indices)]
    return wavelengths, powers

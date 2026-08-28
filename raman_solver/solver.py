from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import NoiseConfig, SolverConfig
from .core_numpy import (
    ShootingConvergenceError,
    build_pump_only_triangular_system,
    integrate_endpoint_numpy,
    shoot_backward_numpy,
)
from .models import IntegrationStats, PumpConfiguration, SimulationResult
from .noise import compute_noise_numpy
from .profiles import PhysicalProfiles, build_rate_system


class RamanSolver:
    """User-facing Raman solver.

    The default NumPy backend follows the active MATLAB chain:
    createsignals -> smf_other -> shootbb -> nrk1 -> on/off gain.
    """

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.config = config or SolverConfig.default()
        self.config.validate()
        self.profiles = PhysicalProfiles.load(self.config)
        signal = self.config.signal
        self.signal_wavelength_nm = np.linspace(
            signal.wavelength_start_nm,
            signal.wavelength_stop_nm,
            signal.count,
            dtype=np.float64,
        )
        self.signal_input_power_w = np.full(signal.count, signal.input_power_w, dtype=np.float64)
        signal_bias, signal_matrix, _ = build_rate_system(
            self.signal_wavelength_nm,
            np.ones(signal.count, dtype=np.float64),
            self.profiles,
            keff=self.config.fiber.keff,
        )
        self._pump_off_power_w, self._baseline_stats = integrate_endpoint_numpy(
            signal_bias,
            signal_matrix,
            self.signal_input_power_w,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=0,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> RamanSolver:
        return cls(SolverConfig.from_file(path))

    def _main_rate_system(self, pumps: PumpConfiguration) -> tuple[np.ndarray, np.ndarray]:
        wavelengths = np.concatenate(
            (
                pumps.forward_wavelength_nm,
                pumps.backward_wavelength_nm,
                self.signal_wavelength_nm,
            )
        )
        direction = np.concatenate(
            (
                np.ones(pumps.forward_count, dtype=np.float64),
                -np.ones(pumps.backward_count, dtype=np.float64),
                np.ones(self.config.signal.count, dtype=np.float64),
            )
        )
        bias, matrix, _ = build_rate_system(
            wavelengths,
            direction,
            self.profiles,
            keff=self.config.fiber.keff,
        )
        return bias, matrix

    def _noise_config(self, calculations: Iterable[str] | None) -> NoiseConfig:
        if calculations is None:
            return self.config.noise
        selected = {str(name).strip().lower() for name in calculations}
        allowed = {"gain", "ase", "drs", "nf"}
        unknown = selected - allowed
        if unknown:
            raise ValueError(f"Unknown calculation items: {sorted(unknown)}")
        return replace(
            self.config.noise,
            calculate_ase="ase" in selected,
            calculate_drs="drs" in selected,
            calculate_nf="nf" in selected,
        )

    def _backward_pump_max(
        self, pumps: PumpConfiguration, *, deadline: float | None = None
    ) -> tuple[np.ndarray, IntegrationStats]:
        count = pumps.backward_count
        bias, matrix, _ = build_rate_system(
            pumps.backward_wavelength_nm,
            np.ones(count, dtype=np.float64),
            self.profiles,
            keff=self.config.fiber.keff,
        )
        tri_bias, tri_matrix, tri_initial, endpoints = build_pump_only_triangular_system(
            bias,
            matrix,
            pumps.backward_power_w,
        )
        result, stats = integrate_endpoint_numpy(
            tri_bias,
            tri_matrix,
            tri_initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=0,
            deadline=deadline,
        )
        return result[endpoints], stats

    def _initial_backward_scale(
        self,
        pumps: PumpConfiguration,
        pump_max_w: np.ndarray,
        *,
        deadline: float | None = None,
    ) -> tuple[np.ndarray, IntegrationStats]:
        count = pumps.backward_count
        wavelengths = np.concatenate((pumps.backward_wavelength_nm, self.signal_wavelength_nm))
        bias, matrix, _ = build_rate_system(
            wavelengths,
            np.ones(len(wavelengths), dtype=np.float64),
            self.profiles,
            keff=self.config.fiber.keff,
        )
        initial = np.concatenate((pumps.backward_power_w, self.signal_input_power_w))
        endpoint, stats = integrate_endpoint_numpy(
            bias,
            matrix,
            initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=count,
            deadline=deadline,
        )
        return endpoint[:count] / pump_max_w, stats

    def solve(
        self,
        pumps: PumpConfiguration | None = None,
        *,
        backward_wavelength_nm: Any | None = None,
        backward_power_w: Any | None = None,
        forward_wavelength_nm: Any | None = None,
        forward_power_w: Any | None = None,
        calculations: Iterable[str] | None = None,
    ) -> SimulationResult:
        if pumps is None:
            pumps = PumpConfiguration(
                forward_wavelength_nm=[] if forward_wavelength_nm is None else forward_wavelength_nm,
                forward_power_w=[] if forward_power_w is None else forward_power_w,
                backward_wavelength_nm=[] if backward_wavelength_nm is None else backward_wavelength_nm,
                backward_power_w=[] if backward_power_w is None else backward_power_w,
            )
        start_time = time.perf_counter()
        noise_config = self._noise_config(calculations)
        deadline = (
            start_time + self.config.runtime.max_sample_seconds
            if self.config.runtime.max_sample_seconds > 0.0
            else None
        )
        original_backward_count = pumps.backward_count
        active_backward = pumps.backward_power_w > 0.0
        inactive_backward_count = int((~active_backward).sum())
        if inactive_backward_count:
            pumps = PumpConfiguration(
                forward_wavelength_nm=pumps.forward_wavelength_nm,
                forward_power_w=pumps.forward_power_w,
                backward_wavelength_nm=pumps.backward_wavelength_nm[active_backward],
                backward_power_w=pumps.backward_power_w[active_backward],
            )
        aggregate = IntegrationStats()
        main_bias, main_matrix = self._main_rate_system(pumps)
        forward_count = pumps.forward_count
        backward_count = pumps.backward_count
        signal_start = forward_count + backward_count

        if backward_count:
            pump_max, stats = self._backward_pump_max(pumps, deadline=deadline)
            aggregate.add(stats)
            initial_scale, stats = self._initial_backward_scale(
                pumps, pump_max, deadline=deadline
            )
            aggregate.add(stats)

            def evaluate_backward_endpoint(launch_power: np.ndarray):
                initial = np.concatenate(
                    (pumps.forward_power_w, launch_power, self.signal_input_power_w)
                )
                endpoint, local_stats = integrate_endpoint_numpy(
                    main_bias,
                    main_matrix,
                    initial,
                    self.config.fiber.length_m,
                    self.config.integrator,
                    error_start=signal_start,
                    deadline=deadline,
                )
                return endpoint[forward_count:signal_start], local_stats

            shooting = shoot_backward_numpy(
                target_backward_power_w=pumps.backward_power_w,
                pump_max_w=pump_max,
                initial_scale=initial_scale,
                evaluate_backward_endpoint=evaluate_backward_endpoint,
                config=self.config.shooting,
                deadline=deadline,
            )
            aggregate.add(shooting.stats)
            if not shooting.converged and self.config.runtime.fail_fast:
                raise ShootingConvergenceError(
                    f"Backward shooting failed after {shooting.iterations} iterations; "
                    f"residual={shooting.error:.6e}."
                )
            launch_power = shooting.launch_power_w
            shooting_error = shooting.error
            shooting_iterations = shooting.iterations
            converged = shooting.converged
            shooting_method = shooting.method
            termination_reason = shooting.termination_reason
            function_evaluations = shooting.function_evaluations
            fallback_used = shooting.fallback_used
            timed_out = shooting.timed_out
        else:
            launch_power = np.empty(0, dtype=np.float64)
            shooting_error = 0.0
            shooting_iterations = 0
            converged = True
            shooting_method = "none"
            termination_reason = "no_active_backward_pumps"
            function_evaluations = 0
            fallback_used = False
            timed_out = False

        expanded_launch = np.zeros(original_backward_count, dtype=np.float64)
        if backward_count:
            expanded_launch[active_backward] = launch_power
        if not converged and not self.config.runtime.return_best_on_failure:
            nan_signal = np.full(self.config.signal.count, np.nan, dtype=np.float64)
            return SimulationResult(
                signal_wavelength_nm=self.signal_wavelength_nm.copy(),
                gain_db=nan_signal.copy(),
                signal_output_power_w=nan_signal,
                pump_launch_power_w=expanded_launch,
                shooting_error=shooting_error,
                shooting_iterations=shooting_iterations,
                converged=False,
                elapsed_seconds=time.perf_counter() - start_time,
                backend="numpy",
                integration_stats=aggregate,
                noise=None,
                metadata={
                    "forward_pump_count": forward_count,
                    "backward_pump_count": original_backward_count,
                    "inactive_backward_pump_count": inactive_backward_count,
                    "fiber_length_m": self.config.fiber.length_m,
                    "integrator_tolerance": self.config.integrator.tolerance,
                    "shooting_tolerance": self.config.shooting.tolerance,
                    "shooting_method": shooting_method,
                    "termination_reason": termination_reason,
                    "function_evaluations": function_evaluations,
                    "fallback_used": fallback_used,
                    "timed_out": timed_out,
                    "requested_calculations": [
                        "gain",
                        *(
                            ["ase"] if noise_config.calculate_ase else []
                        ),
                        *(
                            ["drs"] if noise_config.calculate_drs else []
                        ),
                        *(
                            ["nf"] if noise_config.calculate_nf else []
                        ),
                    ],
                },
            )

        initial = np.concatenate((pumps.forward_power_w, launch_power, self.signal_input_power_w))
        endpoint, stats = integrate_endpoint_numpy(
            main_bias,
            main_matrix,
            initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=signal_start,
            deadline=deadline,
        )
        aggregate.add(stats)
        signal_output = endpoint[signal_start:]
        gain_db = 10.0 * np.log10(signal_output / self._pump_off_power_w)
        all_wavelengths = np.concatenate(
            (
                pumps.forward_wavelength_nm,
                pumps.backward_wavelength_nm,
                self.signal_wavelength_nm,
            )
        )
        noise = compute_noise_numpy(
            config=noise_config,
            bias=main_bias,
            matrix=main_matrix,
            initial_power_w=initial,
            wavelength_nm=all_wavelengths,
            signal_start=signal_start,
            length_m=self.config.fiber.length_m,
            rayleigh_per_m=self.config.fiber.gamma,
            signal_output_power_w=signal_output,
            pump_off_output_power_w=self._pump_off_power_w,
            signal_input_power_w=self.signal_input_power_w,
            deadline=deadline,
        )
        return SimulationResult(
            signal_wavelength_nm=self.signal_wavelength_nm.copy(),
            gain_db=gain_db,
            signal_output_power_w=signal_output,
            pump_launch_power_w=expanded_launch,
            shooting_error=shooting_error,
            shooting_iterations=shooting_iterations,
            converged=converged,
            elapsed_seconds=time.perf_counter() - start_time,
            backend="numpy",
            integration_stats=aggregate,
            noise=noise,
            metadata={
                "forward_pump_count": forward_count,
                "backward_pump_count": original_backward_count,
                "inactive_backward_pump_count": inactive_backward_count,
                "fiber_length_m": self.config.fiber.length_m,
                "integrator_tolerance": self.config.integrator.tolerance,
                "shooting_tolerance": self.config.shooting.tolerance,
                "shooting_method": shooting_method,
                "termination_reason": termination_reason,
                "function_evaluations": function_evaluations,
                "fallback_used": fallback_used,
                "timed_out": timed_out,
                "requested_calculations": [
                    "gain",
                    *(["ase"] if noise_config.calculate_ase else []),
                    *(["drs"] if noise_config.calculate_drs else []),
                    *(["nf"] if noise_config.calculate_nf else []),
                ],
            },
        )

    def solve_backward(
        self,
        wavelength_nm: Any,
        power_w: Any,
        *,
        calculations: Iterable[str] | None = None,
    ) -> SimulationResult:
        return self.solve(
            PumpConfiguration.backward(wavelength_nm=wavelength_nm, power_w=power_w),
            calculations=calculations,
        )

    def solve_many(
        self,
        wavelengths_nm: Iterable[Any],
        powers_w: Iterable[Any],
        *,
        calculations: Iterable[str] | None = None,
    ) -> list[SimulationResult]:
        return [
            self.solve_backward(
                wavelength_nm=wavelength,
                power_w=power,
                calculations=calculations,
            )
            for wavelength, power in zip(wavelengths_nm, powers_w, strict=True)
        ]

    def solve_batch(
        self,
        wavelengths_nm: Any,
        powers_w: Any,
        *,
        backend: str | None = None,
        workers: int | None = None,
        batch_size: int | None = None,
        calculations: Iterable[str] | None = None,
    ):
        """Solve a backward-pump dataset using CPU processes or a torch/CUDA batch."""
        from .batch import solve_backward_batch

        return solve_backward_batch(
            self.config,
            np.asarray(wavelengths_nm, dtype=np.float64),
            np.asarray(powers_w, dtype=np.float64),
            backend=backend,
            workers=workers,
            batch_size=batch_size,
            calculations=calculations,
        )

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import SolverConfig
from .models import SPEED_OF_LIGHT_NM_HZ
from .noise_torch import compute_noise_torch
from .profiles import PhysicalProfiles

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


@dataclass
class TorchIntegrationStats:
    accepted_steps: torch.Tensor
    rejected_steps: torch.Tensor
    rate_evaluations: torch.Tensor


@dataclass
class TorchBatchResult:
    wavelength_nm: np.ndarray
    gain_db: np.ndarray
    pump_launch_power_w: np.ndarray
    shooting_error: np.ndarray
    shooting_iterations: np.ndarray
    converged: np.ndarray
    function_evaluations: np.ndarray
    elapsed_seconds: float
    device: str
    dtype: str
    accepted_steps: np.ndarray
    rejected_steps: np.ndarray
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
    noise_profile_endpoint_error: np.ndarray | None = None


def require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for the torch/CUDA backend.")
    return torch


def resolve_device(name: str) -> torch.device:
    module = require_torch()
    if name == "auto":
        return module.device("cuda:0" if module.cuda.is_available() else "cpu")
    device = module.device(name)
    if device.type == "cuda" and not module.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def resolve_dtype(name: str):
    module = require_torch()
    return module.float64 if name == "float64" else module.float32


def linear_interp_extrap_torch(x, xp, fp):
    module = require_torch()
    flat = x.reshape(-1)
    indices = module.searchsorted(xp, flat, right=False)
    left = (indices - 1).clamp(0, len(xp) - 2)
    right = left + 1
    ratio = (flat - xp[left]) / (xp[right] - xp[left])
    values = fp[left] + ratio * (fp[right] - fp[left])
    return values.reshape(x.shape)


def build_rate_system_torch(wavelength_nm, direction, profiles, *, keff: float):
    module = require_torch()
    frequency = SPEED_OF_LIGHT_NM_HZ / wavelength_nm
    attenuation_db = linear_interp_extrap_torch(
        wavelength_nm,
        profiles["attenuation_x"],
        profiles["attenuation_y"],
    )
    attenuation = attenuation_db * 1.0e-4 * module.log(
        module.tensor(10.0, dtype=wavelength_nm.dtype, device=wavelength_nm.device)
    )
    differences = (frequency[:, :, None] - frequency[:, None, :]).abs()
    gr = linear_interp_extrap_torch(differences, profiles["raman_x"], profiles["raman_y"])
    gr = module.where(differences >= profiles["cutoff"], module.zeros_like(gr), gr)
    fi = frequency[:, :, None]
    fj = frequency[:, None, :]
    coupling = module.zeros_like(gr)
    coupling = module.where(fj > fi, gr / keff, coupling)
    coupling = module.where(fj < fi, -(fi / fj) * gr / keff, coupling)
    bias = direction * (-attenuation)
    matrix = direction[:, :, None] * coupling
    return bias, matrix


def _batch_rate(power, bias, matrix):
    return bias + torch.bmm(matrix, power.unsqueeze(2)).squeeze(2)


def integrate_endpoint_torch(
    bias,
    matrix,
    initial_power,
    length_m: float,
    config,
    *,
    error_start: int = 0,
):
    """Batched adaptive multiplicative RKF integration with independent steps."""
    module = require_torch()
    power = initial_power.clone()
    batch = len(power)
    device = power.device
    dtype = power.dtype
    z = module.zeros(batch, dtype=dtype, device=device)
    h = module.full((batch,), float(config.initial_step_m), dtype=dtype, device=device)
    accepted = module.zeros(batch, dtype=module.int64, device=device)
    rejected = module.zeros(batch, dtype=module.int64, device=device)
    evaluations = module.zeros(batch, dtype=module.int64, device=device)
    finished = module.zeros(batch, dtype=module.bool, device=device)
    epsilon = module.finfo(dtype).eps * max(float(length_m), 1.0)
    maximum_attempts = config.max_steps + config.max_rejected_steps

    for _ in range(maximum_attempts):
        if bool(finished.all()):
            return power, TorchIntegrationStats(accepted, rejected, evaluations)
        active_indices = (~finished).nonzero(as_tuple=False).squeeze(1)
        p = power[active_indices]
        local_bias = bias[active_indices]
        local_matrix = matrix[active_indices]
        remaining = float(length_m) - z[active_indices]
        local_h = module.minimum(h[active_indices], remaining)

        k1 = local_h[:, None] * _batch_rate(p, local_bias, local_matrix)
        k2 = local_h[:, None] * _batch_rate(p * module.exp(k1 / 4.0), local_bias, local_matrix)
        k3 = local_h[:, None] * _batch_rate(
            p * module.exp(3.0 * k1 / 32.0 + 9.0 * k2 / 32.0), local_bias, local_matrix
        )
        k4 = local_h[:, None] * _batch_rate(
            p * module.exp(1932.0 * k1 / 2197.0 - 7200.0 * k2 / 2197.0 + 7296.0 * k3 / 2197.0),
            local_bias,
            local_matrix,
        )
        k5 = local_h[:, None] * _batch_rate(
            p * module.exp(439.0 * k1 / 216.0 - 8.0 * k2 + 3680.0 * k3 / 513.0 - 845.0 * k4 / 4104.0),
            local_bias,
            local_matrix,
        )
        k6 = local_h[:, None] * _batch_rate(
            p
            * module.exp(
                -8.0 * k1 / 27.0
                + 2.0 * k2
                - 3544.0 * k3 / 2565.0
                + 1859.0 * k4 / 4104.0
                - 11.0 * k5 / 40.0
            ),
            local_bias,
            local_matrix,
        )
        estimated = p * module.exp(
            16.0 * k1 / 135.0
            + 6656.0 * k3 / 12825.0
            + 28561.0 * k4 / 56430.0
            - 9.0 * k5 / 50.0
            + 2.0 * k6 / 55.0
        )
        next_power = p * module.exp(
            25.0 * k1 / 216.0 + 1408.0 * k3 / 2565.0 + 2197.0 * k4 / 4104.0 - k5 / 5.0
        )
        finite_rows = module.isfinite(next_power).all(dim=1) & module.isfinite(
            estimated
        ).all(dim=1)
        fatal_nonfinite = (~finite_rows) & (local_h <= config.minimum_step_m)
        if bool(fatal_nonfinite.any()):
            raise RuntimeError(
                "Non-finite power persisted at the minimum torch RKF step."
            )
        local_error = module.linalg.vector_norm(
            estimated[:, error_start:] - next_power[:, error_start:], dim=1
        )
        local_error = module.where(
            finite_rows, local_error, module.full_like(local_error, float("inf"))
        )
        accept = finite_rows & (
            (local_h <= config.minimum_step_m)
            | (local_error < config.tolerance)
        )
        accept_indices = active_indices[accept]
        reject_indices = active_indices[~accept]
        evaluations[active_indices] += 6

        if len(accept_indices):
            accepted_h = local_h[accept]
            power[accept_indices] = next_power[accept]
            z[accept_indices] += accepted_h
            accepted[accept_indices] += 1
            h[accept_indices] = module.where(
                accepted_h <= config.minimum_step_m,
                module.full_like(accepted_h, config.minimum_step_m),
                accepted_h,
            )
            done = (float(length_m) - z[accept_indices]) <= epsilon
            finished[accept_indices[done]] = True
        if len(reject_indices):
            reject_error = local_error[~accept].clamp_min(module.finfo(dtype).tiny)
            proposed = (
                config.safety
                * (config.tolerance / reject_error).pow(config.error_exponent)
                * local_h[~accept]
            )
            h[reject_indices] = module.where(
                module.isfinite(proposed) & (proposed > 0.0),
                proposed,
                module.full_like(proposed, config.minimum_step_m),
            )
            rejected[reject_indices] += 1
        if bool((rejected > config.max_rejected_steps).any()):
            raise RuntimeError("Torch integration exceeded max_rejected_steps.")
        if bool((accepted > config.max_steps).any()):
            raise RuntimeError("Torch integration exceeded max_steps.")
    raise RuntimeError("Torch integration exceeded its adaptive-attempt limit.")


def triangular_system_torch(backward_bias, backward_matrix, backward_power):
    module = require_torch()
    batch, count = backward_power.shape
    total = count * (count + 1) // 2
    bias = module.zeros((batch, total), dtype=backward_power.dtype, device=backward_power.device)
    matrix = module.zeros((batch, total, total), dtype=backward_power.dtype, device=backward_power.device)
    initial = module.zeros((batch, total), dtype=backward_power.dtype, device=backward_power.device)
    endpoints = []
    offset = 0
    for prefix in range(1, count + 1):
        selection = slice(offset, offset + prefix)
        bias[:, selection] = backward_bias[:, :prefix]
        matrix[:, selection, selection] = backward_matrix[:, :prefix, :prefix]
        initial[:, selection] = backward_power[:, :prefix]
        endpoints.append(offset + prefix - 1)
        offset += prefix
    return bias, matrix, initial, module.tensor(endpoints, device=backward_power.device)


class TorchBatchSolver:
    """Vectorized backward-pump dataset solver for CPU tensors or CUDA."""

    def __init__(self, config: SolverConfig) -> None:
        module = require_torch()
        self.config = config
        self.device = resolve_device(config.runtime.device)
        self.dtype = resolve_dtype(config.runtime.dtype)
        loaded = PhysicalProfiles.load(config)
        self.loaded_profiles = loaded
        self.profiles = {
            "attenuation_x": module.as_tensor(loaded.attenuation_wavelength_nm, dtype=self.dtype, device=self.device).contiguous(),
            "attenuation_y": module.as_tensor(loaded.attenuation_db_per_km, dtype=self.dtype, device=self.device).contiguous(),
            "raman_x": module.as_tensor(loaded.raman_frequency_hz, dtype=self.dtype, device=self.device).contiguous(),
            "raman_y": module.as_tensor(loaded.raman_gain, dtype=self.dtype, device=self.device).contiguous(),
            "cutoff": module.tensor(loaded.cutoff_hz, dtype=self.dtype, device=self.device),
        }
        signal = config.signal
        self.signal_wavelength = module.linspace(
            signal.wavelength_start_nm,
            signal.wavelength_stop_nm,
            signal.count,
            dtype=self.dtype,
            device=self.device,
        )
        self.signal_input = module.full(
            (signal.count,), signal.input_power_w, dtype=self.dtype, device=self.device
        )
        signal_wavelength = self.signal_wavelength[None, :]
        signal_direction = module.ones_like(signal_wavelength)
        bias, matrix = build_rate_system_torch(
            signal_wavelength, signal_direction, self.profiles, keff=config.fiber.keff
        )
        pump_off_endpoint, _ = integrate_endpoint_torch(
            bias,
            matrix,
            self.signal_input[None, :],
            config.fiber.length_m,
            config.integrator,
            error_start=0,
        )
        self.pump_off = pump_off_endpoint[0]

    def _integrate_main_candidates(self, bias, matrix, candidate_launch, signal_start: int):
        batch, candidates, pump_count = candidate_launch.shape
        signal = self.signal_input.view(1, 1, -1).expand(batch, candidates, -1)
        initial = torch.cat((candidate_launch, signal), dim=2).reshape(batch * candidates, -1)
        repeated_bias = bias[:, None, :].expand(batch, candidates, -1).reshape(batch * candidates, -1)
        repeated_matrix = (
            matrix[:, None, :, :]
            .expand(batch, candidates, -1, -1)
            .reshape(batch * candidates, matrix.shape[1], matrix.shape[2])
        )
        endpoint, stats = integrate_endpoint_torch(
            repeated_bias,
            repeated_matrix,
            initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=signal_start,
        )
        return endpoint.reshape(batch, candidates, -1), stats

    def solve_backward_batch(self, wavelength_nm: np.ndarray, power_w: np.ndarray) -> TorchBatchResult:
        module = require_torch()
        started = time.perf_counter()
        wavelength_values = np.asarray(wavelength_nm, dtype=np.float64)
        power_values = np.asarray(power_w, dtype=np.float64)
        if wavelength_values.ndim != 2 or power_values.shape != wavelength_values.shape:
            raise ValueError("wavelength_nm and power_w must be equally shaped [batch, pumps] arrays.")
        if wavelength_values.shape[0] == 0 or wavelength_values.shape[1] == 0:
            raise ValueError("Torch batch input must contain at least one sample and one pump.")
        if not np.isfinite(wavelength_values).all() or not np.isfinite(power_values).all():
            raise ValueError("Torch batch input contains NaN or infinite values.")
        if np.any(wavelength_values <= 0.0) or np.any(power_values < 0.0):
            raise ValueError("Wavelengths must be positive and powers non-negative.")
        combined_wavelengths = np.concatenate(
            (wavelength_values.reshape(-1), self.signal_wavelength.detach().cpu().numpy())
        )
        self.loaded_profiles.attenuation_per_m(combined_wavelengths)
        wavelength = module.as_tensor(
            wavelength_values, dtype=self.dtype, device=self.device
        )
        target_power = module.as_tensor(
            power_values, dtype=self.dtype, device=self.device
        )
        batch, pump_count = wavelength.shape
        frequency = SPEED_OF_LIGHT_NM_HZ / wavelength
        order = module.argsort(frequency, dim=1, descending=True, stable=True)
        wavelength = module.gather(wavelength, 1, order)
        target_power = module.gather(target_power, 1, order)

        # Pump-only propagation supplies an upper scale for bounded shooting.
        backward_direction = module.ones_like(wavelength)
        backward_bias, backward_matrix = build_rate_system_torch(
            wavelength, backward_direction, self.profiles, keff=self.config.fiber.keff
        )
        tri_bias, tri_matrix, tri_initial, endpoint_indices = triangular_system_torch(
            backward_bias, backward_matrix, target_power
        )
        tri_endpoint, tri_stats = integrate_endpoint_torch(
            tri_bias,
            tri_matrix,
            tri_initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=0,
        )
        pump_max = tri_endpoint[:, endpoint_indices]

        signal_wavelength = self.signal_wavelength[None, :].expand(batch, -1)
        auxiliary_wavelength = module.cat((wavelength, signal_wavelength), dim=1)
        auxiliary_direction = module.ones_like(auxiliary_wavelength)
        auxiliary_bias, auxiliary_matrix = build_rate_system_torch(
            auxiliary_wavelength,
            auxiliary_direction,
            self.profiles,
            keff=self.config.fiber.keff,
        )
        auxiliary_initial = module.cat(
            (target_power, self.signal_input[None, :].expand(batch, -1)), dim=1
        )
        auxiliary_endpoint, auxiliary_stats = integrate_endpoint_torch(
            auxiliary_bias,
            auxiliary_matrix,
            auxiliary_initial,
            self.config.fiber.length_m,
            self.config.integrator,
            error_start=pump_count,
        )
        scale = auxiliary_endpoint[:, :pump_count] / pump_max

        main_direction = module.cat(
            (-module.ones_like(wavelength), module.ones_like(signal_wavelength)), dim=1
        )
        main_bias, main_matrix = build_rate_system_torch(
            auxiliary_wavelength, main_direction, self.profiles, keff=self.config.fiber.keff
        )

        shooting = self.config.shooting
        launch = pump_max * scale
        errors = module.full((batch,), float("inf"), dtype=self.dtype, device=self.device)
        iterations = module.zeros(batch, dtype=module.int64, device=self.device)
        converged = module.zeros(batch, dtype=module.bool, device=self.device)
        failed = module.zeros(batch, dtype=module.bool, device=self.device)
        function_evaluations = module.zeros(
            batch, dtype=module.int64, device=self.device
        )
        total_accepted = tri_stats.accepted_steps + auxiliary_stats.accepted_steps
        total_rejected = tri_stats.rejected_steps + auxiliary_stats.rejected_steps

        for _restart in range(shooting.max_restarts):
            restart_mask = ~(converged | failed)
            if not bool(restart_mask.any()):
                break
            active_global = restart_mask.nonzero(as_tuple=False).squeeze(1)
            local_start = pump_max[active_global] * scale[active_global]
            finite_step = shooting.finite_difference_relative_step * local_start
            if bool((finite_step <= 0).any()):
                failed[active_global] = True
                continue

            for _iteration in range(shooting.max_iterations):
                if not len(active_global):
                    break
                within_budget = (
                    function_evaluations[active_global] + pump_count + 1
                    <= shooting.max_function_evaluations
                )
                if not bool(within_budget.all()):
                    failed[active_global[~within_budget]] = True
                    active_global = active_global[within_budget]
                    local_start = local_start[within_budget]
                    finite_step = finite_step[within_budget]
                if not len(active_global):
                    break
                local_bias = main_bias[active_global]
                local_matrix = main_matrix[active_global]
                local_target = target_power[active_global]
                local_upper = pump_max[active_global]
                local_step = finite_step[: len(active_global)]

                candidates = local_start[:, None, :].expand(-1, pump_count + 1, -1).clone()
                diagonal = module.arange(pump_count, device=self.device)
                candidates[:, 1 + diagonal, diagonal] += local_step
                endpoints, stats = self._integrate_main_candidates(
                    local_bias, local_matrix, candidates, pump_count
                )
                function_evaluations[active_global] += pump_count + 1
                total_accepted[active_global] += stats.accepted_steps.reshape(-1, pump_count + 1).sum(1)
                total_rejected[active_global] += stats.rejected_steps.reshape(-1, pump_count + 1).sum(1)
                pump_end = endpoints[:, :, :pump_count]
                residual = pump_end[:, 0, :] - local_target
                residual_norm = module.linalg.vector_norm(residual, dim=1)
                jacobian = (
                    (pump_end[:, 1:, :] - local_target[:, None, :] - residual[:, None, :])
                    / local_step[:, :, None]
                ).transpose(1, 2)
                inverse, info = module.linalg.inv_ex(jacobian)
                bad_inverse = info != 0
                delta = -module.bmm(inverse, residual.unsqueeze(2)).squeeze(2)

                # Coordinate-wise feasibility checks shrink the whole Newton update.
                candidate = local_start + delta
                bound_failed = bad_inverse.clone()
                for coordinate in range(pump_count):
                    k = module.ones(len(delta), dtype=module.int64, device=self.device)
                    for _ in range(shooting.max_line_search):
                        bad = (~bound_failed) & ~(
                            (candidate[:, coordinate] > 0.0)
                            & (candidate[:, coordinate] < local_upper[:, coordinate])
                        )
                        if not bool(bad.any()):
                            break
                        delta[bad] /= (1.0 + k[bad].to(self.dtype))[:, None]
                        k[bad] += 1
                        candidate = local_start + delta
                    bound_failed |= ~(
                        (candidate[:, coordinate] > 0.0)
                        & (candidate[:, coordinate] < local_upper[:, coordinate])
                    )

                accepted_update = module.zeros(len(delta), dtype=module.bool, device=self.device)
                candidate_error = module.full_like(residual_norm, float("inf"))
                accepted_candidate = local_start.clone()
                for line_search in range(shooting.max_line_search):
                    budget_exhausted = (
                        function_evaluations[active_global]
                        >= shooting.max_function_evaluations
                    )
                    bound_failed |= budget_exhausted
                    pending = ~(accepted_update | bound_failed)
                    if not bool(pending.any()):
                        break
                    pending_indices = pending.nonzero(as_tuple=False).squeeze(1)
                    trial = local_start[pending_indices] + delta[pending_indices]
                    trial_endpoint, stats = self._integrate_main_candidates(
                        local_bias[pending_indices],
                        local_matrix[pending_indices],
                        trial[:, None, :],
                        pump_count,
                    )
                    function_evaluations[active_global[pending_indices]] += 1
                    total_accepted[active_global[pending_indices]] += stats.accepted_steps
                    total_rejected[active_global[pending_indices]] += stats.rejected_steps
                    trial_error = module.linalg.vector_norm(
                        trial_endpoint[:, 0, :pump_count] - local_target[pending_indices], dim=1
                    )
                    improved = trial_error < residual_norm[pending_indices]
                    improved_indices = pending_indices[improved]
                    accepted_update[improved_indices] = True
                    accepted_candidate[improved_indices] = trial[improved]
                    candidate_error[improved_indices] = trial_error[improved]
                    not_improved = pending_indices[~improved]
                    if len(not_improved):
                        delta[not_improved] /= 1.0 + (line_search + 1)

                global_indices = active_global
                iterations[global_indices] += 1
                newly_failed = ~accepted_update
                failed[global_indices[newly_failed]] = True
                local_start = accepted_candidate
                errors[global_indices] = candidate_error
                launch[global_indices] = accepted_candidate
                newly_converged = accepted_update & (candidate_error < shooting.tolerance)
                converged[global_indices[newly_converged]] = True

                keep = accepted_update & ~newly_converged
                active_global = global_indices[keep]
                local_start = local_start[keep]
                finite_step = finite_step[keep]
                if not len(active_global):
                    break

            retry = ~(converged | failed)
            if bool(retry.any()):
                scale[retry] *= 0.5
                exhausted = (scale[retry] <= shooting.minimum_initial_scale).any(dim=1)
                failed[retry.nonzero(as_tuple=False).squeeze(1)[exhausted]] = True

        # A failed shooting row has no trustworthy spectrum.  Do not spend one
        # more full-fibre integration on it; the batch layer can retry only
        # those rows with the bounded NumPy fallback.
        gain = module.full(
            (batch, self.config.signal.count),
            float("nan"),
            dtype=self.dtype,
            device=self.device,
        )
        converged_indices = converged.nonzero(as_tuple=False).squeeze(1)
        noise_result = None
        if len(converged_indices):
            final_initial = module.cat(
                (
                    launch[converged_indices],
                    self.signal_input[None, :].expand(len(converged_indices), -1),
                ),
                dim=1,
            )
            final_endpoint, final_stats = integrate_endpoint_torch(
                main_bias[converged_indices],
                main_matrix[converged_indices],
                final_initial,
                self.config.fiber.length_m,
                self.config.integrator,
                error_start=pump_count,
            )
            total_accepted[converged_indices] += final_stats.accepted_steps
            total_rejected[converged_indices] += final_stats.rejected_steps
            signal_output = final_endpoint[:, pump_count:]
            gain[converged_indices] = 10.0 * module.log10(
                signal_output / self.pump_off[None, :]
            )
            noise_result = compute_noise_torch(
                config=self.config.noise,
                bias=main_bias[converged_indices],
                matrix=main_matrix[converged_indices],
                initial_power_w=final_initial,
                wavelength_nm=auxiliary_wavelength[converged_indices],
                signal_start=pump_count,
                length_m=self.config.fiber.length_m,
                rayleigh_per_m=self.config.fiber.gamma,
                signal_output_power_w=signal_output,
                pump_off_output_power_w=self.pump_off,
                signal_input_power_w=self.signal_input,
            )
        if self.device.type == "cuda":
            module.cuda.synchronize(self.device)

        def expanded_noise(name: str):
            if noise_result is None:
                return None
            values = getattr(noise_result, name)
            if values is None:
                return None
            full = module.full(
                (batch, self.config.signal.count),
                float("nan"),
                dtype=self.dtype,
                device=self.device,
            )
            full[converged_indices] = values
            return full.detach().cpu().numpy()

        def expanded_noise_error():
            if noise_result is None or noise_result.profile_endpoint_max_relative_error is None:
                return None
            full = module.full(
                (batch,),
                float("nan"),
                dtype=self.dtype,
                device=self.device,
            )
            full[converged_indices] = noise_result.profile_endpoint_max_relative_error
            return full.detach().cpu().numpy()

        return TorchBatchResult(
            wavelength_nm=self.signal_wavelength.detach().cpu().numpy(),
            gain_db=gain.detach().cpu().numpy(),
            pump_launch_power_w=launch.detach().cpu().numpy(),
            shooting_error=errors.detach().cpu().numpy(),
            shooting_iterations=iterations.detach().cpu().numpy(),
            converged=converged.detach().cpu().numpy(),
            function_evaluations=function_evaluations.detach().cpu().numpy(),
            elapsed_seconds=time.perf_counter() - started,
            device=str(self.device),
            dtype=str(self.dtype).removeprefix("torch."),
            accepted_steps=total_accepted.detach().cpu().numpy(),
            rejected_steps=total_rejected.detach().cpu().numpy(),
            reference_bandwidth_hz=(
                None
                if noise_result is None
                else noise_result.reference_bandwidth_hz.detach().cpu().numpy()
            ),
            ase_forward_psd_w_per_hz=expanded_noise("ase_forward_psd_w_per_hz"),
            ase_backward_psd_w_per_hz=expanded_noise("ase_backward_psd_w_per_hz"),
            ase_forward_power_w=expanded_noise("ase_forward_power_w"),
            ase_backward_power_w=expanded_noise("ase_backward_power_w"),
            single_rayleigh_backward_power_w=expanded_noise(
                "single_rayleigh_backward_power_w"
            ),
            double_rayleigh_forward_power_w=expanded_noise(
                "double_rayleigh_forward_power_w"
            ),
            noise_figure_db=expanded_noise("noise_figure_db"),
            effective_noise_figure_db=expanded_noise("effective_noise_figure_db"),
            span_noise_figure_db=expanded_noise("span_noise_figure_db"),
            ase_osnr_db=expanded_noise("ase_osnr_db"),
            drs_to_signal_db=expanded_noise("drs_to_signal_db"),
            noise_profile_endpoint_error=expanded_noise_error(),
        )

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import IntegratorConfig, ShootingConfig
from .models import IntegrationStats


class IntegrationError(RuntimeError):
    pass


class SampleTimeoutError(TimeoutError):
    pass


class ShootingConvergenceError(RuntimeError):
    pass


class ShootingBudgetExceeded(ShootingConvergenceError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ShootingResult:
    launch_power_w: np.ndarray
    error: float
    iterations: int
    converged: bool
    stats: IntegrationStats
    method: str = "primary_newton"
    termination_reason: str = "unknown"
    function_evaluations: int = 0
    fallback_used: bool = False
    timed_out: bool = False


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise SampleTimeoutError("Per-sample wall-clock budget was exhausted.")


def rate_numpy(power: np.ndarray, bias: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return bias + matrix @ power


def _safe_exp(value: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.exp(value)


def integrate_endpoint_numpy(
    bias: np.ndarray,
    matrix: np.ndarray,
    initial_power: np.ndarray,
    length_m: float,
    config: IntegratorConfig,
    *,
    error_start: int = 0,
    deadline: float | None = None,
) -> tuple[np.ndarray, IntegrationStats]:
    """Adaptive multiplicative RKF propagation with bounded work."""
    power = np.asarray(initial_power, dtype=np.float64).copy()
    bias = np.asarray(bias, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if power.ndim != 1 or matrix.shape != (len(power), len(power)) or bias.shape != power.shape:
        raise ValueError("Invalid rate system dimensions.")
    z = 0.0
    h = float(config.initial_step_m)
    stats = IntegrationStats()
    for _ in range(config.max_steps):
        _check_deadline(deadline)
        remaining = length_m - z
        if remaining <= np.finfo(np.float64).eps * max(length_m, 1.0):
            return power, stats
        if not np.isfinite(h) or h <= 0.0:
            raise IntegrationError("Adaptive RKF step became non-finite or non-positive.")
        if h > remaining:
            h = remaining
        while True:
            _check_deadline(deadline)
            k1 = h * rate_numpy(power, bias, matrix)
            k2 = h * rate_numpy(power * _safe_exp(k1 / 4.0), bias, matrix)
            k3 = h * rate_numpy(power * _safe_exp(3.0 * k1 / 32.0 + 9.0 * k2 / 32.0), bias, matrix)
            k4 = h * rate_numpy(
                power * _safe_exp(1932.0 * k1 / 2197.0 - 7200.0 * k2 / 2197.0 + 7296.0 * k3 / 2197.0),
                bias,
                matrix,
            )
            k5 = h * rate_numpy(
                power * _safe_exp(439.0 * k1 / 216.0 - 8.0 * k2 + 3680.0 * k3 / 513.0 - 845.0 * k4 / 4104.0),
                bias,
                matrix,
            )
            k6 = h * rate_numpy(
                power
                * _safe_exp(
                    -8.0 * k1 / 27.0
                    + 2.0 * k2
                    - 3544.0 * k3 / 2565.0
                    + 1859.0 * k4 / 4104.0
                    - 11.0 * k5 / 40.0
                ),
                bias,
                matrix,
            )
            estimated = power * _safe_exp(
                16.0 * k1 / 135.0
                + 6656.0 * k3 / 12825.0
                + 28561.0 * k4 / 56430.0
                - 9.0 * k5 / 50.0
                + 2.0 * k6 / 55.0
            )
            next_power = power * _safe_exp(
                25.0 * k1 / 216.0 + 1408.0 * k3 / 2565.0 + 2197.0 * k4 / 4104.0 - k5 / 5.0
            )
            stats.rate_evaluations += 6
            if not np.isfinite(next_power).all() or not np.isfinite(estimated).all():
                stats.rejected_steps += 1
                if stats.rejected_steps > config.max_rejected_steps:
                    raise IntegrationError(
                        f"RKF exceeded {config.max_rejected_steps} rejected steps."
                    )
                if h > config.minimum_step_m:
                    h = max(config.minimum_step_m, h * 0.25)
                    continue
                raise IntegrationError(
                    "Non-finite power persisted at the minimum RKF step."
                )
            error = float(np.linalg.norm(estimated[error_start:] - next_power[error_start:]))
            if h > config.minimum_step_m:
                if error < config.tolerance:
                    break
                proposed = (
                    config.safety
                    * (config.tolerance / max(error, np.finfo(np.float64).tiny))
                    ** config.error_exponent
                    * h
                )
                # Force finite progress if the adaptive proposal is non-finite.
                h = float(proposed) if np.isfinite(proposed) and proposed > 0.0 else config.minimum_step_m
                stats.rejected_steps += 1
                if stats.rejected_steps > config.max_rejected_steps:
                    raise IntegrationError(
                        f"RKF exceeded {config.max_rejected_steps} rejected steps."
                    )
            else:
                break
        previous_z = z
        z += h
        if not z > previous_z:
            raise IntegrationError("RKF made no propagation-distance progress.")
        power = next_power
        stats.accepted_steps += 1
        if h <= config.minimum_step_m:
            h = config.minimum_step_m
    raise IntegrationError(
        f"Integration did not reach {length_m} m within {config.max_steps} accepted steps."
    )


def build_pump_only_triangular_system(
    backward_bias: np.ndarray,
    backward_matrix: np.ndarray,
    backward_power_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(backward_power_w)
    total = count * (count + 1) // 2
    bias = np.zeros(total, dtype=np.float64)
    matrix = np.zeros((total, total), dtype=np.float64)
    initial = np.zeros(total, dtype=np.float64)
    endpoints = np.zeros(count, dtype=np.int64)
    offset = 0
    for prefix in range(1, count + 1):
        selection = slice(offset, offset + prefix)
        bias[selection] = backward_bias[:prefix]
        matrix[selection, selection] = backward_matrix[:prefix, :prefix]
        initial[selection] = backward_power_w[:prefix]
        endpoints[prefix - 1] = offset + prefix - 1
        offset += prefix
    return bias, matrix, initial, endpoints


def _shrink_delta_to_bounds(
    start: np.ndarray,
    delta: np.ndarray,
    upper: np.ndarray,
    config: ShootingConfig,
) -> np.ndarray:
    delta = delta.copy()
    candidate = start + delta
    for coordinate in range(len(start)):
        divisor_offset = 1
        attempts = 0
        while not (0.0 < candidate[coordinate] < upper[coordinate]):
            delta /= 1.0 + divisor_offset
            if np.max(np.abs(delta)) < config.minimum_delta:
                raise ShootingConvergenceError(
                    "Newton update became too small while enforcing pump bounds."
                )
            candidate = start + delta
            divisor_offset += 1
            attempts += 1
            if attempts >= config.max_line_search:
                raise ShootingConvergenceError("Pump-bound line search exceeded its limit.")
    return delta


@dataclass
class _ShootingEvaluationBudget:
    target: np.ndarray
    upper: np.ndarray
    raw_evaluate: Callable[[np.ndarray], tuple[np.ndarray, IntegrationStats]]
    maximum: int
    primary_maximum: int
    deadline: float | None
    total: int = 0
    primary: int = 0
    stats: IntegrationStats = field(default_factory=IntegrationStats)
    best_launch: np.ndarray | None = None
    best_error: float = float("inf")

    def evaluate(
        self, launch: np.ndarray, *, phase: str
    ) -> tuple[np.ndarray, IntegrationStats]:
        _check_deadline(self.deadline)
        if self.total >= self.maximum:
            raise ShootingBudgetExceeded(
                f"Shooting exceeded {self.maximum} endpoint evaluations.",
                code="function_evaluation_limit",
            )
        if phase == "primary" and self.primary >= self.primary_maximum:
            raise ShootingBudgetExceeded(
                f"Primary Newton used its reserved {self.primary_maximum} evaluations.",
                code="primary_evaluation_limit",
            )
        self.total += 1
        if phase == "primary":
            self.primary += 1
        endpoint, stats = self.raw_evaluate(launch)
        self.stats.add(stats)
        error = float(np.linalg.norm(endpoint - self.target))
        if (
            np.isfinite(error)
            and error < self.best_error
            and np.all(launch > 0.0)
            and np.all(launch < self.upper)
        ):
            self.best_error = error
            self.best_launch = np.asarray(launch, dtype=np.float64).copy()
        return endpoint, stats


def _shoot_backward_primary_numpy(
    *,
    target_backward_power_w: np.ndarray,
    pump_max_w: np.ndarray,
    initial_scale: np.ndarray,
    evaluate_backward_endpoint,
    config: ShootingConfig,
) -> ShootingResult:
    """Primary finite-difference Newton shooting stage."""
    target = np.asarray(target_backward_power_w, dtype=np.float64)
    pump_max = np.asarray(pump_max_w, dtype=np.float64)
    scale = np.asarray(initial_scale, dtype=np.float64).copy()
    aggregate = IntegrationStats()
    total_iterations = 0
    last_error = float("inf")
    last_start = pump_max * scale
    stagnation_count = 0
    for _restart in range(config.max_restarts):
        start = pump_max * scale
        finite_step = config.finite_difference_relative_step * start
        if np.any(finite_step <= 0):
            raise ShootingConvergenceError("Finite-difference step is non-positive.")
        for _iteration in range(config.max_iterations):
            endpoint, stats = evaluate_backward_endpoint(start)
            aggregate.add(stats)
            residual = endpoint - target
            residual_norm = float(np.linalg.norm(residual))
            jacobian = np.empty((len(target), len(target)), dtype=np.float64)
            for column in range(len(target)):
                perturbed = start.copy()
                perturbed[column] += finite_step[column]
                perturbed_endpoint, stats = evaluate_backward_endpoint(perturbed)
                aggregate.add(stats)
                jacobian[:, column] = (
                    perturbed_endpoint - target - residual
                ) / finite_step[column]
            try:
                # Keep the explicit inverse to preserve the solver's defined operation order.
                delta = -(np.linalg.inv(jacobian) @ residual)
            except np.linalg.LinAlgError as exc:
                raise ShootingConvergenceError(
                    "Finite-difference shooting Jacobian is singular."
                ) from exc
            delta = _shrink_delta_to_bounds(start, delta, pump_max, config)
            accepted = False
            for line_search in range(config.max_line_search):
                candidate = start + delta
                candidate_endpoint, stats = evaluate_backward_endpoint(candidate)
                aggregate.add(stats)
                candidate_error = float(np.linalg.norm(candidate_endpoint - target))
                if candidate_error < residual_norm:
                    relative_improvement = (residual_norm - candidate_error) / max(
                        residual_norm, np.finfo(np.float64).tiny
                    )
                    stagnation_count = (
                        stagnation_count + 1
                        if relative_improvement < config.minimum_relative_improvement
                        else 0
                    )
                    start = candidate
                    last_start = start.copy()
                    last_error = candidate_error
                    accepted = True
                    break
                delta /= 1.0 + (line_search + 1)
                if np.max(np.abs(delta)) < config.minimum_delta:
                    raise ShootingConvergenceError(
                        "Newton update became too small during line search."
                    )
            total_iterations += 1
            if not accepted:
                raise ShootingConvergenceError(
                    "Newton line search did not reduce the boundary residual."
                )
            if last_error < config.tolerance:
                return ShootingResult(
                    last_start,
                    last_error,
                    total_iterations,
                    True,
                    aggregate,
                    termination_reason="primary_converged",
                )
            if stagnation_count >= config.stagnation_iterations:
                raise ShootingConvergenceError(
                    f"Newton residual stagnated for {stagnation_count} iterations."
                )
        scale *= 0.5
        if np.any(scale <= config.minimum_initial_scale):
            break
    return ShootingResult(
        last_start,
        last_error,
        total_iterations,
        False,
        aggregate,
        termination_reason="primary_iteration_limit",
    )


def _unique_starts(starts: list[np.ndarray]) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for value in starts:
        if not any(np.allclose(value, previous, rtol=0.0, atol=1.0e-14) for previous in unique):
            unique.append(value)
    return unique


def _shoot_backward_robust_numpy(
    *,
    target: np.ndarray,
    pump_max: np.ndarray,
    initial_scale: np.ndarray,
    budget: _ShootingEvaluationBudget,
    config: ShootingConfig,
) -> tuple[np.ndarray, float, int, str, bool]:
    """Bounded, scaled least-squares fallback with deterministic continuation."""
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:  # pragma: no cover - requirements include scipy
        raise ShootingConvergenceError(
            "Robust shooting fallback requires scipy."
        ) from exc

    lower = np.full_like(pump_max, 1.0e-12)
    upper = np.full_like(pump_max, 1.0 - 1.0e-12)
    initial = np.clip(np.asarray(initial_scale, dtype=np.float64), lower, upper)
    best_scale = (
        np.clip(budget.best_launch / pump_max, lower, upper)
        if budget.best_launch is not None
        else initial
    )
    starts = _unique_starts(
        [
            best_scale,
            initial,
            np.clip(best_scale * 0.5, lower, upper),
            np.clip(initial * 0.25, lower, upper),
            np.clip(initial * 1.5, lower, upper),
        ]
    )[: config.robust_restarts]
    robust_iterations = 0
    last_reason = "robust_no_convergence"

    for attempt, start in enumerate(starts):
        _check_deadline(budget.deadline)
        if budget.total >= budget.maximum:
            break
        if attempt < 2 or config.continuation_steps == 1:
            fractions = np.array([1.0], dtype=np.float64)
        else:
            fractions = np.linspace(
                1.0 / config.continuation_steps,
                1.0,
                config.continuation_steps,
                dtype=np.float64,
            )
        x = start.copy()
        for stage_index, fraction in enumerate(fractions):
            _check_deadline(budget.deadline)
            remaining = budget.maximum - budget.total
            if remaining <= 0:
                last_reason = "function_evaluation_limit"
                break
            stage_target = target * fraction
            normalizer = np.maximum(
                np.abs(stage_target), config.tolerance / np.sqrt(len(target))
            )

            def residual(scale: np.ndarray) -> np.ndarray:
                endpoint, _ = budget.evaluate(pump_max * scale, phase="robust")
                return (endpoint - stage_target) / normalizer

            remaining_stages = max(1, len(fractions) - stage_index)
            stage_budget = max(8, remaining // remaining_stages)
            try:
                optimized = least_squares(
                    residual,
                    x,
                    bounds=(lower, upper),
                    method="trf",
                    jac="2-point",
                    diff_step=config.finite_difference_relative_step,
                    x_scale="jac",
                    ftol=1.0e-12,
                    xtol=1.0e-12,
                    gtol=1.0e-12,
                    max_nfev=stage_budget,
                )
                x = np.clip(optimized.x, lower, upper)
                robust_iterations += int(optimized.nfev)
                last_reason = f"robust_status_{optimized.status}"
                budget.evaluate(pump_max * x, phase="robust")
            except (ShootingBudgetExceeded, SampleTimeoutError):
                raise
            except (IntegrationError, FloatingPointError, ValueError) as exc:
                last_reason = f"robust_trial_failed:{type(exc).__name__}"
                break
            if fraction == 1.0 and budget.best_error < config.tolerance:
                return (
                    budget.best_launch.copy(),
                    budget.best_error,
                    robust_iterations,
                    "robust_converged",
                    True,
                )
        if budget.best_error < config.tolerance:
            return (
                budget.best_launch.copy(),
                budget.best_error,
                robust_iterations,
                "robust_converged",
                True,
            )
    fallback = (
        budget.best_launch.copy()
        if budget.best_launch is not None
        else pump_max * initial
    )
    return fallback, budget.best_error, robust_iterations, last_reason, False


def shoot_backward_numpy(
    *,
    target_backward_power_w: np.ndarray,
    pump_max_w: np.ndarray,
    initial_scale: np.ndarray,
    evaluate_backward_endpoint,
    config: ShootingConfig,
    deadline: float | None = None,
) -> ShootingResult:
    """Run the primary Newton stage, then a bounded robust fallback if needed."""
    target = np.asarray(target_backward_power_w, dtype=np.float64)
    pump_max = np.asarray(pump_max_w, dtype=np.float64)
    initial_scale = np.asarray(initial_scale, dtype=np.float64)
    if np.any(~np.isfinite(pump_max)) or np.any(pump_max <= 0.0):
        return ShootingResult(
            np.full_like(target, np.nan),
            float("inf"),
            0,
            False,
            IntegrationStats(),
            termination_reason="invalid_pump_upper_bound",
        )
    maximum = config.max_function_evaluations
    primary_maximum = (
        maximum
        if not config.robust_fallback
        else max(1, int(maximum * config.primary_evaluation_fraction))
    )
    budget = _ShootingEvaluationBudget(
        target=target,
        upper=pump_max,
        raw_evaluate=evaluate_backward_endpoint,
        maximum=maximum,
        primary_maximum=primary_maximum,
        deadline=deadline,
    )
    primary_iterations = 0
    primary_reason = "primary_failed"
    timed_out = False
    try:
        primary = _shoot_backward_primary_numpy(
            target_backward_power_w=target,
            pump_max_w=pump_max,
            initial_scale=initial_scale,
            evaluate_backward_endpoint=lambda launch: budget.evaluate(
                launch, phase="primary"
            ),
            config=config,
        )
        primary_iterations = primary.iterations
        primary_reason = primary.termination_reason
        if primary.converged:
            primary.stats = budget.stats
            primary.function_evaluations = budget.total
            return primary
    except SampleTimeoutError:
        timed_out = True
        primary_reason = "sample_timeout"
    except ShootingBudgetExceeded as exc:
        primary_reason = exc.code
    except (ShootingConvergenceError, IntegrationError, FloatingPointError) as exc:
        primary_reason = f"primary_failed:{type(exc).__name__}:{exc}"

    if timed_out or not config.robust_fallback:
        launch = (
            budget.best_launch.copy()
            if budget.best_launch is not None
            else pump_max * initial_scale
        )
        return ShootingResult(
            launch,
            budget.best_error,
            primary_iterations,
            False,
            budget.stats,
            termination_reason=primary_reason,
            function_evaluations=budget.total,
            timed_out=timed_out,
        )

    try:
        launch, error, robust_iterations, reason, converged = (
            _shoot_backward_robust_numpy(
                target=target,
                pump_max=pump_max,
                initial_scale=initial_scale,
                budget=budget,
                config=config,
            )
        )
    except SampleTimeoutError:
        launch = (
            budget.best_launch.copy()
            if budget.best_launch is not None
            else pump_max * initial_scale
        )
        error = budget.best_error
        robust_iterations = 0
        reason = "sample_timeout"
        converged = False
        timed_out = True
    except ShootingBudgetExceeded as exc:
        launch = (
            budget.best_launch.copy()
            if budget.best_launch is not None
            else pump_max * initial_scale
        )
        error = budget.best_error
        robust_iterations = 0
        reason = exc.code
        converged = False
    except ShootingConvergenceError as exc:
        launch = (
            budget.best_launch.copy()
            if budget.best_launch is not None
            else pump_max * initial_scale
        )
        error = budget.best_error
        robust_iterations = 0
        reason = f"robust_failed:{exc}"
        converged = False

    return ShootingResult(
        launch,
        error,
        primary_iterations + robust_iterations,
        converged,
        budget.stats,
        method="bounded_least_squares",
        termination_reason=reason if not converged else "robust_converged",
        function_evaluations=budget.total,
        fallback_used=True,
        timed_out=timed_out,
    )

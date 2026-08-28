from __future__ import annotations

import math
import time

import numpy as np

from .config import NoiseConfig
from .core_numpy import SampleTimeoutError
from .models import SPEED_OF_LIGHT_NM_HZ, NoiseResult

PLANCK_J_S = 6.62607015e-34
BOLTZMANN_J_K = 1.380649e-23


class NoiseComputationError(RuntimeError):
    pass


def noise_requested(config: NoiseConfig) -> bool:
    return config.calculate_ase or config.calculate_drs or config.calculate_nf


def reference_bandwidth_hz(
    signal_wavelength_nm: np.ndarray, config: NoiseConfig
) -> np.ndarray:
    wavelength = np.asarray(signal_wavelength_nm, dtype=np.float64)
    if config.reference_bandwidth_hz > 0.0:
        return np.full_like(wavelength, config.reference_bandwidth_hz)
    half_width = 0.5 * config.reference_bandwidth_nm
    if np.any(wavelength <= half_width):
        raise ValueError("Noise reference bandwidth is too wide for the signal wavelength.")
    # SPEED_OF_LIGHT_NM_HZ / lambda_nm is frequency in Hz.
    return SPEED_OF_LIGHT_NM_HZ * (
        1.0 / (wavelength - half_width) - 1.0 / (wavelength + half_width)
    )


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise SampleTimeoutError("Per-sample budget was exhausted during noise calculation.")


def _fixed_power_profile_numpy(
    bias: np.ndarray,
    matrix: np.ndarray,
    initial_power: np.ndarray,
    length_m: float,
    config: NoiseConfig,
    *,
    deadline: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fourth-order log-power propagation on the bounded noise grid.

    The main gain endpoint remains the adaptive MATLAB-compatible result.  This
    inexpensive reconstruction supplies midpoint pump/signal powers to the
    perturbative ASE and Rayleigh equations without changing that endpoint.
    """

    steps = max(1, int(math.ceil(length_m / config.spatial_step_m)))
    if steps > config.max_spatial_steps:
        raise NoiseComputationError(
            f"Noise profile requires {steps} steps, exceeding max_spatial_steps="
            f"{config.max_spatial_steps}."
        )
    bias = np.asarray(bias, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    power = np.asarray(initial_power, dtype=np.float64).copy()
    if np.any(power < 0.0) or not np.isfinite(power).all():
        raise ValueError("Noise profile initial powers must be finite and non-negative.")
    if matrix.shape != (len(power), len(power)) or bias.shape != power.shape:
        raise ValueError("Invalid deterministic system dimensions for noise calculation.")

    z = np.linspace(0.0, length_m, steps + 1, dtype=np.float64)
    dz = float(length_m / steps)
    profile = np.empty((steps + 1, len(power)), dtype=np.float64)
    profile[0] = power

    def rate(values: np.ndarray) -> np.ndarray:
        return bias + matrix @ values

    for index in range(steps):
        _check_deadline(deadline)
        k1 = dz * rate(power)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            k2 = dz * rate(power * np.exp(0.5 * k1))
            k3 = dz * rate(power * np.exp(0.5 * k2))
            k4 = dz * rate(power * np.exp(k3))
            power = power * np.exp((k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)
        if not np.isfinite(power).all() or np.any(power < 0.0):
            raise NoiseComputationError(
                "Deterministic profile reconstruction became non-finite; reduce "
                "noise.spatial_step_m."
            )
        profile[index + 1] = power
    return z, profile


def _thermal_factors(
    source_frequency_hz: np.ndarray,
    signal_frequency_hz: np.ndarray,
    temperature_k: float,
) -> np.ndarray:
    difference = source_frequency_hz[None, :] - signal_frequency_hz[:, None]
    absolute = np.abs(difference)
    phonons = np.zeros_like(difference)
    nonzero = absolute > 0.0
    exponent = PLANCK_J_S * absolute[nonzero] / (BOLTZMANN_J_K * temperature_k)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        phonons[nonzero] = 1.0 / np.expm1(exponent)
    return np.where(difference > 0.0, phonons + 1.0, np.where(difference < 0.0, -phonons, 0.0))


def _ase_step_coefficients_numpy(
    local_gain: np.ndarray,
    source: np.ndarray,
    dz: float,
    rayleigh_per_m: float,
) -> tuple[np.ndarray, ...]:
    """Exact affine step for piecewise-constant bidirectional ASE coefficients."""

    a = local_gain
    kappa = float(rayleigh_per_m)
    r2 = a * a - kappa * kappa
    scale = np.maximum(a * a + kappa * kappa, 1.0e-300)
    near = np.abs(r2) <= 1.0e-12 * scale
    positive = (r2 > 0.0) & ~near
    negative = (r2 < 0.0) & ~near

    cosine = np.empty_like(a)
    sine_over_r = np.empty_like(a)
    cosine_minus_one_over_r2 = np.empty_like(a)

    if np.any(positive):
        root = np.sqrt(r2[positive])
        argument = root * dz
        cosine[positive] = np.cosh(argument)
        sine_over_r[positive] = np.sinh(argument) / root
        cosine_minus_one_over_r2[positive] = np.expm1(argument) + np.expm1(-argument)
        cosine_minus_one_over_r2[positive] *= 0.5 / r2[positive]
    if np.any(negative):
        root = np.sqrt(-r2[negative])
        argument = root * dz
        cosine[negative] = np.cos(argument)
        sine_over_r[negative] = np.sin(argument) / root
        cosine_minus_one_over_r2[negative] = (1.0 - np.cos(argument)) / (-r2[negative])
    if np.any(near):
        local_r2 = r2[near]
        cosine[near] = 1.0 + 0.5 * local_r2 * dz**2 + local_r2**2 * dz**4 / 24.0
        sine_over_r[near] = dz + local_r2 * dz**3 / 6.0 + local_r2**2 * dz**5 / 120.0
        cosine_minus_one_over_r2[near] = (
            0.5 * dz**2 + local_r2 * dz**4 / 24.0 + local_r2**2 * dz**6 / 720.0
        )

    t00 = cosine + sine_over_r * a
    t01 = sine_over_r * kappa
    t10 = -t01
    t11 = cosine - sine_over_r * a
    matrix_times_source = (a - kappa) * source
    c0 = sine_over_r * source + cosine_minus_one_over_r2 * matrix_times_source
    c1 = -sine_over_r * source + cosine_minus_one_over_r2 * matrix_times_source
    return t00, t01, t10, t11, c0, c1


def solve_bidirectional_ase_numpy(
    local_gain_per_m: np.ndarray,
    source_w_per_m: np.ndarray,
    dz_m: float,
    rayleigh_per_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve A+(0)=0 and A-(L)=0 directly, without fixed-point iteration."""

    local_gain = np.asarray(local_gain_per_m, dtype=np.float64)
    source = np.asarray(source_w_per_m, dtype=np.float64)
    if local_gain.ndim != 2 or source.shape != local_gain.shape:
        raise ValueError("ASE gain and source arrays must have shape [steps, signals].")
    signals = local_gain.shape[1]
    g00 = np.ones(signals, dtype=np.float64)
    g01 = np.zeros(signals, dtype=np.float64)
    g10 = np.zeros(signals, dtype=np.float64)
    g11 = np.ones(signals, dtype=np.float64)
    gc0 = np.zeros(signals, dtype=np.float64)
    gc1 = np.zeros(signals, dtype=np.float64)

    for index in range(local_gain.shape[0]):
        t00, t01, t10, t11, c0, c1 = _ase_step_coefficients_numpy(
            local_gain[index], source[index], dz_m, rayleigh_per_m
        )
        n00 = t00 * g00 + t01 * g10
        n01 = t00 * g01 + t01 * g11
        n10 = t10 * g00 + t11 * g10
        n11 = t10 * g01 + t11 * g11
        nc0 = t00 * gc0 + t01 * gc1 + c0
        nc1 = t10 * gc0 + t11 * gc1 + c1
        g00, g01, g10, g11 = n00, n01, n10, n11
        gc0, gc1 = nc0, nc1

    threshold = np.finfo(np.float64).tiny
    if np.any(~np.isfinite(g11)) or np.any(np.abs(g11) <= threshold):
        raise NoiseComputationError("Bidirectional ASE boundary system is singular or non-finite.")
    backward_at_input = -gc1 / g11
    forward_at_output = g01 * backward_at_input + gc0
    tolerance = 1.0e-12 * np.maximum(
        np.maximum(np.abs(backward_at_input), np.abs(forward_at_output)), 1.0e-300
    )
    if np.any(backward_at_input < -tolerance) or np.any(forward_at_output < -tolerance):
        raise NoiseComputationError("Bidirectional ASE solution produced a negative physical power.")
    return np.maximum(forward_at_output, 0.0), np.maximum(backward_at_input, 0.0)


def _exponential_integral_numpy(rate_per_m: np.ndarray, dz_m: float) -> tuple[np.ndarray, np.ndarray]:
    argument = rate_per_m * dz_m
    gain = np.exp(argument)
    relative = np.empty_like(argument)
    near = np.abs(argument) < 1.0e-7
    if np.any(~near):
        relative[~near] = np.expm1(argument[~near]) / argument[~near]
    if np.any(near):
        x = argument[near]
        relative[near] = 1.0 + x / 2.0 + x * x / 6.0 + x**3 / 24.0
    return gain, dz_m * relative


def solve_double_rayleigh_numpy(
    local_gain_per_m: np.ndarray,
    signal_power_w: np.ndarray,
    dz_m: float,
    rayleigh_per_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential SRB then DRB solution of Hu et al. Eqs. (1c)-(1d)."""

    local_gain = np.asarray(local_gain_per_m, dtype=np.float64)
    signal = np.asarray(signal_power_w, dtype=np.float64)
    if local_gain.ndim != 2 or signal.shape != local_gain.shape:
        raise ValueError("DRS gain and signal arrays must have shape [steps, signals].")
    steps, signals = local_gain.shape
    gain, integral = _exponential_integral_numpy(local_gain, dz_m)
    single_nodes = np.zeros((steps + 1, signals), dtype=np.float64)
    kappa = float(rayleigh_per_m)
    for index in range(steps - 1, -1, -1):
        single_nodes[index] = (
            gain[index] * single_nodes[index + 1]
            + kappa * signal[index] * integral[index]
        )
    double = np.zeros(signals, dtype=np.float64)
    for index in range(steps):
        single_midpoint = 0.5 * (single_nodes[index] + single_nodes[index + 1])
        double = gain[index] * double + kappa * single_midpoint * integral[index]
    if not np.isfinite(single_nodes[0]).all() or not np.isfinite(double).all():
        raise NoiseComputationError("Rayleigh noise propagation became non-finite.")
    return np.maximum(single_nodes[0], 0.0), np.maximum(double, 0.0)


def compute_noise_numpy(
    *,
    config: NoiseConfig,
    bias: np.ndarray,
    matrix: np.ndarray,
    initial_power_w: np.ndarray,
    wavelength_nm: np.ndarray,
    signal_start: int,
    length_m: float,
    rayleigh_per_m: float,
    signal_output_power_w: np.ndarray,
    pump_off_output_power_w: np.ndarray,
    signal_input_power_w: np.ndarray,
    deadline: float | None = None,
) -> NoiseResult | None:
    if not noise_requested(config):
        return None
    _check_deadline(deadline)
    z, profile = _fixed_power_profile_numpy(
        bias,
        matrix,
        initial_power_w,
        length_m,
        config,
        deadline=deadline,
    )
    dz = float(z[1] - z[0])
    midpoint_power = 0.5 * (profile[:-1] + profile[1:])
    signal_profile_midpoint = midpoint_power[:, signal_start:]
    signal_bias = np.asarray(bias, dtype=np.float64)[signal_start:]
    signal_coupling = np.asarray(matrix, dtype=np.float64)[signal_start:, :]
    local_gain = signal_bias[None, :] + midpoint_power @ signal_coupling.T

    all_wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    signal_wavelength = all_wavelength[signal_start:]
    all_frequency = SPEED_OF_LIGHT_NM_HZ / all_wavelength
    signal_frequency = all_frequency[signal_start:]
    bandwidth = reference_bandwidth_hz(signal_wavelength, config)
    need_ase = config.calculate_ase or config.calculate_nf

    total_forward_psd = None
    total_backward_psd = None
    forward_power = None
    backward_power = None
    noise_figure = None
    effective_nf = None
    span_nf = None
    ase_osnr = None

    if need_ase:
        thermal = _thermal_factors(all_frequency, signal_frequency, config.temperature_k)
        spontaneous_weight = (
            signal_coupling
            * thermal
            * (PLANCK_J_S * signal_frequency)[:, None]
        )
        source_psd = midpoint_power @ spontaneous_weight.T
        negative_tolerance = 1.0e-13 * np.maximum(np.max(np.abs(source_psd), axis=0), 1.0e-300)
        if np.any(source_psd < -negative_tolerance[None, :]):
            raise NoiseComputationError("Spontaneous Raman source became physically negative.")
        source_psd = np.maximum(source_psd, 0.0)
        ase_rayleigh = rayleigh_per_m if config.include_rayleigh_in_ase else 0.0
        forward_single, backward_single = solve_bidirectional_ase_numpy(
            local_gain, source_psd, dz, ase_rayleigh
        )
        total_forward_psd = config.polarization_modes * forward_single
        total_backward_psd = config.polarization_modes * backward_single
        forward_power = total_forward_psd * bandwidth
        backward_power = total_backward_psd * bandwidth
        with np.errstate(divide="ignore", invalid="ignore"):
            ase_osnr = 10.0 * np.log10(signal_output_power_w / forward_power)

        if config.calculate_nf:
            added_quanta = total_forward_psd / (PLANCK_J_S * signal_frequency)
            on_off_gain = signal_output_power_w / pump_off_output_power_w
            span_gain = signal_output_power_w / signal_input_power_w
            effective_factor = (1.0 + added_quanta) / on_off_gain
            span_factor = (1.0 + added_quanta) / span_gain
            effective_nf = 10.0 * np.log10(effective_factor)
            span_nf = 10.0 * np.log10(span_factor)
            noise_figure = (
                effective_nf if config.nf_reference == "raman_on_off" else span_nf
            )

    single_rayleigh = None
    double_rayleigh = None
    drs_ratio = None
    if config.calculate_drs:
        single_rayleigh, double_rayleigh = solve_double_rayleigh_numpy(
            local_gain,
            signal_profile_midpoint,
            dz,
            rayleigh_per_m,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            drs_ratio = 10.0 * np.log10(double_rayleigh / signal_output_power_w)

    profile_signal_endpoint = profile[-1, signal_start:]
    relative_endpoint_error = np.max(
        np.abs(profile_signal_endpoint - signal_output_power_w)
        / np.maximum(np.abs(signal_output_power_w), np.finfo(np.float64).tiny)
    )
    requested = [
        name
        for name, enabled in (
            ("ase", config.calculate_ase),
            ("drs", config.calculate_drs),
            ("nf", config.calculate_nf),
        )
        if enabled
    ]
    return NoiseResult(
        reference_bandwidth_hz=bandwidth,
        ase_forward_psd_w_per_hz=(total_forward_psd if config.calculate_ase else None),
        ase_backward_psd_w_per_hz=(total_backward_psd if config.calculate_ase else None),
        ase_forward_power_w=(forward_power if config.calculate_ase else None),
        ase_backward_power_w=(backward_power if config.calculate_ase else None),
        single_rayleigh_backward_power_w=single_rayleigh,
        double_rayleigh_forward_power_w=double_rayleigh,
        noise_figure_db=noise_figure,
        effective_noise_figure_db=effective_nf,
        span_noise_figure_db=span_nf,
        ase_osnr_db=(ase_osnr if config.calculate_ase else None),
        drs_to_signal_db=drs_ratio,
        metadata={
            "requested_components": requested,
            "ase_dependency_computed_for_nf": bool(
                config.calculate_nf and not config.calculate_ase
            ),
            "ase_internal_convention": "single_polarization_W_per_Hz",
            "reported_ase_polarization_modes": config.polarization_modes,
            "temperature_k": config.temperature_k,
            "rayleigh_backscatter_per_m": rayleigh_per_m,
            "ase_rayleigh_coupling": config.include_rayleigh_in_ase,
            "nf_reference": config.nf_reference,
            "nf_excludes_drs": True,
            "spatial_steps": len(z) - 1,
            "spatial_step_m": dz,
            "bounded_direct_ase_bvp": True,
            "profile_endpoint_max_relative_error": float(relative_endpoint_error),
        },
    )

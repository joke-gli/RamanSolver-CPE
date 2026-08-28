from __future__ import annotations

import math
from dataclasses import dataclass

from .config import NoiseConfig
from .models import SPEED_OF_LIGHT_NM_HZ
from .noise import BOLTZMANN_J_K, PLANCK_J_S, noise_requested

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


@dataclass
class TorchNoiseResult:
    reference_bandwidth_hz: torch.Tensor
    ase_forward_psd_w_per_hz: torch.Tensor | None = None
    ase_backward_psd_w_per_hz: torch.Tensor | None = None
    ase_forward_power_w: torch.Tensor | None = None
    ase_backward_power_w: torch.Tensor | None = None
    single_rayleigh_backward_power_w: torch.Tensor | None = None
    double_rayleigh_forward_power_w: torch.Tensor | None = None
    noise_figure_db: torch.Tensor | None = None
    effective_noise_figure_db: torch.Tensor | None = None
    span_noise_figure_db: torch.Tensor | None = None
    ase_osnr_db: torch.Tensor | None = None
    drs_to_signal_db: torch.Tensor | None = None
    profile_endpoint_max_relative_error: torch.Tensor | None = None


def _module():
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor noise calculation.")
    return torch


def _batch_rate(power, bias, matrix):
    module = _module()
    return bias + module.bmm(matrix, power.unsqueeze(2)).squeeze(2)


def _fixed_power_profile_torch(
    bias,
    matrix,
    initial_power,
    length_m: float,
    config: NoiseConfig,
):
    module = _module()
    steps = max(1, int(math.ceil(length_m / config.spatial_step_m)))
    if steps > config.max_spatial_steps:
        raise RuntimeError(
            f"Noise profile requires {steps} steps, exceeding max_spatial_steps="
            f"{config.max_spatial_steps}."
        )
    dz = float(length_m / steps)
    power = initial_power.clone()
    profile = [power]
    for _ in range(steps):
        k1 = dz * _batch_rate(power, bias, matrix)
        k2 = dz * _batch_rate(power * module.exp(0.5 * k1), bias, matrix)
        k3 = dz * _batch_rate(power * module.exp(0.5 * k2), bias, matrix)
        k4 = dz * _batch_rate(power * module.exp(k3), bias, matrix)
        power = power * module.exp((k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)
        profile.append(power)
    values = module.stack(profile, dim=0)
    if not bool(module.isfinite(values).all()):
        raise RuntimeError(
            "Tensor noise-profile reconstruction became non-finite; reduce "
            "noise.spatial_step_m."
        )
    return values, dz


def _reference_bandwidth_torch(signal_wavelength_nm, config: NoiseConfig):
    module = _module()
    if config.reference_bandwidth_hz > 0.0:
        return module.full_like(signal_wavelength_nm, config.reference_bandwidth_hz)
    half = 0.5 * config.reference_bandwidth_nm
    if bool((signal_wavelength_nm <= half).any()):
        raise ValueError("Noise reference bandwidth is too wide for the signal wavelength.")
    return SPEED_OF_LIGHT_NM_HZ * (
        1.0 / (signal_wavelength_nm - half) - 1.0 / (signal_wavelength_nm + half)
    )


def _thermal_factors_torch(source_frequency, signal_frequency, temperature_k: float):
    module = _module()
    difference = source_frequency[:, None, :] - signal_frequency[:, :, None]
    absolute = difference.abs()
    exponent = PLANCK_J_S * absolute / (BOLTZMANN_J_K * temperature_k)
    safe_exponent = exponent.clamp_min(module.finfo(exponent.dtype).tiny)
    phonons = 1.0 / module.expm1(safe_exponent)
    zero = module.zeros_like(phonons)
    return module.where(
        difference > 0.0,
        phonons + 1.0,
        module.where(difference < 0.0, -phonons, zero),
    )


def _ase_step_torch(local_gain, source, dz: float, rayleigh_per_m: float):
    module = _module()
    a = local_gain
    kappa = float(rayleigh_per_m)
    r2 = a * a - kappa * kappa
    x2 = r2 * dz * dz
    near = x2.abs() < (1.0e-5 if a.dtype == module.float32 else 1.0e-10)
    positive = x2 > 0.0

    positive_root = x2.clamp_min(module.finfo(a.dtype).tiny).sqrt()
    negative_root = (-x2).clamp_min(module.finfo(a.dtype).tiny).sqrt()
    cosine_exact = module.where(positive, module.cosh(positive_root), module.cos(negative_root))
    sine_exact = module.where(
        positive,
        module.sinh(positive_root) / positive_root,
        module.sin(negative_root) / negative_root,
    )
    cosine_series = 1.0 + x2 / 2.0 + x2 * x2 / 24.0 + x2**3 / 720.0
    sine_series = 1.0 + x2 / 6.0 + x2 * x2 / 120.0 + x2**3 / 5040.0
    cosine = module.where(near, cosine_series, cosine_exact)
    sine_over_r = dz * module.where(near, sine_series, sine_exact)

    denominator = module.where(
        x2.abs() > module.finfo(a.dtype).tiny,
        x2,
        module.ones_like(x2),
    )
    j_exact = dz * dz * (cosine - 1.0) / denominator
    j_series = dz * dz * (0.5 + x2 / 24.0 + x2 * x2 / 720.0)
    cosine_minus_one_over_r2 = module.where(near, j_series, j_exact)

    t00 = cosine + sine_over_r * a
    t01 = sine_over_r * kappa
    t10 = -t01
    t11 = cosine - sine_over_r * a
    matrix_times_source = (a - kappa) * source
    c0 = sine_over_r * source + cosine_minus_one_over_r2 * matrix_times_source
    c1 = -sine_over_r * source + cosine_minus_one_over_r2 * matrix_times_source
    return t00, t01, t10, t11, c0, c1


def _solve_ase_torch(local_gain, source, dz: float, rayleigh_per_m: float):
    module = _module()
    batch, signals = local_gain.shape[1:]
    shape = (batch, signals)
    g00 = module.ones(shape, dtype=local_gain.dtype, device=local_gain.device)
    g01 = module.zeros_like(g00)
    g10 = module.zeros_like(g00)
    g11 = module.ones_like(g00)
    gc0 = module.zeros_like(g00)
    gc1 = module.zeros_like(g00)
    for index in range(local_gain.shape[0]):
        t00, t01, t10, t11, c0, c1 = _ase_step_torch(
            local_gain[index], source[index], dz, rayleigh_per_m
        )
        n00 = t00 * g00 + t01 * g10
        n01 = t00 * g01 + t01 * g11
        n10 = t10 * g00 + t11 * g10
        n11 = t10 * g01 + t11 * g11
        nc0 = t00 * gc0 + t01 * gc1 + c0
        nc1 = t10 * gc0 + t11 * gc1 + c1
        g00, g01, g10, g11 = n00, n01, n10, n11
        gc0, gc1 = nc0, nc1
    if not bool(module.isfinite(g11).all()) or bool(
        (g11.abs() <= module.finfo(g11.dtype).tiny).any()
    ):
        raise RuntimeError("Tensor bidirectional ASE boundary system is singular.")
    backward = -gc1 / g11
    forward = g01 * backward + gc0
    tolerance = 1.0e-10 * module.maximum(
        module.maximum(backward.abs(), forward.abs()),
        module.full_like(forward, module.finfo(forward.dtype).tiny),
    )
    if bool((backward < -tolerance).any()) or bool((forward < -tolerance).any()):
        raise RuntimeError("Tensor ASE solution produced negative physical power.")
    return forward.clamp_min(0.0), backward.clamp_min(0.0)


def _exponential_integral_torch(local_gain, dz: float):
    module = _module()
    argument = local_gain * dz
    near = argument.abs() < (1.0e-4 if argument.dtype == module.float32 else 1.0e-7)
    denominator = module.where(near, module.ones_like(argument), argument)
    exact = module.expm1(argument) / denominator
    series = 1.0 + argument / 2.0 + argument * argument / 6.0 + argument**3 / 24.0
    relative = module.where(near, series, exact)
    return module.exp(argument), dz * relative


def _solve_drs_torch(local_gain, signal_midpoint, dz: float, rayleigh_per_m: float):
    module = _module()
    gain, integral = _exponential_integral_torch(local_gain, dz)
    steps, batch, signals = local_gain.shape
    single = module.zeros(
        (steps + 1, batch, signals),
        dtype=local_gain.dtype,
        device=local_gain.device,
    )
    kappa = float(rayleigh_per_m)
    for index in range(steps - 1, -1, -1):
        single[index] = (
            gain[index] * single[index + 1]
            + kappa * signal_midpoint[index] * integral[index]
        )
    double = module.zeros_like(single[0])
    for index in range(steps):
        source = kappa * 0.5 * (single[index] + single[index + 1])
        double = gain[index] * double + source * integral[index]
    return single[0].clamp_min(0.0), double.clamp_min(0.0)


def compute_noise_torch(
    *,
    config: NoiseConfig,
    bias,
    matrix,
    initial_power_w,
    wavelength_nm,
    signal_start: int,
    length_m: float,
    rayleigh_per_m: float,
    signal_output_power_w,
    pump_off_output_power_w,
    signal_input_power_w,
) -> TorchNoiseResult | None:
    module = _module()
    if not noise_requested(config):
        return None
    profile, dz = _fixed_power_profile_torch(
        bias, matrix, initial_power_w, length_m, config
    )
    midpoint = 0.5 * (profile[:-1] + profile[1:])
    signal_midpoint = midpoint[:, :, signal_start:]
    signal_bias = bias[:, signal_start:]
    signal_coupling = matrix[:, signal_start:, :]
    local_gain = signal_bias[None, :, :] + module.einsum(
        "tbn,bsn->tbs", midpoint, signal_coupling
    )

    all_frequency = SPEED_OF_LIGHT_NM_HZ / wavelength_nm
    signal_wavelength = wavelength_nm[:, signal_start:]
    signal_frequency = all_frequency[:, signal_start:]
    bandwidth = _reference_bandwidth_torch(signal_wavelength, config)
    need_ase = config.calculate_ase or config.calculate_nf

    total_forward_psd = None
    total_backward_psd = None
    forward_power = None
    backward_power = None
    selected_nf = None
    effective_nf = None
    span_nf = None
    ase_osnr = None
    if need_ase:
        thermal = _thermal_factors_torch(
            all_frequency, signal_frequency, config.temperature_k
        )
        spontaneous_weight = (
            signal_coupling
            * thermal
            * (PLANCK_J_S * signal_frequency)[:, :, None]
        )
        source = module.einsum("tbn,bsn->tbs", midpoint, spontaneous_weight)
        scale = source.abs().amax(dim=0).clamp_min(module.finfo(source.dtype).tiny)
        if bool((source < -1.0e-10 * scale[None, :, :]).any()):
            raise RuntimeError("Tensor spontaneous Raman source became negative.")
        source = source.clamp_min(0.0)
        ase_rayleigh = rayleigh_per_m if config.include_rayleigh_in_ase else 0.0
        forward_single, backward_single = _solve_ase_torch(
            local_gain, source, dz, ase_rayleigh
        )
        total_forward_psd = config.polarization_modes * forward_single
        total_backward_psd = config.polarization_modes * backward_single
        forward_power = total_forward_psd * bandwidth
        backward_power = total_backward_psd * bandwidth
        ase_osnr = 10.0 * module.log10(signal_output_power_w / forward_power)
        if config.calculate_nf:
            added = total_forward_psd / (PLANCK_J_S * signal_frequency)
            on_off_gain = signal_output_power_w / pump_off_output_power_w[None, :]
            span_gain = signal_output_power_w / signal_input_power_w[None, :]
            effective_nf = 10.0 * module.log10((1.0 + added) / on_off_gain)
            span_nf = 10.0 * module.log10((1.0 + added) / span_gain)
            selected_nf = effective_nf if config.nf_reference == "raman_on_off" else span_nf

    single_rayleigh = None
    double_rayleigh = None
    drs_ratio = None
    if config.calculate_drs:
        single_rayleigh, double_rayleigh = _solve_drs_torch(
            local_gain, signal_midpoint, dz, rayleigh_per_m
        )
        drs_ratio = 10.0 * module.log10(double_rayleigh / signal_output_power_w)

    endpoint_error = (
        (profile[-1, :, signal_start:] - signal_output_power_w).abs()
        / signal_output_power_w.abs().clamp_min(module.finfo(profile.dtype).tiny)
    ).amax(dim=1)
    # Signal wavelengths and the reference bandwidth are identical across a
    # backward-pump batch, so retain one compact vector in the public result.
    return TorchNoiseResult(
        reference_bandwidth_hz=bandwidth[0],
        ase_forward_psd_w_per_hz=(total_forward_psd if config.calculate_ase else None),
        ase_backward_psd_w_per_hz=(total_backward_psd if config.calculate_ase else None),
        ase_forward_power_w=(forward_power if config.calculate_ase else None),
        ase_backward_power_w=(backward_power if config.calculate_ase else None),
        single_rayleigh_backward_power_w=single_rayleigh,
        double_rayleigh_forward_power_w=double_rayleigh,
        noise_figure_db=selected_nf,
        effective_noise_figure_db=effective_nf,
        span_noise_figure_db=span_nf,
        ase_osnr_db=(ase_osnr if config.calculate_ase else None),
        drs_to_signal_db=drs_ratio,
        profile_endpoint_max_relative_error=endpoint_error,
    )

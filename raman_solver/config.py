from __future__ import annotations

import json
import math
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .units import normalize_profile_unit


@dataclass(frozen=True)
class ProfileConfig:
    attenuation_file: str
    raman_gain_file: str
    raman_cutoff_hz: float = 3.505e13
    attenuation_wavelength_unit: str = "nm"
    attenuation_value_unit: str = "db/km"
    raman_frequency_unit: str = "hz"
    raman_gain_unit: str = "1/(w*m)"
    attenuation_mat_variable: str = ""
    attenuation_mat_x_variable: str = ""
    attenuation_mat_y_variable: str = ""
    raman_mat_variable: str = ""
    raman_mat_x_variable: str = ""
    raman_mat_y_variable: str = ""
    allow_profile_extrapolation: bool = False


@dataclass(frozen=True)
class SignalConfig:
    wavelength_start_nm: float = 1523.6
    wavelength_stop_nm: float = 1626.8
    count: int = 87
    input_power_w: float = 1.0e-4


@dataclass(frozen=True)
class FiberConfig:
    length_m: float = 80000.0
    keff: float = 2.0
    gamma: float = 7.0e-8
    aeff_m2: float = 100.0e-12


@dataclass(frozen=True)
class NoiseConfig:
    """Optional small-signal noise calculations.

    ASE is represented internally as a *single-polarization* power spectral
    density in W/Hz.  ``polarization_modes`` is applied only when reporting
    total optical power and noise figure.
    """

    calculate_ase: bool = False
    calculate_drs: bool = False
    calculate_nf: bool = False
    temperature_k: float = 300.0
    reference_bandwidth_nm: float = 0.1
    reference_bandwidth_hz: float = 0.0
    spatial_step_m: float = 1000.0
    max_spatial_steps: int = 10000
    polarization_modes: int = 2
    include_rayleigh_in_ase: bool = True
    nf_reference: str = "raman_on_off"


@dataclass(frozen=True)
class IntegratorConfig:
    initial_step_m: float = 5000.0
    minimum_step_m: float = 1000.0
    tolerance: float = 1.0e-9
    max_steps: int = 10000
    max_rejected_steps: int = 4096
    safety: float = 0.84
    error_exponent: float = 1.0 / 8.0


@dataclass(frozen=True)
class ShootingConfig:
    tolerance: float = 1.0e-4
    max_iterations: int = 50
    finite_difference_relative_step: float = 1.0e-2
    minimum_initial_scale: float = 1.0e-5
    minimum_delta: float = 1.0e-60
    max_restarts: int = 24
    max_line_search: int = 64
    robust_fallback: bool = True
    max_function_evaluations: int = 1024
    primary_evaluation_fraction: float = 0.75
    robust_restarts: int = 4
    continuation_steps: int = 4
    stagnation_iterations: int = 50
    minimum_relative_improvement: float = 1.0e-8


@dataclass(frozen=True)
class RuntimeConfig:
    backend: str = "numpy"
    dtype: str = "float64"
    device: str = "auto"
    batch_size: int = 256
    workers: int = 0
    max_sample_seconds: float = 5.0
    fail_fast: bool = False
    return_best_on_failure: bool = False


@dataclass(frozen=True)
class SolverConfig:
    profiles: ProfileConfig
    signal: SignalConfig = field(default_factory=SignalConfig)
    fiber: FiberConfig = field(default_factory=FiberConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    integrator: IntegratorConfig = field(default_factory=IntegratorConfig)
    shooting: ShootingConfig = field(default_factory=ShootingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def default(cls) -> SolverConfig:
        package = Path(__file__).resolve().parent
        return cls(
            profiles=ProfileConfig(
                attenuation_file=str((package / "data" / "Attenuation1.dat").resolve()),
                raman_gain_file=str((package / "data" / "RamanGain(1500).dat").resolve()),
            )
        )

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], *, base_dir: Path | None = None) -> SolverConfig:
        if not isinstance(payload, dict):
            raise TypeError("Solver configuration must be a mapping of sections.")
        for section in (
            "profiles",
            "signal",
            "fiber",
            "noise",
            "integrator",
            "shooting",
            "runtime",
        ):
            if section in payload and not isinstance(payload[section], dict):
                raise TypeError(f"Configuration section {section!r} must be a mapping.")
        base_dir = (base_dir or Path.cwd()).resolve()
        profile_values = dict(payload.get("profiles", {}))
        required_profile_fields = (
            "attenuation_file",
            "raman_gain_file",
            "attenuation_wavelength_unit",
            "attenuation_value_unit",
            "raman_frequency_unit",
            "raman_gain_unit",
        )
        missing_profile_fields = [
            key for key in required_profile_fields if key not in profile_values
        ]
        if missing_profile_fields:
            names = ", ".join(f"profiles.{key}" for key in missing_profile_fields)
            raise ValueError(f"Missing required profile fields: {names}.")
        for key in ("attenuation_file", "raman_gain_file"):
            path = Path(profile_values[key])
            if not path.is_absolute():
                path = base_dir / path
            profile_values[key] = str(path.resolve())
        for key, category in (
            ("attenuation_wavelength_unit", "attenuation_wavelength"),
            ("attenuation_value_unit", "attenuation_value"),
            ("raman_frequency_unit", "raman_frequency"),
            ("raman_gain_unit", "raman_gain"),
        ):
            if key in profile_values:
                profile_values[key] = normalize_profile_unit(
                    category, profile_values[key]
                )
        for key in (
            "attenuation_mat_variable",
            "attenuation_mat_x_variable",
            "attenuation_mat_y_variable",
            "raman_mat_variable",
            "raman_mat_x_variable",
            "raman_mat_y_variable",
        ):
            if key in profile_values:
                if not isinstance(profile_values[key], str):
                    raise TypeError(f"profiles.{key} must be a string.")
                profile_values[key] = profile_values[key].strip()
        if "allow_profile_extrapolation" in profile_values and not isinstance(
            profile_values["allow_profile_extrapolation"], bool
        ):
            raise TypeError("profiles.allow_profile_extrapolation must be true or false.")
        config = cls(
            profiles=ProfileConfig(**profile_values),
            signal=SignalConfig(**payload.get("signal", {})),
            fiber=FiberConfig(**payload.get("fiber", {})),
            noise=NoiseConfig(**payload.get("noise", {})),
            integrator=IntegratorConfig(**payload.get("integrator", {})),
            shooting=ShootingConfig(**payload.get("shooting", {})),
            runtime=RuntimeConfig(**payload.get("runtime", {})),
        )
        config.validate()
        return config

    @classmethod
    def from_file(cls, path: str | Path) -> SolverConfig:
        path = Path(path).resolve()
        suffix = path.suffix.lower()
        if suffix == ".toml":
            with path.open("rb") as stream:
                payload = tomllib.load(stream)
        elif suffix == ".json":
            with path.open(encoding="utf-8") as stream:
                payload = json.load(stream)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("PyYAML is required to read YAML configuration files.") from exc
            with path.open(encoding="utf-8") as stream:
                payload = yaml.safe_load(stream)
        else:
            raise ValueError(f"Unsupported configuration format: {path.suffix}")
        return cls.from_mapping(payload, base_dir=path.parent)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_runtime(self, **updates: Any) -> SolverConfig:
        payload = self.to_dict()
        payload["runtime"].update(updates)
        return SolverConfig.from_mapping(payload)

    def with_noise(self, **updates: Any) -> SolverConfig:
        payload = self.to_dict()
        payload["noise"].update(updates)
        return SolverConfig.from_mapping(payload)

    def validate(self) -> None:
        for name, raw_path in (
            ("attenuation_file", self.profiles.attenuation_file),
            ("raman_gain_file", self.profiles.raman_gain_file),
        ):
            if not Path(raw_path).is_file():
                raise FileNotFoundError(f"{name} does not exist: {raw_path}")
        for unit, category in (
            (self.profiles.attenuation_wavelength_unit, "attenuation_wavelength"),
            (self.profiles.attenuation_value_unit, "attenuation_value"),
            (self.profiles.raman_frequency_unit, "raman_frequency"),
            (self.profiles.raman_gain_unit, "raman_gain"),
        ):
            normalize_profile_unit(category, unit)
        if not math.isfinite(self.profiles.raman_cutoff_hz) or self.profiles.raman_cutoff_hz <= 0:
            raise ValueError("profiles.raman_cutoff_hz must be finite and positive.")
        for label, path, table, x_variable, y_variable in (
            (
                "attenuation",
                self.profiles.attenuation_file,
                self.profiles.attenuation_mat_variable,
                self.profiles.attenuation_mat_x_variable,
                self.profiles.attenuation_mat_y_variable,
            ),
            (
                "raman",
                self.profiles.raman_gain_file,
                self.profiles.raman_mat_variable,
                self.profiles.raman_mat_x_variable,
                self.profiles.raman_mat_y_variable,
            ),
        ):
            if table and (x_variable or y_variable):
                raise ValueError(
                    f"Select either profiles.{label}_mat_variable or the x/y variable pair, not both."
                )
            if bool(x_variable) != bool(y_variable):
                raise ValueError(
                    f"profiles.{label}_mat_x_variable and {label}_mat_y_variable must be set together."
                )
            if (table or x_variable or y_variable) and Path(path).suffix.lower() != ".mat":
                raise ValueError(
                    f"MAT variable selectors require a .mat {label} profile file."
                )
        if self.signal.count < 1:
            raise ValueError("signal.count must be positive.")
        if not all(
            math.isfinite(value)
            for value in (
                self.signal.wavelength_start_nm,
                self.signal.wavelength_stop_nm,
                self.signal.input_power_w,
            )
        ):
            raise ValueError("Signal parameters must be finite.")
        if self.signal.wavelength_start_nm <= 0 or self.signal.wavelength_stop_nm <= 0:
            raise ValueError("Signal wavelengths must be positive.")
        if self.signal.wavelength_stop_nm < self.signal.wavelength_start_nm:
            raise ValueError("Signal wavelength range is reversed.")
        if self.signal.input_power_w < 0:
            raise ValueError("signal.input_power_w cannot be negative.")
        if not all(
            math.isfinite(value)
            for value in (
                self.fiber.length_m,
                self.fiber.keff,
                self.fiber.gamma,
                self.fiber.aeff_m2,
            )
        ):
            raise ValueError("Fiber parameters must be finite.")
        if self.fiber.length_m <= 0 or self.fiber.keff <= 0 or self.fiber.aeff_m2 <= 0:
            raise ValueError("Fiber length, keff, and effective area must be positive.")
        if self.fiber.gamma < 0:
            raise ValueError("fiber.gamma (Rayleigh backscatter coefficient) cannot be negative.")
        if not all(
            math.isfinite(value)
            for value in (
                self.noise.temperature_k,
                self.noise.reference_bandwidth_nm,
                self.noise.reference_bandwidth_hz,
                self.noise.spatial_step_m,
            )
        ):
            raise ValueError("Noise parameters must be finite.")
        if self.noise.temperature_k <= 0:
            raise ValueError("noise.temperature_k must be positive.")
        if self.noise.reference_bandwidth_nm < 0:
            raise ValueError("noise.reference_bandwidth_nm cannot be negative.")
        if self.noise.reference_bandwidth_nm == 0 and self.noise.reference_bandwidth_hz == 0:
            raise ValueError("Select a positive noise reference bandwidth.")
        if self.noise.reference_bandwidth_hz < 0:
            raise ValueError("noise.reference_bandwidth_hz cannot be negative.")
        if self.noise.spatial_step_m <= 0 or self.noise.max_spatial_steps < 1:
            raise ValueError("Noise spatial step and maximum step count must be positive.")
        if self.noise.polarization_modes not in {1, 2}:
            raise ValueError("noise.polarization_modes must be 1 or 2.")
        if self.noise.nf_reference not in {"raman_on_off", "span_input"}:
            raise ValueError(
                "noise.nf_reference must be 'raman_on_off' or 'span_input'."
            )
        if not all(
            math.isfinite(value)
            for value in (
                self.integrator.initial_step_m,
                self.integrator.minimum_step_m,
                self.integrator.tolerance,
                self.integrator.safety,
                self.integrator.error_exponent,
            )
        ):
            raise ValueError("Integrator parameters must be finite.")
        if self.integrator.initial_step_m <= 0 or self.integrator.minimum_step_m <= 0:
            raise ValueError("Integrator step sizes must be positive.")
        if self.integrator.minimum_step_m > self.integrator.initial_step_m:
            raise ValueError(
                "integrator.minimum_step_m cannot exceed integrator.initial_step_m."
            )
        if (
            self.integrator.tolerance <= 0
            or self.integrator.max_steps < 1
            or self.integrator.max_rejected_steps < 1
        ):
            raise ValueError("Integrator tolerance and max_steps are invalid.")
        if not 0.0 < self.integrator.safety <= 1.0 or self.integrator.error_exponent <= 0:
            raise ValueError(
                "Integrator safety must be in (0, 1] and error exponent must be positive."
            )
        if not all(
            math.isfinite(value)
            for value in (
                self.shooting.tolerance,
                self.shooting.finite_difference_relative_step,
                self.shooting.minimum_initial_scale,
                self.shooting.minimum_delta,
                self.shooting.primary_evaluation_fraction,
                self.shooting.minimum_relative_improvement,
            )
        ):
            raise ValueError("Shooting parameters must be finite.")
        if self.shooting.tolerance <= 0 or self.shooting.max_iterations < 1:
            raise ValueError("Shooting tolerance and max_iterations are invalid.")
        if self.shooting.finite_difference_relative_step <= 0:
            raise ValueError("shooting.finite_difference_relative_step must be positive.")
        if not 0.0 < self.shooting.minimum_initial_scale < 1.0:
            raise ValueError("shooting.minimum_initial_scale must be in (0, 1).")
        if self.shooting.minimum_delta <= 0:
            raise ValueError("shooting.minimum_delta must be positive.")
        if self.shooting.max_restarts < 1 or self.shooting.max_line_search < 1:
            raise ValueError("Shooting restart and line-search limits must be positive.")
        if self.shooting.max_function_evaluations < 1:
            raise ValueError("shooting.max_function_evaluations must be positive.")
        if not 0.0 < self.shooting.primary_evaluation_fraction <= 1.0:
            raise ValueError("shooting.primary_evaluation_fraction must be in (0, 1].")
        if self.shooting.robust_restarts < 1 or self.shooting.continuation_steps < 1:
            raise ValueError("Robust shooting restart and continuation limits must be positive.")
        if self.shooting.stagnation_iterations < 1:
            raise ValueError("shooting.stagnation_iterations must be positive.")
        if self.shooting.minimum_relative_improvement < 0:
            raise ValueError("shooting.minimum_relative_improvement cannot be negative.")
        if not math.isfinite(self.runtime.max_sample_seconds) or self.runtime.max_sample_seconds < 0:
            raise ValueError("runtime.max_sample_seconds cannot be negative.")
        if self.runtime.batch_size < 1 or self.runtime.workers < 0:
            raise ValueError("runtime.batch_size must be positive and workers non-negative.")
        if not self.runtime.device.strip():
            raise ValueError("runtime.device cannot be blank.")
        if self.runtime.backend not in {"numpy", "torch", "cuda", "cpu"}:
            raise ValueError(f"Unsupported backend: {self.runtime.backend}")
        if self.runtime.dtype not in {"float64", "float32"}:
            raise ValueError("runtime.dtype must be float64 or float32.")


def save_config_json(config: SolverConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(config.to_dict(), stream, ensure_ascii=False, indent=2)

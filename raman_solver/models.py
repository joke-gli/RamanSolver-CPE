from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

SPEED_OF_LIGHT_NM_HZ = 299792458.0e9


def make_json_safe(value: Any) -> Any:
    """Replace non-finite numeric values with JSON ``null`` recursively."""
    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _vector(values: Any, *, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return result


@dataclass(frozen=True)
class PumpConfiguration:
    forward_wavelength_nm: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    forward_power_w: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    backward_wavelength_nm: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    backward_power_w: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def __post_init__(self) -> None:
        fw = _vector(self.forward_wavelength_nm, name="forward_wavelength_nm")
        fp = _vector(self.forward_power_w, name="forward_power_w")
        bw = _vector(self.backward_wavelength_nm, name="backward_wavelength_nm")
        bp = _vector(self.backward_power_w, name="backward_power_w")
        if len(fw) != len(fp) or len(bw) != len(bp):
            raise ValueError("Each pump wavelength vector must match its power vector.")
        if np.any(fw <= 0) or np.any(bw <= 0):
            raise ValueError("Pump wavelengths must be positive.")
        if np.any(fp < 0) or np.any(bp < 0):
            raise ValueError("Pump powers cannot be negative.")
        if len(bw):
            # Coupled-power assembly expects backward pumps in descending frequency.
            order = np.argsort(-(SPEED_OF_LIGHT_NM_HZ / bw), kind="stable")
            bw = bw[order]
            bp = bp[order]
        object.__setattr__(self, "forward_wavelength_nm", fw)
        object.__setattr__(self, "forward_power_w", fp)
        object.__setattr__(self, "backward_wavelength_nm", bw)
        object.__setattr__(self, "backward_power_w", bp)

    @classmethod
    def backward(cls, wavelength_nm: Any, power_w: Any) -> PumpConfiguration:
        return cls(backward_wavelength_nm=wavelength_nm, backward_power_w=power_w)

    @property
    def forward_count(self) -> int:
        return len(self.forward_power_w)

    @property
    def backward_count(self) -> int:
        return len(self.backward_power_w)


@dataclass
class IntegrationStats:
    accepted_steps: int = 0
    rejected_steps: int = 0
    rate_evaluations: int = 0

    def add(self, other: IntegrationStats) -> None:
        self.accepted_steps += other.accepted_steps
        self.rejected_steps += other.rejected_steps
        self.rate_evaluations += other.rate_evaluations


@dataclass
class NoiseResult:
    """Noise spectra at the signal wavelengths.

    ASE PSDs and powers include the configured number of polarization modes.
    DRS is reported separately because coherent double-Rayleigh multipath noise
    is not, in general, interchangeable with ASE in a noise-figure formula.
    """

    reference_bandwidth_hz: np.ndarray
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
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def optional(values: np.ndarray | None):
            return None if values is None else values.tolist()

        return {
            "reference_bandwidth_hz": self.reference_bandwidth_hz.tolist(),
            "ase_forward_psd_w_per_hz": optional(self.ase_forward_psd_w_per_hz),
            "ase_backward_psd_w_per_hz": optional(self.ase_backward_psd_w_per_hz),
            "ase_forward_power_w": optional(self.ase_forward_power_w),
            "ase_backward_power_w": optional(self.ase_backward_power_w),
            "single_rayleigh_backward_power_w": optional(
                self.single_rayleigh_backward_power_w
            ),
            "double_rayleigh_forward_power_w": optional(
                self.double_rayleigh_forward_power_w
            ),
            "noise_figure_db": optional(self.noise_figure_db),
            "effective_noise_figure_db": optional(self.effective_noise_figure_db),
            "span_noise_figure_db": optional(self.span_noise_figure_db),
            "ase_osnr_db": optional(self.ase_osnr_db),
            "drs_to_signal_db": optional(self.drs_to_signal_db),
            "metadata": self.metadata,
        }


@dataclass
class SimulationResult:
    signal_wavelength_nm: np.ndarray
    gain_db: np.ndarray
    signal_output_power_w: np.ndarray
    pump_launch_power_w: np.ndarray
    shooting_error: float
    shooting_iterations: int
    converged: bool
    elapsed_seconds: float
    backend: str
    integration_stats: IntegrationStats
    noise: NoiseResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        payload = {
            "signal_wavelength_nm": self.signal_wavelength_nm.tolist(),
            "gain_db": self.gain_db.tolist(),
            "signal_output_power_w": self.signal_output_power_w.tolist(),
            "pump_launch_power_w": self.pump_launch_power_w.tolist(),
            "shooting_error": self.shooting_error,
            "shooting_iterations": self.shooting_iterations,
            "converged": self.converged,
            "elapsed_seconds": self.elapsed_seconds,
            "backend": self.backend,
            "integration_stats": {
                "accepted_steps": self.integration_stats.accepted_steps,
                "rejected_steps": self.integration_stats.rejected_steps,
                "rate_evaluations": self.integration_stats.rate_evaluations,
            },
            "noise": None if self.noise is None else self.noise.to_dict(),
            "metadata": self.metadata,
        }
        return make_json_safe(payload) if json_safe else payload

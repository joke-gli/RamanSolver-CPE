from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SolverConfig
from .models import SPEED_OF_LIGHT_NM_HZ


def load_numeric_profile(path: str, variable: str = "") -> np.ndarray:
    profile_path = Path(path)
    suffix = profile_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        import pandas as pd

        values = pd.read_excel(profile_path, header=None).select_dtypes(include=[np.number]).to_numpy()
    elif suffix == ".csv":
        values = np.loadtxt(profile_path, delimiter=",", dtype=np.float64)
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:  # pragma: no cover - optional format
            raise RuntimeError("scipy is required to read MATLAB .mat parameter files.") from exc
        payload = loadmat(profile_path)
        if variable:
            if variable not in payload:
                raise KeyError(f"Variable {variable!r} was not found in {profile_path}.")
            values = payload[variable]
        else:
            candidates = [
                value
                for key, value in payload.items()
                if not key.startswith("__")
                and isinstance(value, np.ndarray)
                and value.ndim == 2
                and value.shape[1] >= 2
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Select a .mat variable explicitly; found {len(candidates)} numeric table candidates."
                )
            values = candidates[0]
    else:
        values = np.loadtxt(profile_path, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"Profile {profile_path} must be a numeric table with at least two columns.")
    return values[:, :2]


def linear_interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """MATLAB interp1(..., 'linear', 'extrap') equivalent for sorted xp."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1)
    indices = np.searchsorted(xp, flat, side="left")
    left = np.clip(indices - 1, 0, len(xp) - 2)
    right = left + 1
    ratio = (flat - xp[left]) / (xp[right] - xp[left])
    values = fp[left] + ratio * (fp[right] - fp[left])
    return values.reshape(x.shape)


@dataclass(frozen=True)
class PhysicalProfiles:
    attenuation_wavelength_nm: np.ndarray
    attenuation_db_per_km: np.ndarray
    raman_frequency_hz: np.ndarray
    raman_gain: np.ndarray
    cutoff_hz: float

    @classmethod
    def load(cls, config: SolverConfig) -> PhysicalProfiles:
        attenuation = load_numeric_profile(
            config.profiles.attenuation_file, config.profiles.attenuation_variable
        )
        raman = load_numeric_profile(
            config.profiles.raman_gain_file, config.profiles.raman_gain_variable
        )
        attenuation = attenuation.copy()
        raman = raman.copy()
        attenuation[:, 0] *= config.profiles.attenuation_x_scale
        attenuation[:, 1] *= config.profiles.attenuation_y_scale
        raman[:, 0] *= config.profiles.raman_frequency_scale
        raman[:, 1] *= config.profiles.raman_gain_scale
        if attenuation.ndim != 2 or attenuation.shape[1] < 2:
            raise ValueError("Attenuation profile must contain at least two columns.")
        if raman.ndim != 2 or raman.shape[1] < 2:
            raise ValueError("Raman gain profile must contain at least two columns.")
        if np.any(np.diff(attenuation[:, 0]) <= 0) or np.any(np.diff(raman[:, 0]) <= 0):
            raise ValueError("Profile coordinates must be strictly increasing.")
        return cls(
            attenuation_wavelength_nm=attenuation[:, 0],
            attenuation_db_per_km=attenuation[:, 1],
            raman_frequency_hz=raman[:, 0],
            raman_gain=raman[:, 1],
            cutoff_hz=float(config.profiles.raman_cutoff_hz),
        )

    def attenuation_per_m(self, wavelength_nm: np.ndarray) -> np.ndarray:
        db_per_km = linear_interp_extrap(
            wavelength_nm,
            self.attenuation_wavelength_nm,
            self.attenuation_db_per_km,
        )
        return db_per_km * 1.0e-4 * np.log(10.0)

    def raman_matrix(self, frequency_hz: np.ndarray) -> np.ndarray:
        differences = np.abs(frequency_hz[:, None] - frequency_hz[None, :])
        values = linear_interp_extrap(differences, self.raman_frequency_hz, self.raman_gain)
        return np.where(differences >= self.cutoff_hz, 0.0, values)


def build_rate_system(
    wavelength_nm: np.ndarray,
    direction: np.ndarray,
    profiles: PhysicalProfiles,
    *,
    keff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rate = bias + matrix @ power for the legacy Raman equations."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=np.float64).reshape(-1)
    direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    if len(wavelength_nm) != len(direction):
        raise ValueError("Wavelength and propagation direction sizes differ.")
    frequency = SPEED_OF_LIGHT_NM_HZ / wavelength_nm
    attenuation = profiles.attenuation_per_m(wavelength_nm)
    gr = profiles.raman_matrix(frequency)
    fi = frequency[:, None]
    fj = frequency[None, :]
    coupling = np.zeros_like(gr)
    higher = fj > fi
    lower = fj < fi
    coupling[higher] = gr[higher] / keff
    frequency_ratio = np.broadcast_to(fi / fj, gr.shape)
    coupling[lower] = -frequency_ratio[lower] * gr[lower] / keff
    bias = direction * (-attenuation)
    matrix = direction[:, None] * coupling
    return bias, matrix, frequency

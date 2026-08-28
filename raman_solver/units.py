from __future__ import annotations

import math

import numpy as np

PROFILE_UNIT_OPTIONS = {
    "attenuation_wavelength": ("nm", "um", "m"),
    "attenuation_value": ("db/km", "db/m", "1/km", "1/m"),
    "raman_frequency": ("hz", "khz", "mhz", "ghz", "thz"),
    "raman_gain": ("1/(w*m)", "1/(w*km)", "m/w"),
}


def _unit_key(value: str) -> str:
    return (
        str(value)
        .strip()
        .casefold()
        .replace(" ", "")
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("·", "*")
    )


_ALIASES = {
    "attenuation_wavelength": {
        "nm": "nm",
        "nanometer": "nm",
        "nanometers": "nm",
        "um": "um",
        "micrometer": "um",
        "micrometers": "um",
        "m": "m",
        "meter": "m",
        "meters": "m",
    },
    "attenuation_value": {
        "db/km": "db/km",
        "dbperkm": "db/km",
        "dbkm^-1": "db/km",
        "db/m": "db/m",
        "dbperm": "db/m",
        "dbm^-1": "db/m",
        "1/km": "1/km",
        "km^-1": "1/km",
        "km-1": "1/km",
        "1/m": "1/m",
        "m^-1": "1/m",
        "m-1": "1/m",
    },
    "raman_frequency": {
        "hz": "hz",
        "khz": "khz",
        "mhz": "mhz",
        "ghz": "ghz",
        "thz": "thz",
    },
    "raman_gain": {
        "1/(w*m)": "1/(w*m)",
        "1/(wm)": "1/(w*m)",
        "1/w/m": "1/(w*m)",
        "w^-1*m^-1": "1/(w*m)",
        "w^-1m^-1": "1/(w*m)",
        "w-1m-1": "1/(w*m)",
        "1/(w*km)": "1/(w*km)",
        "1/(wkm)": "1/(w*km)",
        "1/w/km": "1/(w*km)",
        "w^-1*km^-1": "1/(w*km)",
        "w^-1km^-1": "1/(w*km)",
        "w-1km-1": "1/(w*km)",
        "m/w": "m/w",
        "m*w^-1": "m/w",
        "mw^-1": "m/w",
    },
}


def normalize_profile_unit(category: str, unit: str) -> str:
    if category not in PROFILE_UNIT_OPTIONS:
        raise KeyError(f"Unknown profile-unit category: {category}")
    key = _unit_key(unit)
    try:
        return _ALIASES[category][key]
    except KeyError as exc:
        supported = ", ".join(PROFILE_UNIT_OPTIONS[category])
        raise ValueError(
            f"Unsupported {category} unit {unit!r}; choose one of: {supported}."
        ) from exc


def wavelength_to_nm(values: np.ndarray, unit: str) -> np.ndarray:
    canonical = normalize_profile_unit("attenuation_wavelength", unit)
    factor = {"nm": 1.0, "um": 1.0e3, "m": 1.0e9}[canonical]
    return np.asarray(values, dtype=np.float64) * factor


def attenuation_to_db_per_km(values: np.ndarray, unit: str) -> np.ndarray:
    canonical = normalize_profile_unit("attenuation_value", unit)
    values = np.asarray(values, dtype=np.float64)
    if canonical == "db/km":
        return values.copy()
    if canonical == "db/m":
        return values * 1.0e3
    if canonical == "1/km":
        return values * (10.0 / math.log(10.0))
    return values * (1.0e3 * 10.0 / math.log(10.0))


def frequency_to_hz(values: np.ndarray, unit: str) -> np.ndarray:
    canonical = normalize_profile_unit("raman_frequency", unit)
    factor = {
        "hz": 1.0,
        "khz": 1.0e3,
        "mhz": 1.0e6,
        "ghz": 1.0e9,
        "thz": 1.0e12,
    }[canonical]
    return np.asarray(values, dtype=np.float64) * factor


def raman_gain_to_per_watt_m(
    values: np.ndarray,
    unit: str,
    *,
    effective_area_m2: float,
) -> np.ndarray:
    canonical = normalize_profile_unit("raman_gain", unit)
    values = np.asarray(values, dtype=np.float64)
    if canonical == "1/(w*m)":
        return values.copy()
    if canonical == "1/(w*km)":
        return values / 1.0e3
    if effective_area_m2 <= 0.0 or not math.isfinite(effective_area_m2):
        raise ValueError(
            "fiber.aeff_m2 must be finite and positive when raman_gain_unit='m/w'."
        )
    return values / effective_area_m2

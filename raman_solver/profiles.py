from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SolverConfig
from .models import SPEED_OF_LIGHT_NM_HZ
from .units import (
    attenuation_to_db_per_km,
    frequency_to_hz,
    raman_gain_to_per_watt_m,
    wavelength_to_nm,
)

PROFILE_INPUT_SUFFIXES = {".dat", ".txt", ".csv", ".xlsx", ".xls", ".mat"}


def _real_numeric_array(value, *, label: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{label} is not numeric.")
    if np.iscomplexobj(array):
        if np.any(array.imag != 0.0):
            raise ValueError(f"{label} contains complex values.")
        array = array.real
    return np.asarray(array, dtype=np.float64)


def _coerce_two_column_table(value, *, label: str) -> np.ndarray:
    array = _real_numeric_array(value, label=label)
    if array.ndim != 2:
        raise ValueError(f"{label} must be a two-dimensional numeric table.")
    if array.shape[1] == 2:
        table = array
    elif array.shape[0] == 2:
        table = array.T
    else:
        raise ValueError(
            f"{label} must have shape [rows, 2] or [2, rows], got {array.shape}."
        )
    if len(table) < 2:
        raise ValueError(f"{label} must contain at least two rows.")
    if not np.isfinite(table).all():
        raise ValueError(f"{label} contains NaN or infinite values.")
    return np.ascontiguousarray(table, dtype=np.float64)


def _coerce_vector(value, *, label: str) -> np.ndarray:
    array = _real_numeric_array(value, label=label).squeeze()
    if array.ndim != 1:
        raise ValueError(f"{label} must be a numeric vector.")
    if len(array) < 2 or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain at least two finite values.")
    return array


def _load_mat_profile(
    path: Path,
    *,
    variable: str,
    x_variable: str,
    y_variable: str,
) -> np.ndarray:
    from scipy.io import loadmat

    try:
        payload = loadmat(path)
    except NotImplementedError as exc:
        raise ValueError(
            f"{path} uses an HDF5-based MAT format that scipy.io.loadmat cannot read; "
            "export it as a level-5/7.2 MAT file or a two-column CSV file."
        ) from exc
    public = {key: value for key, value in payload.items() if not key.startswith("__")}
    if variable and (x_variable or y_variable):
        raise ValueError("Select either one MAT table variable or an x/y variable pair.")
    if bool(x_variable) != bool(y_variable):
        raise ValueError("MAT x_variable and y_variable must be specified together.")
    if variable:
        if variable not in public:
            raise KeyError(
                f"MAT variable {variable!r} was not found in {path}; available variables: "
                f"{sorted(public)}."
            )
        return _coerce_two_column_table(
            public[variable], label=f"MAT variable {variable!r}"
        )
    if x_variable:
        missing = [name for name in (x_variable, y_variable) if name not in public]
        if missing:
            raise KeyError(
                f"MAT variables {missing} were not found in {path}; available variables: "
                f"{sorted(public)}."
            )
        x_values = _coerce_vector(
            public[x_variable], label=f"MAT variable {x_variable!r}"
        )
        y_values = _coerce_vector(
            public[y_variable], label=f"MAT variable {y_variable!r}"
        )
        if x_values.shape != y_values.shape:
            raise ValueError(
                f"MAT axis/value variables have different lengths: "
                f"{len(x_values)} and {len(y_values)}."
            )
        return np.column_stack((x_values, y_values))

    candidates: dict[str, np.ndarray] = {}
    for name, value in public.items():
        try:
            candidates[name] = _coerce_two_column_table(
                value, label=f"MAT variable {name!r}"
            )
        except ValueError:
            continue
    if len(candidates) != 1:
        raise ValueError(
            f"MAT profile auto-selection requires exactly one two-column numeric table; "
            f"found {sorted(candidates)}. Set the MAT variable fields explicitly."
        )
    return next(iter(candidates.values()))


def _load_dataframe_profile(path: Path) -> np.ndarray:
    import pandas as pd

    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, header=None, comment="#")
    else:
        frame = pd.read_excel(path, header=None)
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if numeric.isna().any().any():
        raise ValueError(f"Profile {path} contains partially non-numeric rows or columns.")
    return _coerce_two_column_table(numeric.to_numpy(), label=f"Profile {path}")


def load_numeric_profile(
    path: str | Path,
    *,
    variable: str = "",
    x_variable: str = "",
    y_variable: str = "",
) -> np.ndarray:
    """Load a strict two-column profile from text, spreadsheet, or MAT input."""
    profile_path = Path(path)
    suffix = profile_path.suffix.lower()
    if suffix not in PROFILE_INPUT_SUFFIXES:
        supported = ", ".join(sorted(PROFILE_INPUT_SUFFIXES))
        raise ValueError(
            f"Unsupported profile format {profile_path.suffix!r}; choose one of: {supported}."
        )
    if suffix == ".mat":
        return _load_mat_profile(
            profile_path,
            variable=variable.strip(),
            x_variable=x_variable.strip(),
            y_variable=y_variable.strip(),
        )
    if variable or x_variable or y_variable:
        raise ValueError("MAT variable selectors can only be used with .mat profiles.")
    if suffix in {".csv", ".xlsx", ".xls"}:
        return _load_dataframe_profile(profile_path)
    try:
        values = np.loadtxt(profile_path, dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read numeric profile {profile_path}: {exc}") from exc
    return _coerce_two_column_table(values, label=f"Profile {profile_path}")


def convert_profile_table(
    table: np.ndarray,
    *,
    kind: str,
    x_unit: str,
    y_unit: str,
    effective_area_m2: float,
) -> tuple[np.ndarray, tuple[str, str]]:
    """Convert a loaded profile to the solver's documented canonical file units."""
    table = _coerce_two_column_table(table, label=f"{kind} profile")
    if kind == "attenuation":
        converted = np.column_stack(
            (
                wavelength_to_nm(table[:, 0], x_unit),
                attenuation_to_db_per_km(table[:, 1], y_unit),
            )
        )
        _validate_converted_profile(converted, kind=kind)
        return converted, ("nm", "db/km")
    if kind == "raman":
        converted = np.column_stack(
            (
                frequency_to_hz(table[:, 0], x_unit),
                raman_gain_to_per_watt_m(
                    table[:, 1], y_unit, effective_area_m2=effective_area_m2
                ),
            )
        )
        _validate_converted_profile(converted, kind=kind)
        return converted, ("hz", "1/(w*m)")
    raise ValueError("Profile kind must be 'attenuation' or 'raman'.")


def _validate_converted_profile(table: np.ndarray, *, kind: str) -> None:
    if np.any(np.diff(table[:, 0]) <= 0.0):
        raise ValueError(
            f"{kind.capitalize()} profile coordinates must be strictly increasing "
            "after unit conversion."
        )
    if kind == "attenuation":
        if np.any(table[:, 0] <= 0.0):
            raise ValueError("Attenuation wavelengths must be positive after unit conversion.")
        if np.any(table[:, 1] < 0.0):
            raise ValueError("Attenuation coefficients cannot be negative.")
        return
    if np.any(table[:, 0] < 0.0) or table[-1, 0] > 1.0e16:
        raise ValueError(
            "Raman frequency shifts must lie in [0, 1e16] Hz after unit conversion."
        )
    if np.any(table[:, 1] < 0.0) or not np.any(table[:, 1] > 0.0):
        raise ValueError("Raman gain coefficients must be non-negative and not all zero.")


def convert_profile_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    kind: str,
    x_unit: str,
    y_unit: str,
    effective_area_m2: float = 100.0e-12,
    variable: str = "",
    x_variable: str = "",
    y_variable: str = "",
) -> dict[str, object]:
    """Read, unit-normalize, and export a profile as numeric CSV/DAT/TXT."""
    source = Path(input_path)
    destination = Path(output_path)
    if destination.suffix.lower() not in {".csv", ".dat", ".txt"}:
        raise ValueError("Converted profile output must use .csv, .dat, or .txt.")
    table = load_numeric_profile(
        source,
        variable=variable,
        x_variable=x_variable,
        y_variable=y_variable,
    )
    converted, units = convert_profile_table(
        table,
        kind=kind,
        x_unit=x_unit,
        y_unit=y_unit,
        effective_area_m2=effective_area_m2,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    delimiter = "," if destination.suffix.lower() == ".csv" else "\t"
    np.savetxt(destination, converted, delimiter=delimiter, fmt="%.17g")
    return {
        "kind": kind,
        "input": str(source.resolve()),
        "output": str(destination.resolve()),
        "rows": int(len(converted)),
        "x_unit": units[0],
        "y_unit": units[1],
    }


def linear_interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation with linear extrapolation for sorted coordinates."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1)
    indices = np.searchsorted(xp, flat, side="left")
    left = np.clip(indices - 1, 0, len(xp) - 2)
    right = left + 1
    ratio = (flat - xp[left]) / (xp[right] - xp[left])
    values = fp[left] + ratio * (fp[right] - fp[left])
    return values.reshape(x.shape)


def _require_coverage(
    values: np.ndarray,
    coordinates: np.ndarray,
    *,
    profile_name: str,
) -> None:
    if values.size == 0:
        return
    lower = float(coordinates[0])
    upper = float(coordinates[-1])
    scale = max(abs(lower), abs(upper), 1.0)
    tolerance = 64.0 * np.finfo(np.float64).eps * scale
    requested_lower = float(np.min(values))
    requested_upper = float(np.max(values))
    if requested_lower < lower - tolerance or requested_upper > upper + tolerance:
        raise ValueError(
            f"{profile_name} profile range [{lower:.9g}, {upper:.9g}] does not cover "
            f"requested values [{requested_lower:.9g}, {requested_upper:.9g}]. "
            "Check the declared units or enable profiles.allow_profile_extrapolation."
        )


@dataclass(frozen=True)
class PhysicalProfiles:
    attenuation_wavelength_nm: np.ndarray
    attenuation_db_per_km: np.ndarray
    raman_frequency_hz: np.ndarray
    raman_gain: np.ndarray
    cutoff_hz: float
    allow_extrapolation: bool = False

    @classmethod
    def load(cls, config: SolverConfig) -> PhysicalProfiles:
        profile_config = config.profiles
        attenuation_raw = load_numeric_profile(
            profile_config.attenuation_file,
            variable=profile_config.attenuation_mat_variable,
            x_variable=profile_config.attenuation_mat_x_variable,
            y_variable=profile_config.attenuation_mat_y_variable,
        )
        raman_raw = load_numeric_profile(
            profile_config.raman_gain_file,
            variable=profile_config.raman_mat_variable,
            x_variable=profile_config.raman_mat_x_variable,
            y_variable=profile_config.raman_mat_y_variable,
        )
        attenuation = np.column_stack(
            (
                wavelength_to_nm(
                    attenuation_raw[:, 0], profile_config.attenuation_wavelength_unit
                ),
                attenuation_to_db_per_km(
                    attenuation_raw[:, 1], profile_config.attenuation_value_unit
                ),
            )
        )
        raman = np.column_stack(
            (
                frequency_to_hz(
                    raman_raw[:, 0], profile_config.raman_frequency_unit
                ),
                raman_gain_to_per_watt_m(
                    raman_raw[:, 1],
                    profile_config.raman_gain_unit,
                    effective_area_m2=config.fiber.aeff_m2,
                ),
            )
        )
        _validate_converted_profile(attenuation, kind="attenuation")
        _validate_converted_profile(raman, kind="raman")
        if (
            not profile_config.allow_profile_extrapolation
            and (
                raman[0, 0] > 0.0
                or raman[-1, 0] < profile_config.raman_cutoff_hz
            )
        ):
            raise ValueError(
                "Raman profile must cover zero through profiles.raman_cutoff_hz; "
                "check the frequency unit or enable profiles.allow_profile_extrapolation."
            )
        return cls(
            attenuation_wavelength_nm=attenuation[:, 0],
            attenuation_db_per_km=attenuation[:, 1],
            raman_frequency_hz=raman[:, 0],
            raman_gain=raman[:, 1],
            cutoff_hz=float(profile_config.raman_cutoff_hz),
            allow_extrapolation=bool(profile_config.allow_profile_extrapolation),
        )

    def attenuation_per_m(self, wavelength_nm: np.ndarray) -> np.ndarray:
        wavelength_nm = np.asarray(wavelength_nm, dtype=np.float64)
        if not self.allow_extrapolation:
            _require_coverage(
                wavelength_nm,
                self.attenuation_wavelength_nm,
                profile_name="Attenuation wavelength",
            )
        db_per_km = linear_interp_extrap(
            wavelength_nm,
            self.attenuation_wavelength_nm,
            self.attenuation_db_per_km,
        )
        return db_per_km * 1.0e-4 * np.log(10.0)

    def raman_matrix(self, frequency_hz: np.ndarray) -> np.ndarray:
        differences = np.abs(frequency_hz[:, None] - frequency_hz[None, :])
        active = differences < self.cutoff_hz
        if not self.allow_extrapolation:
            _require_coverage(
                differences[active],
                self.raman_frequency_hz,
                profile_name="Raman frequency-shift",
            )
        values = linear_interp_extrap(
            differences, self.raman_frequency_hz, self.raman_gain
        )
        return np.where(active, values, 0.0)


def build_rate_system(
    wavelength_nm: np.ndarray,
    direction: np.ndarray,
    profiles: PhysicalProfiles,
    *,
    keff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the coupled-power rate system: rate = bias + matrix @ power."""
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

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from raman_solver.batch import infer_pump_columns, solve_backward_batch
from raman_solver.config import SolverConfig
from raman_solver.io import read_table
from raman_solver.models import PumpConfiguration
from raman_solver.solver import RamanSolver
from raman_solver.units import PROFILE_UNIT_OPTIONS

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "data" / "default.toml"


def persist_upload(upload, category: str) -> str | None:
    if upload is None:
        return None
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = Path(tempfile.gettempdir()) / "raman_solver_uploads" / category
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}_{upload.name}"
    if not path.exists():
        path.write_bytes(data)
    return str(path.resolve())


def base_config() -> SolverConfig:
    uploaded = st.sidebar.file_uploader(
        "Import configuration",
        type=["toml", "json", "yaml", "yml"],
        help="Uploaded values initialize every setting in the interface.",
    )
    if uploaded is not None:
        path = persist_upload(uploaded, "config")
        return SolverConfig.from_file(path)
    path_text = st.sidebar.text_input("Local configuration file", str(DEFAULT_CONFIG_PATH.resolve()))
    return SolverConfig.from_file(path_text)


def build_config(base: SolverConfig) -> SolverConfig:
    payload = base.to_dict()
    st.sidebar.header("Solver settings")
    with st.sidebar.expander("Physical profile files", expanded=True):
        st.caption(
            "Bundled profile values are sourced from a VPI parameter file. "
            "Every imported profile requires explicit physical units."
        )
        attenuation_upload = st.file_uploader(
            "Attenuation profile",
            key="attenuation",
            type=["dat", "txt", "csv", "xlsx", "xls", "mat"],
        )
        raman_upload = st.file_uploader(
            "Raman-gain profile",
            key="raman",
            type=["dat", "txt", "csv", "xlsx", "xls", "mat"],
        )
        payload["profiles"]["attenuation_file"] = st.text_input(
            "Attenuation file path",
            persist_upload(attenuation_upload, "profiles") or payload["profiles"]["attenuation_file"],
        )
        payload["profiles"]["raman_gain_file"] = st.text_input(
            "Raman-gain file path",
            persist_upload(raman_upload, "profiles") or payload["profiles"]["raman_gain_file"],
        )
        payload["profiles"]["raman_cutoff_hz"] = st.number_input(
            "Raman frequency-shift cutoff / Hz", value=float(payload["profiles"]["raman_cutoff_hz"]), format="%.6e"
        )
        unit_columns = st.columns(2)
        attenuation_wavelength_units = list(PROFILE_UNIT_OPTIONS["attenuation_wavelength"])
        attenuation_value_units = list(PROFILE_UNIT_OPTIONS["attenuation_value"])
        raman_frequency_units = list(PROFILE_UNIT_OPTIONS["raman_frequency"])
        raman_gain_units = list(PROFILE_UNIT_OPTIONS["raman_gain"])
        payload["profiles"]["attenuation_wavelength_unit"] = unit_columns[0].selectbox(
            "Attenuation wavelength unit",
            attenuation_wavelength_units,
            index=attenuation_wavelength_units.index(payload["profiles"]["attenuation_wavelength_unit"]),
        )
        payload["profiles"]["attenuation_value_unit"] = unit_columns[1].selectbox(
            "Attenuation value unit",
            attenuation_value_units,
            index=attenuation_value_units.index(payload["profiles"]["attenuation_value_unit"]),
        )
        payload["profiles"]["raman_frequency_unit"] = unit_columns[0].selectbox(
            "Raman frequency-shift unit",
            raman_frequency_units,
            index=raman_frequency_units.index(payload["profiles"]["raman_frequency_unit"]),
        )
        payload["profiles"]["raman_gain_unit"] = unit_columns[1].selectbox(
            "Raman-gain unit",
            raman_gain_units,
            index=raman_gain_units.index(payload["profiles"]["raman_gain_unit"]),
        )
        st.caption(
            "Use one MAT table variable containing two columns, or provide separate x/y vector names. "
            "Leave all names blank only when the MAT file has exactly one numeric two-column table."
        )
        attenuation_mat_columns = st.columns(3)
        payload["profiles"]["attenuation_mat_variable"] = attenuation_mat_columns[0].text_input(
            "Attenuation MAT table variable", payload["profiles"]["attenuation_mat_variable"]
        )
        payload["profiles"]["attenuation_mat_x_variable"] = attenuation_mat_columns[1].text_input(
            "Attenuation MAT x variable", payload["profiles"]["attenuation_mat_x_variable"]
        )
        payload["profiles"]["attenuation_mat_y_variable"] = attenuation_mat_columns[2].text_input(
            "Attenuation MAT y variable", payload["profiles"]["attenuation_mat_y_variable"]
        )
        raman_mat_columns = st.columns(3)
        payload["profiles"]["raman_mat_variable"] = raman_mat_columns[0].text_input(
            "Raman MAT table variable", payload["profiles"]["raman_mat_variable"]
        )
        payload["profiles"]["raman_mat_x_variable"] = raman_mat_columns[1].text_input(
            "Raman MAT x variable", payload["profiles"]["raman_mat_x_variable"]
        )
        payload["profiles"]["raman_mat_y_variable"] = raman_mat_columns[2].text_input(
            "Raman MAT y variable", payload["profiles"]["raman_mat_y_variable"]
        )
        payload["profiles"]["allow_profile_extrapolation"] = st.checkbox(
            "Allow physical-profile extrapolation",
            value=bool(payload["profiles"]["allow_profile_extrapolation"]),
            help="Disabled by default so an out-of-range wavelength or Raman shift fails explicitly.",
        )

    with st.sidebar.expander("Signal grid", expanded=True):
        payload["signal"]["wavelength_start_nm"] = st.number_input(
            "Start wavelength / nm", value=float(payload["signal"]["wavelength_start_nm"])
        )
        payload["signal"]["wavelength_stop_nm"] = st.number_input(
            "Stop wavelength / nm", value=float(payload["signal"]["wavelength_stop_nm"])
        )
        payload["signal"]["count"] = st.number_input(
            "Signal points", min_value=1, value=int(payload["signal"]["count"]), step=1
        )
        payload["signal"]["input_power_w"] = st.number_input(
            "Input power per signal / W", min_value=0.0, value=float(payload["signal"]["input_power_w"]), format="%.6e"
        )

    with st.sidebar.expander("Fiber parameters"):
        st.caption(
            "gamma is the Rayleigh backscatter coefficient in 1/m. "
            "Effective area is used when an imported Raman-gain profile is declared in m/W."
        )
        payload["fiber"]["length_m"] = st.number_input(
            "Length / m", min_value=1.0, value=float(payload["fiber"]["length_m"])
        )
        payload["fiber"]["keff"] = st.number_input(
            "Polarization-degeneracy factor keff", min_value=1.0e-12, value=float(payload["fiber"]["keff"])
        )
        payload["fiber"]["gamma"] = st.number_input(
            "Rayleigh coefficient gamma / 1/m", value=float(payload["fiber"]["gamma"]), format="%.6e"
        )
        payload["fiber"]["aeff_m2"] = st.number_input(
            "Effective area / m²", value=float(payload["fiber"]["aeff_m2"]), format="%.6e"
        )

    with st.sidebar.expander("ASE / DRS / NF (optional)", expanded=True):
        calculation_columns = st.columns(3)
        payload["noise"]["calculate_ase"] = calculation_columns[0].checkbox(
            "ASE", value=bool(payload["noise"]["calculate_ase"])
        )
        payload["noise"]["calculate_drs"] = calculation_columns[1].checkbox(
            "DRS", value=bool(payload["noise"]["calculate_drs"])
        )
        payload["noise"]["calculate_nf"] = calculation_columns[2].checkbox(
            "NF", value=bool(payload["noise"]["calculate_nf"])
        )
        if payload["noise"]["calculate_nf"] and not payload["noise"]["calculate_ase"]:
            st.caption("NF computes its ASE dependency internally but reports only the selected NF output.")
        payload["noise"]["temperature_k"] = st.number_input(
            "Fiber temperature / K",
            min_value=1.0,
            value=float(payload["noise"]["temperature_k"]),
        )
        bandwidth_columns = st.columns(2)
        payload["noise"]["reference_bandwidth_nm"] = bandwidth_columns[0].number_input(
            "Reference bandwidth / nm",
            min_value=1.0e-6,
            value=float(payload["noise"]["reference_bandwidth_nm"]),
            format="%.6g",
            help="Converted at each signal wavelength when the Hz value is zero. 0.1 nm is a common OSNR reference bandwidth.",
        )
        payload["noise"]["reference_bandwidth_hz"] = bandwidth_columns[1].number_input(
            "Fixed reference bandwidth / Hz (0 = convert from nm)",
            min_value=0.0,
            value=float(payload["noise"]["reference_bandwidth_hz"]),
            format="%.6e",
        )
        payload["noise"]["spatial_step_m"] = st.number_input(
            "Noise spatial step / m",
            min_value=1.0,
            value=float(payload["noise"]["spatial_step_m"]),
        )
        payload["noise"]["max_spatial_steps"] = st.number_input(
            "Maximum noise spatial steps",
            min_value=1,
            value=int(payload["noise"]["max_spatial_steps"]),
            step=1,
            help="Hard work limit; the direct ASE boundary solution contains no unbounded convergence loop.",
        )
        payload["noise"]["polarization_modes"] = st.selectbox(
            "Reported polarization modes",
            [2, 1],
            index=0 if int(payload["noise"]["polarization_modes"]) == 2 else 1,
        )
        payload["noise"]["include_rayleigh_in_ase"] = st.checkbox(
            "Include bidirectional Rayleigh coupling in ASE",
            value=bool(payload["noise"]["include_rayleigh_in_ase"]),
        )
        reference_options = {
            "Raman effective NF (on/off gain)": "raman_on_off",
            "Full-span input-referenced NF (net gain)": "span_input",
        }
        current_reference = payload["noise"]["nf_reference"]
        selected_reference = st.selectbox(
            "NF reference plane",
            list(reference_options),
            index=list(reference_options.values()).index(current_reference),
        )
        payload["noise"]["nf_reference"] = reference_options[selected_reference]

    with st.sidebar.expander("RKF integrator"):
        payload["integrator"]["initial_step_m"] = st.number_input(
            "Initial step / m", min_value=1.0, value=float(payload["integrator"]["initial_step_m"])
        )
        payload["integrator"]["minimum_step_m"] = st.number_input(
            "Minimum step / m", min_value=1.0, value=float(payload["integrator"]["minimum_step_m"])
        )
        payload["integrator"]["tolerance"] = st.number_input(
            "Local error tolerance", min_value=1.0e-16, value=float(payload["integrator"]["tolerance"]), format="%.3e"
        )
        payload["integrator"]["max_steps"] = st.number_input(
            "Maximum accepted steps", min_value=1, value=int(payload["integrator"]["max_steps"]), step=1
        )
        payload["integrator"]["max_rejected_steps"] = st.number_input(
            "Maximum rejected steps",
            min_value=1,
            value=int(payload["integrator"]["max_rejected_steps"]),
            step=1,
            help="Stops the sample at the limit to prevent ineffective adaptive-step loops.",
        )
        payload["integrator"]["safety"] = st.number_input(
            "Adaptive safety factor", min_value=0.01, max_value=1.0, value=float(payload["integrator"]["safety"])
        )
        payload["integrator"]["error_exponent"] = st.number_input(
            "Step-error exponent", min_value=0.001, value=float(payload["integrator"]["error_exponent"])
        )

    with st.sidebar.expander("Backward-pump shooting"):
        payload["shooting"]["tolerance"] = st.number_input(
            "Output-boundary tolerance / W", min_value=1.0e-12, value=float(payload["shooting"]["tolerance"]), format="%.3e"
        )
        payload["shooting"]["max_iterations"] = st.number_input(
            "Maximum Newton iterations", min_value=1, value=int(payload["shooting"]["max_iterations"]), step=1
        )
        payload["shooting"]["finite_difference_relative_step"] = st.number_input(
            "Finite-difference relative step",
            min_value=1.0e-8,
            value=float(payload["shooting"]["finite_difference_relative_step"]),
            format="%.3e",
        )
        payload["shooting"]["minimum_initial_scale"] = st.number_input(
            "Minimum initial scale",
            min_value=1.0e-12,
            value=float(payload["shooting"]["minimum_initial_scale"]),
            format="%.3e",
        )
        payload["shooting"]["minimum_delta"] = st.number_input(
            "Minimum Newton increment",
            min_value=0.0,
            value=float(payload["shooting"]["minimum_delta"]),
            format="%.3e",
        )
        payload["shooting"]["max_restarts"] = st.number_input(
            "Maximum restarts", min_value=1, value=int(payload["shooting"]["max_restarts"]), step=1
        )
        payload["shooting"]["max_line_search"] = st.number_input(
            "Maximum line-search steps", min_value=1, value=int(payload["shooting"]["max_line_search"]), step=1
        )
        payload["shooting"]["robust_fallback"] = st.checkbox(
            "Enable robust fallback after Newton failure",
            value=bool(payload["shooting"]["robust_fallback"]),
        )
        payload["shooting"]["max_function_evaluations"] = st.number_input(
            "Maximum endpoint integrations per sample",
            min_value=1,
            value=int(payload["shooting"]["max_function_evaluations"]),
            step=1,
        )
        payload["shooting"]["primary_evaluation_fraction"] = st.number_input(
            "Primary Newton budget fraction",
            min_value=0.01,
            max_value=1.0,
            value=float(payload["shooting"]["primary_evaluation_fraction"]),
        )
        payload["shooting"]["robust_restarts"] = st.number_input(
            "Robust fallback starts",
            min_value=1,
            value=int(payload["shooting"]["robust_restarts"]),
            step=1,
        )
        payload["shooting"]["continuation_steps"] = st.number_input(
            "Continuation stages",
            min_value=1,
            value=int(payload["shooting"]["continuation_steps"]),
            step=1,
        )
        payload["shooting"]["stagnation_iterations"] = st.number_input(
            "Stagnation iterations",
            min_value=1,
            value=int(payload["shooting"]["stagnation_iterations"]),
            step=1,
        )
        payload["shooting"]["minimum_relative_improvement"] = st.number_input(
            "Minimum relative improvement",
            min_value=0.0,
            value=float(payload["shooting"]["minimum_relative_improvement"]),
            format="%.3e",
        )

    with st.sidebar.expander("Runtime backend", expanded=True):
        payload["runtime"]["backend"] = st.selectbox(
            "Backend", ["numpy", "cpu", "torch", "cuda"], index=["numpy", "cpu", "torch", "cuda"].index(payload["runtime"]["backend"] if payload["runtime"]["backend"] in {"numpy", "cpu", "torch", "cuda"} else "numpy")
        )
        payload["runtime"]["dtype"] = st.selectbox(
            "Floating-point precision", ["float64", "float32"], index=0 if payload["runtime"]["dtype"] == "float64" else 1
        )
        payload["runtime"]["device"] = st.text_input("Torch device", payload["runtime"]["device"])
        payload["runtime"]["batch_size"] = st.number_input(
            "CUDA/tensor batch size", min_value=1, value=int(payload["runtime"]["batch_size"]), step=1
        )
        payload["runtime"]["workers"] = st.number_input(
            "CPU processes (0 = automatic)", min_value=0, value=int(payload["runtime"]["workers"]), step=1
        )
        payload["runtime"]["max_sample_seconds"] = st.number_input(
            "Maximum seconds per sample (0 = unlimited)",
            min_value=0.0,
            value=float(payload["runtime"]["max_sample_seconds"]),
        )
        payload["runtime"]["fail_fast"] = st.checkbox(
            "Stop after any failed sample", value=bool(payload["runtime"]["fail_fast"])
        )
        payload["runtime"]["return_best_on_failure"] = st.checkbox(
            "Propagate the best candidate after failure (not recommended for production data)",
            value=bool(payload["runtime"]["return_best_on_failure"]),
        )
    return SolverConfig.from_mapping(payload, base_dir=PACKAGE_ROOT)


def example_pump_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "direction": ["backward"] * 7,
            "wavelength_nm": [1266.8883, 1358.1908, 1435.6361, 1440.1204, 1455.8704, 1469.6014, 1506.7535],
            "power_w": [1.3809972, 0.14294079, 0.32639858, 0.28060567, 0.16425169, 0.12048778, 0.05447641],
        }
    )


def plot_gain(wavelength: np.ndarray, gain: np.ndarray, title: str) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=wavelength, y=gain, mode="lines+markers", name="On-off gain"))
    figure.update_layout(title=title, xaxis_title="Wavelength / nm", yaxis_title="Gain / dB", template="plotly_white")
    return figure


def dataframe_from_upload(upload) -> pd.DataFrame:
    suffix = Path(upload.name).suffix.lower()
    data = upload.getvalue()
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(data))
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(io.BytesIO(data))
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(data))
    raise ValueError(f"Unsupported file format: {suffix}")


def random_design_frame(count: int, ranges: pd.DataFrame, method: str, seed: int) -> pd.DataFrame:
    required = ["lambda_min_nm", "lambda_max_nm", "power_min_w", "power_max_w"]
    if count < 1 or ranges.empty or any(column not in ranges for column in required):
        raise ValueError("Sampling requires at least one row and all four range columns.")
    numeric_ranges = ranges[required].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_ranges).all():
        raise ValueError("Sampling ranges must be finite.")
    if np.any(ranges.lambda_min_nm <= 0.0) or np.any(
        ranges.lambda_max_nm < ranges.lambda_min_nm
    ):
        raise ValueError("Wavelength ranges must be positive and ordered.")
    if np.any(ranges.power_min_w < 0.0) or np.any(
        ranges.power_max_w < ranges.power_min_w
    ):
        raise ValueError("Power ranges must be non-negative and ordered.")
    dimensions = len(ranges) * 2
    if method == "Uniform random":
        unit = np.random.default_rng(seed).random((count, dimensions))
    else:
        try:
            from scipy.stats import qmc
        except ImportError as exc:
            raise RuntimeError("Latin-hypercube and Sobol sampling require SciPy.") from exc
        if method == "Latin hypercube":
            unit = qmc.LatinHypercube(dimensions, seed=seed).random(count)
        else:
            exponent = int(np.ceil(np.log2(max(count, 1))))
            unit = qmc.Sobol(dimensions, scramble=True, seed=seed).random_base2(exponent)[:count]
    output: dict[str, np.ndarray] = {}
    for pump_index, row in ranges.reset_index(drop=True).iterrows():
        output[f"lambda{pump_index + 1}"] = row.lambda_min_nm + unit[:, 2 * pump_index] * (
            row.lambda_max_nm - row.lambda_min_nm
        )
        output[f"power{pump_index + 1}"] = row.power_min_w + unit[:, 2 * pump_index + 1] * (
            row.power_max_w - row.power_min_w
        )
    return pd.DataFrame(output)


def run_single(config: SolverConfig) -> None:
    st.subheader("Single-configuration simulation")
    st.caption(
        "Single runs use the low-overhead NumPy backend and support forward, "
        "backward, or mixed pumps. The default table is a bundled example configuration."
    )
    table = st.data_editor(
        st.session_state.get("single_pumps", example_pump_table()),
        num_rows="dynamic",
        width="stretch",
        column_config={
            "direction": st.column_config.SelectboxColumn(options=["backward", "forward"], required=True),
            "wavelength_nm": st.column_config.NumberColumn(format="%.6f", required=True),
            "power_w": st.column_config.NumberColumn(format="%.8f", required=True),
        },
        key="single_editor",
    )
    st.session_state["single_pumps"] = table
    if st.button("Run single configuration", type="primary"):
        backward = table[table.direction == "backward"]
        forward = table[table.direction == "forward"]
        pumps = PumpConfiguration(
            backward_wavelength_nm=backward.wavelength_nm,
            backward_power_w=backward.power_w,
            forward_wavelength_nm=forward.wavelength_nm,
            forward_power_w=forward.power_w,
        )
        try:
            with st.spinner("Solving the shooting boundary, Raman propagation, and selected noise outputs..."):
                result = RamanSolver(config).solve(pumps)
            st.session_state["single_result"] = result
        except Exception as exc:
            st.session_state.pop("single_result", None)
            st.error(f"Solver stopped safely: {type(exc).__name__}: {exc}")
    result = st.session_state.get("single_result")
    if result is not None:
        columns = st.columns(4)
        columns[0].metric("Elapsed time", f"{result.elapsed_seconds:.3f} s")
        columns[1].metric("Shooting residual", f"{result.shooting_error:.3e} W")
        columns[2].metric("Newton iterations", result.shooting_iterations)
        columns[3].metric("Status", "Converged" if result.converged else "Failed")
        st.caption(
            f"Method: {result.metadata.get('shooting_method', 'unknown')} · "
            f"Termination: {result.metadata.get('termination_reason', 'unknown')} · "
            f"Endpoint integrations: {result.metadata.get('function_evaluations', 0)}"
        )
        if result.converged or config.runtime.return_best_on_failure:
            st.plotly_chart(plot_gain(result.signal_wavelength_nm, result.gain_db, "Raman on/off gain spectrum"), width="stretch")
            spectrum_frame = pd.DataFrame(
                {"wavelength_nm": result.signal_wavelength_nm, "gain_db": result.gain_db}
            )
            noise = result.noise
            if noise is not None:
                if noise.noise_figure_db is not None:
                    spectrum_frame["nf_db"] = noise.noise_figure_db
                    nf_figure = go.Figure(
                        go.Scatter(
                            x=result.signal_wavelength_nm,
                            y=noise.noise_figure_db,
                            mode="lines",
                            name="NF",
                        )
                    )
                    nf_figure.update_layout(
                        title=f"Noise Figure · {noise.metadata['nf_reference']}",
                        xaxis_title="Wavelength / nm",
                        yaxis_title="NF / dB",
                    )
                    st.plotly_chart(nf_figure, width="stretch")
                if noise.ase_forward_power_w is not None:
                    ase_dbm = 10.0 * np.log10(noise.ase_forward_power_w * 1.0e3)
                    spectrum_frame["ase_forward_power_w"] = noise.ase_forward_power_w
                    spectrum_frame["ase_forward_dbm"] = ase_dbm
                    spectrum_frame["ase_osnr_db"] = noise.ase_osnr_db
                    ase_figure = go.Figure(
                        go.Scatter(
                            x=result.signal_wavelength_nm,
                            y=ase_dbm,
                            mode="lines",
                            name="Forward ASE",
                        )
                    )
                    ase_figure.update_layout(
                        title="Forward ASE in the selected reference bandwidth",
                        xaxis_title="Wavelength / nm",
                        yaxis_title="ASE / dBm",
                    )
                    st.plotly_chart(ase_figure, width="stretch")
                if noise.double_rayleigh_forward_power_w is not None:
                    spectrum_frame["srb_backward_power_w"] = (
                        noise.single_rayleigh_backward_power_w
                    )
                    spectrum_frame["drs_forward_power_w"] = (
                        noise.double_rayleigh_forward_power_w
                    )
                    spectrum_frame["drs_to_signal_db"] = noise.drs_to_signal_db
                    drs_figure = go.Figure(
                        go.Scatter(
                            x=result.signal_wavelength_nm,
                            y=noise.drs_to_signal_db,
                            mode="lines",
                            name="DRS / signal",
                        )
                    )
                    drs_figure.update_layout(
                        title="Double Rayleigh scattering relative to signal power",
                        xaxis_title="Wavelength / nm",
                        yaxis_title="DRS / signal · dB",
                    )
                    st.plotly_chart(drs_figure, width="stretch")
                st.caption(
                    f"Noise grid: {noise.metadata['spatial_steps']} steps · "
                    f"Reconstructed endpoint relative error: {noise.metadata['profile_endpoint_max_relative_error']:.3e} · "
                    "NF does not combine coherent DRS with ASE."
                )
            st.dataframe(spectrum_frame, width="stretch")
        else:
            st.error("The sample did not converge. Further propagation was stopped and the gain spectrum is blank.")
        st.download_button(
            "Download single-result JSON",
            json.dumps(result.to_dict(json_safe=True), ensure_ascii=False, indent=2, allow_nan=False),
            file_name="raman_single_result.json",
            mime="application/json",
        )


def run_batch(config: SolverConfig) -> None:
    st.subheader("Batch dataset generation")
    source = st.radio("Input source", ["Upload/local table", "Sample parameter ranges"], horizontal=True)
    frame = None
    if source == "Upload/local table":
        upload = st.file_uploader("Pump table", type=["csv", "xlsx", "xls", "parquet"], key="batch_upload")
        local_path = st.text_input("Or local table path", "")
        if upload is not None:
            try:
                frame = dataframe_from_upload(upload)
            except Exception as exc:
                st.error(f"Cannot read the pump table: {type(exc).__name__}: {exc}")
                return
        elif local_path:
            try:
                frame = read_table(local_path)
            except Exception as exc:
                st.error(f"Cannot read the pump table: {type(exc).__name__}: {exc}")
                return
    else:
        default_ranges = pd.DataFrame(
            {
                "lambda_min_nm": [1260, 1350, 1420, 1434, 1447, 1460, 1500],
                "lambda_max_nm": [1280, 1370, 1436, 1449, 1462, 1476, 1510],
                "power_min_w": [1.00, 0.05, 0.15, 0.10, 0.10, 0.08, 0.015],
                "power_max_w": [2.00, 0.30, 0.65, 0.40, 0.30, 0.15, 0.095],
            }
        )
        ranges = st.data_editor(default_ranges, num_rows="dynamic", width="stretch", key="sampling_ranges")
        columns = st.columns(3)
        sample_count = columns[0].number_input("Samples", min_value=1, value=1000, step=1)
        method = columns[1].selectbox("Sampling method", ["Latin hypercube", "Sobol", "Uniform random"])
        seed = columns[2].number_input("Random seed", min_value=0, value=2025, step=1)
        if st.button("Generate pump parameters"):
            try:
                frame = random_design_frame(int(sample_count), ranges, method, int(seed))
                st.session_state["generated_designs"] = frame
            except Exception as exc:
                st.session_state.pop("generated_designs", None)
                st.error(f"Cannot generate pump parameters: {type(exc).__name__}: {exc}")
                return
        frame = st.session_state.get("generated_designs", frame)
    if frame is None:
        st.info("Upload a table or generate pump parameters to begin.")
        return
    try:
        wavelength_columns, power_columns = infer_pump_columns(frame)
    except Exception as exc:
        st.error(f"Invalid pump table: {type(exc).__name__}: {exc}")
        return
    st.write(f"Detected {len(frame):,} samples and {len(wavelength_columns)} backward pumps.")
    st.dataframe(frame.head(50), width="stretch")
    controls = st.columns(4)
    backend = controls[0].selectbox("Batch backend", ["cpu", "numpy", "cuda", "torch"], index=0)
    workers = controls[1].number_input("CPU processes", min_value=0, value=int(config.runtime.workers), step=1)
    batch_size = controls[2].number_input("Tensor batch size", min_value=1, value=int(config.runtime.batch_size), step=1)
    estimate = len(frame) * 0.2 / max(int(workers) if workers else 1, 1)
    controls[3].metric("Rough CPU time estimate", f"{estimate:.1f} s")
    if st.button("Start batch solve", type="primary"):
        try:
            with st.spinner("Batch calculation is running; keep this page open for long jobs..."):
                result = solve_backward_batch(
                    config,
                    frame[wavelength_columns].to_numpy(float),
                    frame[power_columns].to_numpy(float),
                    backend=backend,
                    workers=int(workers),
                    batch_size=int(batch_size),
                )
            st.session_state["batch_result"] = result
            st.session_state["batch_source"] = frame
        except Exception as exc:
            st.session_state.pop("batch_result", None)
            st.error(f"Batch solver stopped safely: {type(exc).__name__}: {exc}")
    result = st.session_state.get("batch_result")
    if result is not None:
        summary = result.summary()
        cols = st.columns(6)
        cols[0].metric("Samples", summary["sample_count"])
        cols[1].metric("Throughput", f"{summary['samples_per_second']:.2f}/s")
        cols[2].metric("Convergence rate", f"{summary['converged_rate']:.2%}")
        cols[3].metric("Total time", f"{summary['elapsed_seconds']:.2f} s")
        cols[4].metric("Failed", summary["failed_count"])
        cols[5].metric("Timed out", summary["timeout_count"])
        output = result.to_frame(st.session_state.get("batch_source"))
        csv = output.to_csv(index=False).encode("utf-8-sig")
        st.download_button("Download dataset CSV", csv, "raman_dataset.csv", "text/csv")
        st.download_button(
            "Download run-summary JSON",
            json.dumps(summary, ensure_ascii=False, indent=2),
            "raman_dataset_summary.json",
            "application/json",
        )


def run_configuration(config: SolverConfig) -> None:
    st.subheader("Configuration, interfaces, and runtime guidance")
    payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2)
    st.code(payload, language="json")
    st.download_button("Download current configuration JSON", payload, "raman_solver_config.json", "application/json")
    st.markdown(
        """
Recommended API:

```python
from raman_solver import RamanSolver

solver = RamanSolver.from_file("configs/default.toml")
one = solver.solve_backward(
    wavelength_nm=[...], power_w=[...],
    calculations=["gain", "ase", "drs", "nf"],
)
many = solver.solve_batch(
    wavelengths, powers, backend="cpu", workers=16,
    calculations=["gain", "nf"],
)
cuda = solver.solve_batch(
    wavelengths, powers, backend="cuda", batch_size=512,
    calculations=["gain", "ase", "drs", "nf"],
)
```

Command line:

```powershell
python -m raman_solver solve --backward-wavelengths "1265,..." --backward-powers "1.2,..." --calculations gain,ase,drs,nf
python -m raman_solver batch --input pumps.xlsx --output dataset.csv --backend cpu --workers 16 --calculations gain,nf
python -m raman_solver batch --input pumps.xlsx --output dataset.csv --backend cuda --batch-size 512 --calculations gain,ase,drs,nf
```

- `float64` is the default precision for reproducible scientific calculations.
- Use `float32` only when reduced precision is explicitly acceptable.
- Prefer NumPy for one sample, CPU multiprocessing for large CPU datasets, and CUDA for sufficiently large batches.
- NF defaults to the Raman on/off effective-gain reference; coherent DRS is always reported separately from ASE NF.
"""
    )


def main() -> None:
    st.set_page_config(page_title="RamanSolve Fast", page_icon="⚡", layout="wide")
    st.title("RamanSolve Fast")
    st.caption("Standalone Raman gain solver · Optional ASE/DRS/NF · NumPy/CPU multiprocessing/PyTorch-CUDA")
    try:
        config = build_config(base_config())
    except Exception as exc:
        st.error(f"Invalid configuration: {exc}")
        st.stop()
    tabs = st.tabs(["Single configuration", "Batch dataset", "Configuration and API"])
    with tabs[0]:
        run_single(config)
    with tabs[1]:
        run_batch(config)
    with tabs[2]:
        run_configuration(config)


if __name__ == "__main__":
    main()

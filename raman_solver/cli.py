from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .batch import infer_pump_columns, solve_backward_batch
from .config import SolverConfig, save_config_json
from .io import parse_number_list, read_table, write_json, write_table
from .models import PumpConfiguration
from .solver import RamanSolver

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DATA = Path(__file__).resolve().parent / "data"
DEFAULT_CONFIG = PACKAGE_DATA / "default.toml"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override any config value; may be repeated.",
    )


def _parse_scalar(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_calculations(text: str | None) -> list[str] | None:
    if text is None:
        return None
    values = [value.strip().lower() for value in text.split(",") if value.strip()]
    return values or ["gain"]


def load_config(path: Path, overrides: list[str]) -> SolverConfig:
    config = SolverConfig.from_file(path)
    payload = config.to_dict()
    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"Invalid --set value: {item}")
        dotted, raw_value = item.split("=", 1)
        section, key = dotted.split(".", 1)
        if section not in payload or key not in payload[section]:
            raise KeyError(f"Unknown configuration field: {dotted}")
        payload[section][key] = _parse_scalar(raw_value)
    return SolverConfig.from_mapping(payload, base_dir=path.resolve().parent)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="raman-solve", description="Fast Raman amplifier solver")
    sub = parser.add_subparsers(dest="command", required=True)

    single = sub.add_parser("solve", help="Solve one pump configuration")
    _add_common(single)
    single.add_argument("--backward-wavelengths", required=True)
    single.add_argument("--backward-powers", required=True)
    single.add_argument("--forward-wavelengths", default="")
    single.add_argument("--forward-powers", default="")
    single.add_argument("--output", type=Path, default=None)
    single.add_argument(
        "--calculations",
        default=None,
        help="Comma-separated: gain,ase,drs,nf. Defaults to the config file.",
    )

    batch = sub.add_parser("batch", help="Generate gains for a CSV/XLSX/Parquet dataset")
    _add_common(batch)
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--backend", choices=("numpy", "cpu", "torch", "cuda"), default=None)
    batch.add_argument("--workers", type=int, default=None)
    batch.add_argument("--batch-size", type=int, default=None)
    batch.add_argument("--summary", type=Path, default=None)
    batch.add_argument(
        "--calculations",
        default=None,
        help="Comma-separated: gain,ase,drs,nf. Defaults to the config file.",
    )

    validate = sub.add_parser("validate", help="Compare solver outputs with gain columns in a reference table")
    _add_common(validate)
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--rows", type=int, default=10)
    validate.add_argument("--backend", choices=("numpy", "cpu", "torch", "cuda"), default="numpy")
    validate.add_argument("--workers", type=int, default=1)
    validate.add_argument("--batch-size", type=int, default=None)
    validate.add_argument("--output", type=Path, default=None)

    config = sub.add_parser("config", help="Print or export the fully resolved configuration")
    _add_common(config)
    config.add_argument("--output", type=Path, default=None)

    benchmark = sub.add_parser("benchmark", help="Run the fixed MATLAB parity/performance case")
    _add_common(benchmark)
    benchmark.add_argument(
        "--reference",
        type=Path,
        default=PACKAGE_DATA / "matlab_reference_case.json",
    )
    benchmark.add_argument("--repeat", type=int, default=3)
    benchmark.add_argument("--torch-device", default=None, help="Optional torch device, e.g. cpu or cuda:0")
    benchmark.add_argument("--output", type=Path, default=None)

    gui = sub.add_parser("gui", help="Launch the Streamlit interface")
    gui.add_argument("--port", type=int, default=8501)
    gui.add_argument("--no-browser", action="store_true")

    serve = sub.add_parser("serve", help="Launch the optional FastAPI service")
    serve.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    return parser


def command_solve(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    pumps = PumpConfiguration(
        backward_wavelength_nm=parse_number_list(args.backward_wavelengths),
        backward_power_w=parse_number_list(args.backward_powers),
        forward_wavelength_nm=parse_number_list(args.forward_wavelengths),
        forward_power_w=parse_number_list(args.forward_powers),
    )
    result = RamanSolver(config).solve(
        pumps, calculations=_parse_calculations(args.calculations)
    )
    payload = result.to_dict(json_safe=True)
    if args.output:
        write_json(payload, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result.converged else 2


def command_batch(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    frame = read_table(args.input)
    wavelength_columns, power_columns = infer_pump_columns(frame)
    result = solve_backward_batch(
        config,
        frame[wavelength_columns].to_numpy(dtype=np.float64),
        frame[power_columns].to_numpy(dtype=np.float64),
        backend=args.backend,
        workers=args.workers,
        batch_size=args.batch_size,
        calculations=_parse_calculations(args.calculations),
    )
    output = result.to_frame(frame)
    write_table(output, args.output)
    summary = result.summary()
    summary["input"] = str(args.input.resolve())
    summary["output"] = str(args.output.resolve())
    summary_path = args.summary or args.output.with_suffix(args.output.suffix + ".summary.json")
    write_json(summary, summary_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed_count"] == 0 else 2


def command_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    frame = read_table(args.input)
    if args.rows > 0:
        frame = frame.iloc[: args.rows].copy()
    wavelength_columns, power_columns = infer_pump_columns(frame)
    gain_columns = [f"gain{i}" for i in range(1, config.signal.count + 1)]
    missing = [column for column in gain_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Reference table is missing gain columns, beginning with: {missing[:5]}")
    result = solve_backward_batch(
        config,
        frame[wavelength_columns].to_numpy(dtype=np.float64),
        frame[power_columns].to_numpy(dtype=np.float64),
        backend=args.backend,
        workers=args.workers,
        batch_size=args.batch_size,
    )
    reference = frame[gain_columns].to_numpy(dtype=np.float64)
    difference = result.gain_db - reference
    per_row_max = np.max(np.abs(difference), axis=1)
    per_row_rmse = np.sqrt(np.mean(difference**2, axis=1))
    payload = {
        **result.summary(),
        "reference": str(args.input.resolve()),
        "maximum_absolute_gain_error_db": float(np.max(per_row_max)),
        "mean_absolute_gain_error_db": float(np.mean(np.abs(difference))),
        "mean_row_rmse_db": float(np.mean(per_row_rmse)),
        "per_row_max_absolute_error_db": per_row_max.tolist(),
        "per_row_rmse_db": per_row_rmse.tolist(),
    }
    if args.output:
        write_json(payload, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_config(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    if args.output:
        save_config_json(config, args.output)
    print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    with args.reference.open(encoding="utf-8") as stream:
        reference = json.load(stream)
    wavelength = np.asarray(reference["wavelength_nm"], dtype=np.float64)
    power = np.asarray(reference["power_w"], dtype=np.float64)
    matlab_gain = np.asarray(reference["gain_db"], dtype=np.float64)
    matlab_launch = np.asarray(reference["launch_power_w"], dtype=np.float64)
    solver = RamanSolver(config)
    times = []
    result = None
    for _ in range(max(1, args.repeat)):
        started = time.perf_counter()
        result = solver.solve_backward(wavelength, power)
        times.append(time.perf_counter() - started)
    payload = {
        "reference": str(args.reference.resolve()),
        "matlab_elapsed_seconds": reference.get("matlab_elapsed_seconds"),
        "numpy_repeat": len(times),
        "numpy_median_seconds": float(np.median(times)),
        "numpy_minimum_seconds": float(np.min(times)),
        "numpy_gain_max_abs_error_db": float(np.max(np.abs(result.gain_db - matlab_gain))),
        "numpy_launch_max_abs_error_w": float(
            np.max(np.abs(result.pump_launch_power_w - matlab_launch))
        ),
        "numpy_shooting_error": result.shooting_error,
    }
    if reference.get("matlab_elapsed_seconds"):
        payload["numpy_speedup_vs_matlab"] = float(
            reference["matlab_elapsed_seconds"] / payload["numpy_median_seconds"]
        )
    if args.torch_device:
        from .core_torch import TorchBatchSolver

        torch_config = config.with_runtime(
            backend="torch", device=args.torch_device, dtype="float64"
        )
        torch_result = TorchBatchSolver(torch_config).solve_backward_batch(
            wavelength[None, :], power[None, :]
        )
        payload["torch"] = {
            "device": torch_result.device,
            "elapsed_seconds": torch_result.elapsed_seconds,
            "gain_max_abs_error_db": float(
                np.max(np.abs(torch_result.gain_db[0] - matlab_gain))
            ),
            "launch_max_abs_error_w": float(
                np.max(np.abs(torch_result.pump_launch_power_w[0] - matlab_launch))
            ),
            "converged": bool(torch_result.converged[0]),
        }
    if args.output:
        write_json(payload, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_gui(args: argparse.Namespace) -> int:
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(PACKAGE_ROOT / "raman_solver" / "gui.py"),
        "--server.port",
        str(args.port),
    ]
    if args.no_browser:
        command.extend(("--server.headless", "true"))
    return subprocess.call(command)


def command_serve(args: argparse.Namespace) -> int:
    import os

    os.environ["RAMAN_SOLVER_CONFIG"] = str(args.config.resolve())
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "raman_solver.server:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--workers",
        str(args.workers),
    ]
    return subprocess.call(command)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "solve": command_solve,
        "batch": command_batch,
        "validate": command_validate,
        "config": command_config,
        "benchmark": command_benchmark,
        "gui": command_gui,
        "serve": command_serve,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .batch import infer_pump_columns, solve_backward_batch
from .config import SolverConfig, save_config_json
from .io import parse_number_list, read_table, write_json, write_table
from .models import PumpConfiguration
from .profiles import convert_profile_file
from .selfcheck import run_self_check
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

    batch = sub.add_parser(
        "batch", help="Generate gains for a CSV/XLSX/Parquet/JSON dataset"
    )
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

    config = sub.add_parser("config", help="Print or export the fully resolved configuration")
    _add_common(config)
    config.add_argument("--output", type=Path, default=None)

    self_check = sub.add_parser(
        "self-check",
        help="Run packaged solver invariants",
    )
    _add_common(self_check)
    self_check.add_argument("--output", type=Path, default=None)

    convert = sub.add_parser(
        "convert-profile",
        help="Convert a physical profile to canonical solver units",
    )
    convert.add_argument("--kind", choices=("attenuation", "raman"), required=True)
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--x-unit", required=True)
    convert.add_argument("--y-unit", required=True)
    convert.add_argument(
        "--effective-area-m2",
        type=float,
        default=100.0e-12,
        help="Required physical area when Raman gain is supplied in m/W.",
    )
    convert.add_argument(
        "--variable",
        default="",
        help="MAT variable containing a two-column profile table.",
    )
    convert.add_argument("--x-variable", default="", help="MAT x-axis vector name.")
    convert.add_argument("--y-variable", default="", help="MAT y-axis vector name.")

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


def command_config(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    if args.output:
        save_config_json(config, args.output)
    print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
    return 0


def command_self_check(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.set)
    payload = run_self_check(config)
    if args.output:
        write_json(payload, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 2


def command_convert_profile(args: argparse.Namespace) -> int:
    payload = convert_profile_file(
        args.input,
        args.output,
        kind=args.kind,
        x_unit=args.x_unit,
        y_unit=args.y_unit,
        effective_area_m2=args.effective_area_m2,
        variable=args.variable,
        x_variable=args.x_variable,
        y_variable=args.y_variable,
    )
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
        "config": command_config,
        "self-check": command_self_check,
        "convert-profile": command_convert_profile,
        "gui": command_gui,
        "serve": command_serve,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

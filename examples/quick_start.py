import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raman_solver import RamanSolver  # noqa: E402


def main() -> None:
    solver = RamanSolver.from_file(ROOT / "configs" / "default.toml")

    wavelengths = [1266.8883, 1358.1908, 1435.6361, 1440.1204, 1455.8704, 1469.6014, 1506.7535]
    powers = [1.3809972, 0.14294079, 0.32639858, 0.28060567, 0.16425169, 0.12048778, 0.05447641]

    single = solver.solve_backward(
        wavelengths,
        powers,
        calculations=["gain", "ase", "drs", "nf"],
    )
    print(f"single: {single.elapsed_seconds:.3f}s, residual={single.shooting_error:.3e}")
    print(
        "NF range: "
        f"{single.noise.noise_figure_db.min():.3f} .. "
        f"{single.noise.noise_figure_db.max():.3f} dB"
    )

    frame = pd.read_csv(ROOT / "examples" / "pumps_example.csv")
    lambda_columns = [f"lambda{i}" for i in range(1, 8)]
    power_columns = [f"power{i}" for i in range(1, 8)]
    batch = solver.solve_batch(
        frame[lambda_columns].to_numpy(),
        frame[power_columns].to_numpy(),
        backend="cpu",
        workers=2,
        calculations=["gain", "nf"],
    )
    print(batch.summary())


if __name__ == "__main__":
    main()

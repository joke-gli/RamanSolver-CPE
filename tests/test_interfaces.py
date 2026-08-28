from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import savemat
from streamlit.testing.v1 import AppTest

from raman_solver.cli import build_parser, main
from raman_solver.selfcheck import EXAMPLE_POWERS_W, EXAMPLE_WAVELENGTHS_NM
from raman_solver.server import app, get_solver

ROOT = Path(__file__).resolve().parents[1]


class InterfaceTests(unittest.TestCase):
    def test_cli_exposes_every_runtime_entrypoint(self) -> None:
        parser = build_parser()
        subparser_action = next(
            action
            for action in parser._actions
            if getattr(action, "choices", None) is not None
        )
        self.assertEqual(
            set(subparser_action.choices),
            {"solve", "batch", "config", "self-check", "convert-profile", "gui", "serve"},
        )

    def test_convert_profile_command(self) -> None:
        table = np.array([[1.0, 2.0e-5], [1.5, 3.0e-5]])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "profile.mat"
            output = Path(directory) / "profile.csv"
            savemat(source, {"profile": table})
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                status = main(
                    [
                        "convert-profile",
                        "--kind",
                        "attenuation",
                        "--input",
                        str(source),
                        "--output",
                        str(output),
                        "--x-unit",
                        "um",
                        "--y-unit",
                        "1/m",
                        "--variable",
                        "profile",
                    ]
                )
            self.assertEqual(status, 0)
            self.assertTrue(output.is_file())
            self.assertIn('"x_unit": "nm"', stdout.getvalue())

    def test_fastapi_health_single_and_batch(self) -> None:
        get_solver.cache_clear()
        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        single = client.post(
            "/solve",
            json={
                "backward_wavelength_nm": EXAMPLE_WAVELENGTHS_NM.tolist(),
                "backward_power_w": EXAMPLE_POWERS_W.tolist(),
                "calculations": ["gain", "ase", "drs", "nf"],
            },
        )
        self.assertEqual(single.status_code, 200, single.text)
        self.assertTrue(single.json()["converged"])
        self.assertEqual(len(single.json()["gain_db"]), 87)
        self.assertEqual(len(single.json()["noise"]["noise_figure_db"]), 87)

        batch = client.post(
            "/batch",
            json={
                "wavelength_nm": [EXAMPLE_WAVELENGTHS_NM.tolist()],
                "power_w": [EXAMPLE_POWERS_W.tolist()],
                "backend": "numpy",
                "workers": 1,
                "calculations": ["gain"],
            },
        )
        self.assertEqual(batch.status_code, 200, batch.text)
        self.assertEqual(batch.json()["summary"]["failed_count"], 0)
        self.assertTrue(batch.json()["converged"][0])

    def test_streamlit_interface_starts_without_exceptions(self) -> None:
        application = AppTest.from_file(str(ROOT / "raman_solver" / "gui.py"))
        application.run(timeout=30)
        self.assertEqual(list(application.exception), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

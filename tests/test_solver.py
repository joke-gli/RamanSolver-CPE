from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

from raman_solver import RamanSolver, SolverConfig
from raman_solver.batch import infer_pump_columns
from raman_solver.config import FiberConfig, SignalConfig
from raman_solver.core_numpy import shoot_backward_numpy
from raman_solver.core_torch import TorchBatchSolver, torch
from raman_solver.models import IntegrationStats
from raman_solver.noise import solve_bidirectional_ase_numpy, solve_double_rayleigh_numpy
from raman_solver.profiles import convert_profile_file, load_numeric_profile
from raman_solver.selfcheck import (
    EXAMPLE_POWERS_W,
    EXAMPLE_WAVELENGTHS_NM,
    run_self_check,
)

ROOT = Path(__file__).resolve().parents[1]


class RamanSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SolverConfig.from_file(ROOT / "configs" / "default.toml")
        cls.wavelength = EXAMPLE_WAVELENGTHS_NM.copy()
        cls.power = EXAMPLE_POWERS_W.copy()

    def test_default_case_satisfies_internal_gain_and_boundary_definitions(self) -> None:
        solver = RamanSolver(self.config)
        pump_off = solver.solve()
        result = solver.solve_backward(self.wavelength, self.power)
        self.assertTrue(result.converged)
        self.assertLess(result.shooting_error, self.config.shooting.tolerance)
        self.assertTrue(np.isfinite(result.gain_db).all())
        self.assertTrue((result.signal_output_power_w > 0.0).all())
        np.testing.assert_allclose(pump_off.gain_db, 0.0, rtol=0.0, atol=1.0e-13)
        np.testing.assert_allclose(
            result.gain_db,
            10.0 * np.log10(result.signal_output_power_w / pump_off.signal_output_power_w),
            rtol=1.0e-14,
            atol=1.0e-13,
        )
        self.assertIsNone(result.noise)

    def test_packaged_defaults_are_self_contained(self) -> None:
        data_dir = ROOT / "raman_solver" / "data"
        packaged = SolverConfig.from_file(data_dir / "default.toml")
        self.assertEqual(packaged.signal, self.config.signal)
        self.assertEqual(packaged.fiber, self.config.fiber)
        self.assertEqual(packaged.noise, self.config.noise)
        self.assertEqual(packaged.integrator, self.config.integrator)
        self.assertEqual(packaged.shooting, self.config.shooting)
        self.assertEqual(packaged.runtime, self.config.runtime)
        self.assertTrue(Path(packaged.profiles.attenuation_file).is_file())
        self.assertTrue(Path(packaged.profiles.raman_gain_file).is_file())

    def test_bundled_self_check_uses_only_internal_invariants(self) -> None:
        payload = run_self_check(self.config)
        self.assertTrue(payload["passed"], payload["checks"])
        self.assertTrue(all(payload["checks"].values()))

    def test_bundled_profile_integrity_and_vpi_attribution(self) -> None:
        data_dir = ROOT / "raman_solver" / "data"
        expected = {
            "Attenuation1.dat": "22a789f40f69743994be739c3d0d9ae88ebdc65203f2a04ab681c75be7efe669",
            "RamanGain(1500).dat": "f0aab7e0074cbb63e7c5920acf6c141c52ea26f4952a0ad17d90fed46fab46ea",
        }
        for name, checksum in expected.items():
            canonical_bytes = (data_dir / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(canonical_bytes).hexdigest(), checksum)
        parameter_source = (data_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("VPI parameter file", parameter_source)
        self.assertIn("wavelength in nm", parameter_source)

    def test_mat_table_and_vector_loading(self) -> None:
        table = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            table_path = directory_path / "table.mat"
            vectors_path = directory_path / "vectors.mat"
            transposed_path = directory_path / "transposed.mat"
            savemat(table_path, {"profile": table})
            savemat(vectors_path, {"axis": table[:, 0], "values": table[:, 1]})
            savemat(transposed_path, {"profile": table.T})
            np.testing.assert_array_equal(
                load_numeric_profile(table_path, variable="profile"), table
            )
            np.testing.assert_array_equal(
                load_numeric_profile(
                    vectors_path, x_variable="axis", y_variable="values"
                ),
                table,
            )
            np.testing.assert_array_equal(load_numeric_profile(transposed_path), table)

    def test_ambiguous_mat_profile_requires_a_variable_selector(self) -> None:
        table = np.array([[1.0, 2.0], [3.0, 4.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ambiguous.mat"
            savemat(path, {"first": table, "second": table + 1.0})
            with self.assertRaisesRegex(ValueError, "exactly one two-column"):
                load_numeric_profile(path)

    def test_mat_units_preserve_solver_results(self) -> None:
        attenuation = np.loadtxt(self.config.profiles.attenuation_file)
        raman = np.loadtxt(self.config.profiles.raman_gain_file)
        gain_only = RamanSolver(self.config).solve_backward(self.wavelength, self.power)
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            attenuation_path = directory_path / "attenuation.mat"
            raman_path = directory_path / "raman.mat"
            attenuation_per_m = attenuation[:, 1] * np.log(10.0) / (10.0 * 1000.0)
            savemat(
                attenuation_path,
                {"attenuation": np.column_stack((attenuation[:, 0] / 1000.0, attenuation_per_m))},
            )
            savemat(
                raman_path,
                {
                    "shift_thz": raman[:, 0] / 1.0e12,
                    "gain_m_per_w": raman[:, 1] * self.config.fiber.aeff_m2,
                },
            )
            payload = self.config.to_dict()
            payload["profiles"].update(
                {
                    "attenuation_file": str(attenuation_path),
                    "attenuation_wavelength_unit": "um",
                    "attenuation_value_unit": "1/m",
                    "attenuation_mat_variable": "attenuation",
                    "raman_gain_file": str(raman_path),
                    "raman_frequency_unit": "thz",
                    "raman_gain_unit": "m/w",
                    "raman_mat_x_variable": "shift_thz",
                    "raman_mat_y_variable": "gain_m_per_w",
                }
            )
            adapted = RamanSolver(SolverConfig.from_mapping(payload)).solve_backward(
                self.wavelength, self.power
            )
            self.assertTrue(adapted.converged)
            np.testing.assert_allclose(
                adapted.gain_db, gain_only.gain_db, rtol=0.0, atol=1.0e-12
            )
            np.testing.assert_allclose(
                adapted.pump_launch_power_w,
                gain_only.pump_launch_power_w,
                rtol=0.0,
                atol=1.0e-12,
            )
            self.assertLessEqual(
                abs(adapted.shooting_error - gain_only.shooting_error), 1.0e-12
            )

    def test_profile_converter_writes_canonical_units(self) -> None:
        table = np.array([[1.0, 2.0e-5], [1.5, 3.0e-5]])
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            source = directory_path / "attenuation.mat"
            output = directory_path / "attenuation.csv"
            savemat(source, {"profile": table})
            summary = convert_profile_file(
                source,
                output,
                kind="attenuation",
                x_unit="um",
                y_unit="1/m",
                variable="profile",
            )
            converted = np.loadtxt(output, delimiter=",")
            np.testing.assert_allclose(converted[:, 0], [1000.0, 1500.0])
            np.testing.assert_allclose(
                converted[:, 1], table[:, 1] * 1000.0 * 10.0 / np.log(10.0)
            )
            self.assertEqual(summary["x_unit"], "nm")
            self.assertEqual(summary["y_unit"], "db/km")

    def test_profile_converter_rejects_nonphysical_order(self) -> None:
        table = np.array([[1.5, 2.0e-5], [1.0, 3.0e-5]])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "attenuation.mat"
            output = Path(directory) / "attenuation.csv"
            savemat(source, {"profile": table})
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                convert_profile_file(
                    source,
                    output,
                    kind="attenuation",
                    x_unit="um",
                    y_unit="1/m",
                    variable="profile",
                )

    def test_incorrect_profile_unit_fails_at_range_contract(self) -> None:
        payload = self.config.to_dict()
        payload["profiles"]["attenuation_wavelength_unit"] = "m"
        config = SolverConfig.from_mapping(payload)
        with self.assertRaisesRegex(ValueError, "declared units"):
            RamanSolver(config)

        payload = self.config.to_dict()
        payload["profiles"]["raman_frequency_unit"] = "thz"
        config = SolverConfig.from_mapping(payload)
        with self.assertRaisesRegex(ValueError, "frequency shifts"):
            RamanSolver(config)

    def test_profile_units_are_required_in_mapping_configs(self) -> None:
        payload = self.config.to_dict()
        del payload["profiles"]["raman_gain_unit"]
        with self.assertRaisesRegex(ValueError, "profiles.raman_gain_unit"):
            SolverConfig.from_mapping(payload)

    def test_optional_noise_does_not_change_gain_or_shooting(self) -> None:
        solver = RamanSolver(self.config)
        gain_only = solver.solve_backward(self.wavelength, self.power)
        result = solver.solve_backward(
            self.wavelength,
            self.power,
            calculations=["gain", "ase", "drs", "nf"],
        )
        self.assertTrue(np.array_equal(result.gain_db, gain_only.gain_db))
        self.assertTrue(
            np.array_equal(result.pump_launch_power_w, gain_only.pump_launch_power_w)
        )
        self.assertEqual(result.shooting_error, gain_only.shooting_error)
        self.assertIsNotNone(result.noise)
        noise = result.noise
        self.assertTrue(np.isfinite(noise.ase_forward_psd_w_per_hz).all())
        self.assertTrue(np.isfinite(noise.double_rayleigh_forward_power_w).all())
        self.assertTrue(np.isfinite(noise.noise_figure_db).all())
        self.assertTrue((noise.ase_forward_psd_w_per_hz >= 0.0).all())
        self.assertTrue((noise.double_rayleigh_forward_power_w >= 0.0).all())
        self.assertLess(noise.metadata["profile_endpoint_max_relative_error"], 2.0e-5)

    def test_nf_dependency_can_hide_unrequested_ase_outputs(self) -> None:
        result = RamanSolver(self.config).solve_backward(
            self.wavelength,
            self.power,
            calculations=["gain", "nf"],
        )
        self.assertIsNotNone(result.noise.noise_figure_db)
        self.assertIsNone(result.noise.ase_forward_power_w)
        self.assertTrue(result.noise.metadata["ase_dependency_computed_for_nf"])

    def test_direct_ase_boundary_solution_has_no_iteration(self) -> None:
        steps = 80
        signals = 3
        source = np.full((steps, signals), 2.5e-20)
        local_gain = np.zeros_like(source)
        forward, backward = solve_bidirectional_ase_numpy(
            local_gain,
            source,
            1000.0,
            0.0,
        )
        expected = source[0] * steps * 1000.0
        np.testing.assert_allclose(forward, expected, rtol=1.0e-13, atol=0.0)
        np.testing.assert_allclose(backward, expected, rtol=1.0e-13, atol=0.0)

    def test_double_rayleigh_has_quadratic_scattering_limit(self) -> None:
        steps = 80
        dz = 1000.0
        length = steps * dz
        signal_power = np.full((steps, 2), 1.0e-4)
        local_gain = np.zeros_like(signal_power)
        kappa = 7.0e-8
        single, double = solve_double_rayleigh_numpy(
            local_gain, signal_power, dz, kappa
        )
        np.testing.assert_allclose(single, kappa * signal_power[0] * length, rtol=1.0e-13)
        np.testing.assert_allclose(
            double,
            0.5 * kappa**2 * signal_power[0] * length**2,
            rtol=1.0e-13,
        )

    def test_single_channel_zero_source_limit(self) -> None:
        config = replace(
            self.config,
            signal=SignalConfig(
                wavelength_start_nm=1550.0,
                wavelength_stop_nm=1550.0,
                count=1,
                input_power_w=1.0e-4,
            ),
            fiber=FiberConfig(
                length_m=self.config.fiber.length_m,
                keff=self.config.fiber.keff,
                gamma=0.0,
                aeff_m2=self.config.fiber.aeff_m2,
            ),
        )
        result = RamanSolver(config).solve(calculations=["gain", "ase", "drs", "nf"])
        self.assertEqual(result.noise.ase_forward_psd_w_per_hz[0], 0.0)
        self.assertEqual(result.noise.double_rayleigh_forward_power_w[0], 0.0)
        self.assertAlmostEqual(result.noise.effective_noise_figure_db[0], 0.0, places=13)

    def test_bandwidth_changes_power_not_psd_or_nf(self) -> None:
        narrow = self.config.with_noise(
            calculate_ase=True,
            calculate_nf=True,
            reference_bandwidth_nm=0.1,
            reference_bandwidth_hz=0.0,
        )
        wide = narrow.with_noise(reference_bandwidth_nm=0.2)
        narrow_result = RamanSolver(narrow).solve_backward(self.wavelength, self.power)
        wide_result = RamanSolver(wide).solve_backward(self.wavelength, self.power)
        np.testing.assert_array_equal(
            narrow_result.noise.ase_forward_psd_w_per_hz,
            wide_result.noise.ase_forward_psd_w_per_hz,
        )
        np.testing.assert_array_equal(
            narrow_result.noise.noise_figure_db,
            wide_result.noise.noise_figure_db,
        )
        np.testing.assert_allclose(
            narrow_result.noise.ase_forward_power_w
            / narrow_result.noise.reference_bandwidth_hz,
            wide_result.noise.ase_forward_power_w
            / wide_result.noise.reference_bandwidth_hz,
            rtol=5.0e-16,
            atol=0.0,
        )

    def test_serial_batch_api(self) -> None:
        solver = RamanSolver(self.config)
        direct = solver.solve_backward(self.wavelength, self.power)
        result = solver.solve_batch(
            self.wavelength[None, :],
            self.power[None, :],
            backend="numpy",
            workers=1,
        )
        self.assertEqual(result.gain_db.shape, (1, 87))
        self.assertTrue(result.converged[0])
        np.testing.assert_array_equal(result.gain_db[0], direct.gain_db)
        np.testing.assert_array_equal(
            result.pump_launch_power_w[0], direct.pump_launch_power_w
        )

    def test_batch_rejects_invalid_work_controls_and_pump_columns(self) -> None:
        solver = RamanSolver(self.config)
        with self.assertRaisesRegex(ValueError, "workers"):
            solver.solve_batch(
                self.wavelength[None, :],
                self.power[None, :],
                backend="numpy",
                workers=-1,
            )
        with self.assertRaisesRegex(ValueError, "batch_size"):
            solver.solve_batch(
                self.wavelength[None, :],
                self.power[None, :],
                backend="numpy",
                batch_size=0,
            )
        with self.assertRaisesRegex(ValueError, "matching power"):
            infer_pump_columns(pd.DataFrame({"lambda1": [1450.0], "power2": [0.2]}))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            infer_pump_columns(
                pd.DataFrame(
                    {
                        "lambda1": [1450.0],
                        "power1": [0.2],
                        "lambda3": [1470.0],
                        "power3": [0.1],
                    }
                )
            )

    def test_serial_batch_optional_noise_columns(self) -> None:
        solver = RamanSolver(self.config)
        result = solver.solve_batch(
            self.wavelength[None, :],
            self.power[None, :],
            backend="numpy",
            workers=1,
            calculations=["gain", "ase", "drs", "nf"],
        )
        self.assertEqual(result.noise_figure_db.shape, (1, 87))
        self.assertEqual(result.ase_forward_power_w.shape, (1, 87))
        self.assertEqual(result.double_rayleigh_forward_power_w.shape, (1, 87))
        frame = result.to_frame()
        self.assertIn("nf1", frame.columns)
        self.assertIn("ase_power1", frame.columns)
        self.assertIn("drs_power1", frame.columns)

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_torch_float64_matches_numpy_backend(self) -> None:
        numpy_result = RamanSolver(self.config).solve_backward(
            self.wavelength, self.power
        )
        config = self.config.with_runtime(backend="torch", device="cpu", dtype="float64")
        result = TorchBatchSolver(config).solve_backward_batch(
            self.wavelength[None, :], self.power[None, :]
        )
        self.assertTrue(result.converged[0])
        np.testing.assert_allclose(
            result.pump_launch_power_w[0],
            numpy_result.pump_launch_power_w,
            rtol=0.0,
            atol=1.0e-13,
        )
        np.testing.assert_allclose(
            result.gain_db[0], numpy_result.gain_db, rtol=0.0, atol=1.0e-10
        )

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_torch_noise_matches_numpy(self) -> None:
        config = self.config.with_noise(
            calculate_ase=True,
            calculate_drs=True,
            calculate_nf=True,
        )
        numpy_result = RamanSolver(config).solve_backward(self.wavelength, self.power)
        torch_config = config.with_runtime(backend="torch", device="cpu", dtype="float64")
        torch_result = TorchBatchSolver(torch_config).solve_backward_batch(
            self.wavelength[None, :], self.power[None, :]
        )
        np.testing.assert_allclose(
            torch_result.ase_forward_psd_w_per_hz[0],
            numpy_result.noise.ase_forward_psd_w_per_hz,
            rtol=5.0e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            torch_result.double_rayleigh_forward_power_w[0],
            numpy_result.noise.double_rayleigh_forward_power_w,
            rtol=5.0e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            torch_result.noise_figure_db[0],
            numpy_result.noise.noise_figure_db,
            rtol=0.0,
            atol=2.0e-11,
        )

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_torch_failure_does_not_integrate_or_publish_a_spectrum(self) -> None:
        shooting = replace(self.config.shooting, max_function_evaluations=1)
        config = replace(
            self.config.with_runtime(backend="torch", device="cpu", dtype="float64"),
            shooting=shooting,
        )
        result = TorchBatchSolver(config).solve_backward_batch(
            self.wavelength[None, :], self.power[None, :]
        )
        self.assertFalse(result.converged[0])
        self.assertTrue(np.isnan(result.gain_db[0]).all())
        self.assertEqual(result.function_evaluations[0], 0)

    def test_float32_is_explicitly_opt_in(self) -> None:
        self.assertEqual(self.config.runtime.dtype, "float64")
        fast = self.config.with_runtime(dtype="float32")
        self.assertEqual(fast.runtime.dtype, "float32")

    def test_robust_fallback_converges_after_primary_budget(self) -> None:
        shooting = replace(
            self.config.shooting,
            max_function_evaluations=128,
            primary_evaluation_fraction=0.01,
            robust_restarts=2,
            continuation_steps=2,
        )

        def endpoint(launch: np.ndarray):
            return launch**2, IntegrationStats(accepted_steps=1, rate_evaluations=1)

        result = shoot_backward_numpy(
            target_backward_power_w=np.array([0.25, 0.36]),
            pump_max_w=np.ones(2),
            initial_scale=np.array([0.8, 0.8]),
            evaluate_backward_endpoint=endpoint,
            config=shooting,
            # This test exercises the evaluation-budget handoff, not timing.
            # Leave room for a cold SciPy import on a loaded Windows runner.
            deadline=time.perf_counter() + 10.0,
        )
        self.assertTrue(result.converged)
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.method, "bounded_least_squares")
        self.assertLess(result.error, shooting.tolerance)
        self.assertLessEqual(result.function_evaluations, shooting.max_function_evaluations)

    def test_past_deadline_stops_without_endpoint_work(self) -> None:
        calls = 0

        def endpoint(launch: np.ndarray):
            nonlocal calls
            calls += 1
            return launch, IntegrationStats()

        result = shoot_backward_numpy(
            target_backward_power_w=np.array([0.5]),
            pump_max_w=np.array([1.0]),
            initial_scale=np.array([0.5]),
            evaluate_backward_endpoint=endpoint,
            config=self.config.shooting,
            deadline=time.perf_counter() - 1.0,
        )
        self.assertFalse(result.converged)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.termination_reason, "sample_timeout")
        self.assertEqual(calls, 0)

    def test_zero_power_backward_pump_is_safely_removed(self) -> None:
        power = self.power.copy()
        power[-1] = 0.0
        result = RamanSolver(self.config).solve_backward(self.wavelength, power)
        self.assertTrue(result.converged)
        self.assertEqual(result.pump_launch_power_w[-1], 0.0)
        self.assertTrue(np.isfinite(result.gain_db).all())

    def test_failed_spectrum_serializes_as_strict_json_null(self) -> None:
        shooting = replace(self.config.shooting, max_function_evaluations=1)
        config = replace(self.config, shooting=shooting)
        result = RamanSolver(config).solve_backward(self.wavelength, self.power)
        self.assertFalse(result.converged)
        payload = result.to_dict(json_safe=True)
        json.dumps(payload, allow_nan=False)
        self.assertTrue(all(value is None for value in payload["gain_db"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

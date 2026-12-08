import ast
import json
import os
import pickle
import shutil
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import openvino as ov
import torch

from run_kairos import benchmark_components


class InitialStateLoadingTests(unittest.TestCase):
    def load(self, root):
        patch_text = Path(__file__).with_name("kairos-notebook.patch").read_text()
        section = patch_text.split("+++ b/benchmarks/libero_plus/kairos_wam/experiments/libero/libero_plus_eval_utils.py\n", 1)[1].split("--- a/", 1)[0]
        source = "\n".join(line[1:] for line in section.splitlines() if line.startswith("+"))
        node = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "ClassifiedTaskSuite")
        scope = {"Path": Path, "re": __import__("re"), "Task": SimpleNamespace}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<patched initial-state loader>", "exec"), scope)
        task = SimpleNamespace(init_states_file="test.pruned_init", problem_folder="libero_spatial", name="test")
        suite = scope["ClassifiedTaskSuite"]("libero_spatial", [task])
        with patch.dict("sys.modules", {"libero": SimpleNamespace(), "libero.libero": SimpleNamespace(get_libero_path=lambda key: str(root))}):
            return suite.get_task_init_states(0)

    def save(self, root, value):
        directory = root / "libero_spatial"
        directory.mkdir(exist_ok=True)
        torch.save(value, directory / "test.pruned_init")

    def test_loads_numeric_numpy_states_with_scoped_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before = set(torch.serialization.get_safe_globals())
            for expected in (np.arange(12, dtype=np.float64).reshape(2, 6), np.arange(6, dtype=np.float32)):
                with self.subTest(dtype=expected.dtype, shape=expected.shape):
                    self.save(root, expected)
                    np.testing.assert_array_equal(self.load(root), expected.reshape(-1, 6))
                    self.assertEqual(set(torch.serialization.get_safe_globals()), before)

    def test_rejects_unapproved_pickle_globals_and_invalid_arrays(self):
        class UnexpectedGlobal:
            def __reduce__(self):
                return len, ([1, 2, 3],)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save(root, UnexpectedGlobal())
            with self.assertRaises(pickle.UnpicklingError):
                self.load(root)
            for value in (
                np.empty((0, 6), np.float64),
                np.zeros((1, 1, 6), np.float64),
                np.full((1, 6), np.nan),
                np.zeros((1, 6), dtype=object),
            ):
                with self.subTest(shape=value.shape, dtype=value.dtype):
                    self.save(root, value)
                    with self.assertRaises((ValueError, pickle.UnpicklingError)):
                        self.load(root)


class CPUComponentTests(unittest.TestCase):
    def test_cpu_component_benchmark_preserves_fp32_execution(self):
        compiled_models = []

        class RecordingCore(ov.Core):
            def compile_model(self, *args, **kwargs):
                compiled = super().compile_model(*args, **kwargs)
                compiled_models.append(compiled)
                return compiled

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "models"
            model_dir.mkdir()
            inputs = root / "report/inputs/test"
            inputs.mkdir(parents=True)
            state = ov.opset13.parameter([1, 4], np.float32, name="state")
            state.output(0).set_names({"state"})
            offset = np.array([[0.1234567, 0.2345678, 0.3456789, 0.4567891]], np.float32)
            model = ov.Model([ov.opset13.add(state, ov.opset13.constant(offset))], [state])
            ov.save_model(model, model_dir / "test.xml", compress_to_fp16=False)
            (model_dir / "io_manifest.json").write_text(json.dumps({"components": {"test": {"inputs": [{"name": "state"}]}}}))
            np.save(inputs / "state.npy", np.zeros((1, 4), np.float32))
            args = SimpleNamespace(ir_dir=model_dir, output_dir=root / "report", device="CPU", profile=False, component_iterations=2)
            with patch("openvino.Core", RecordingCore):
                result = benchmark_components(args, {"test": {}})
            compiled = compiled_models[0]
            output = compiled({"state": np.zeros((1, 4), np.float32)})[compiled.output(0)]
            np.testing.assert_allclose(output, offset, rtol=0, atol=1e-7)
            self.assertEqual(compiled.get_property("INFERENCE_PRECISION_HINT"), ov.Type.f32)
            self.assertEqual(len(result["test"]["samples_ms"]), 2)


class SimulatorRunSetupTests(unittest.TestCase):
    def helpers(self, root):
        notebook = json.loads(Path(__file__).with_name("kairos-action-generation.ipynb").read_text())
        names = {
            "require_linux_x86_64",
            "configure_libero_paths",
            "inference_environment",
            "simulator_libraries",
            "simulator_environment",
            "prepare_simulator_run",
        }
        definitions = [
            node
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"]) if not "".join(cell["source"]).startswith("%pip") else "").body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        repo, libero, work = root / "kairos", root / "LIBERO-plus", root / "work"
        scope = {
            "Path": Path,
            "json": json,
            "os": os,
            "shutil": shutil,
            "platform": SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64"),
            "REPO": repo,
            "LIBERO": libero,
            "WORK": work,
            "MODEL_DIR": root / "models",
            "PYTHON": root / "inference-python",
            "SIM_PYTHON": root / "simulator-python",
            "FP16_DIR": root / "fp16",
            "INT8_DIR": root / "int8",
            "SIM_NATIVE_PREFIX": None,
            "MAX_TASKS": 1,
            "TRIALS": 1,
            "NATIVE_EVAL_QWEN_DEVICE": "cpu",
            "NATIVE_EVAL_DTYPE": "float16",
            "XPU_ID": "0",
            "EGL_ID": "0",
            "SERVICE_PORT": 8005,
            "device": SimpleNamespace(value="CPU"),
        }
        for directory in ("bddl_files", "init_files", "assets"):
            (libero / "libero/libero" / directory).mkdir(parents=True)
        for required in (
            scope["PYTHON"],
            scope["SIM_PYTHON"],
            repo / "benchmarks/libero_plus/run.sh",
            repo / "benchmarks/libero_plus/configs/libero_wam_infer_config_xpu.py",
        ):
            required.parent.mkdir(parents=True, exist_ok=True)
            required.touch()
        scope["FP16_DIR"].mkdir()
        (scope["FP16_DIR"] / "io_manifest.json").write_text("{}")
        for component in ("qwen_embedding", "qwen_language", "vae_encoder", "proprio_encoder", "video_prefill", "action_step"):
            for suffix in (".xml", ".bin"):
                (scope["FP16_DIR"] / (component + suffix)).touch()
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "<notebook setup>", "exec"), scope)
        return scope

    def test_setup_creates_configuration_without_running_a_server_or_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            scope = self.helpers(Path(directory))
            with patch("shutil.which", return_value="/tools/bash"), patch("subprocess.run", side_effect=AssertionError("Setup launched a process")):
                env = scope["prepare_simulator_run"]("ov-fp16")
                self.assertEqual(scope["prepare_simulator_run"]("ov-fp16"), env)
            self.assertEqual(env["WAM_OV_DEVICE"], "CPU")
            self.assertEqual(env["WAM_OV_MODEL_DIR"], str(scope["FP16_DIR"]))
            self.assertEqual(env["LIBERO_CONFIG_PATH"], str(scope["WORK"] / "libero-config"))
            self.assertTrue((scope["WORK"] / "native-eval-config.py").is_file())
            self.assertIn(str(scope["LIBERO"] / "libero/libero/assets"), (scope["WORK"] / "libero-config/config.yaml").read_text())

    def test_setup_rejects_unsupported_platform_missing_assets_and_conflicting_config(self):
        with tempfile.TemporaryDirectory() as directory:
            scope = self.helpers(Path(directory))
            scope["platform"] = SimpleNamespace(system=lambda: "Windows", machine=lambda: "AMD64")
            with self.assertRaisesRegex(RuntimeError, "Linux/x86-64"):
                scope["prepare_simulator_run"]("ov-fp16")
            self.assertFalse(scope["WORK"].exists())
            scope["platform"] = SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64")
            assets = scope["LIBERO"] / "libero/libero/assets"
            assets.rmdir()
            with patch("shutil.which", return_value="/tools/bash"):
                with self.assertRaisesRegex(FileNotFoundError, "assets"):
                    scope["prepare_simulator_run"]("ov-fp16")
                assets.mkdir()
                scope["prepare_simulator_run"]("ov-fp16")
                config = scope["WORK"] / "libero-config/config.yaml"
                config.write_text("existing user configuration")
                with self.assertRaises(FileExistsError):
                    scope["prepare_simulator_run"]("ov-fp16")
                self.assertEqual(config.read_text(), "existing user configuration")


if __name__ == "__main__":
    unittest.main()

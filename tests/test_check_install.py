import ast
import runpy
import subprocess  # nosec B404 - subprocess calls are mocked in these tests
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jupyter_client.kernelspec import NoSuchKernel

CHECK_INSTALL = Path(__file__).resolve().parent.parent / "check_install.py"


def load_pip_check():
    # check_install.py runs all its checks at import time, so only load pip_check() from it
    tree = ast.parse(CHECK_INSTALL.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "pip_check")
    namespace = {"subprocess": subprocess, "sys": sys}
    exec(compile(ast.Module([func], []), str(CHECK_INSTALL), "exec"), namespace)
    return namespace["pip_check"]


def run_check_install(capsys, kernel_error=None):
    """Runs the whole script in a setup where everything except OpenVINO and the kernel is known to be fine, and returns what it printed."""
    python = "/openvino_env/bin/python"
    kernel = SimpleNamespace(argv=[python])
    pip_check_result = subprocess.CompletedProcess([], 0, stdout="No broken requirements found.\n")
    with (
        patch("subprocess.run", return_value=pip_check_result),
        patch("jupyter_client.kernelspec.KernelSpecManager.get_kernel_spec", return_value=kernel, side_effect=kernel_error),
        patch.object(sys, "executable", python),
        patch.dict(sys.modules, {"colorama": None}),  # no color codes in the output
    ):
        try:
            runpy.run_path(str(CHECK_INSTALL))
        except SystemExit:
            pass
    return capsys.readouterr().out


def test_pip_check_uses_current_interpreter():
    fake = subprocess.CompletedProcess([], 0, stdout="No broken requirements found.\n")
    with patch("subprocess.run", return_value=fake) as run:
        ok, output = load_pip_check()()
    assert run.call_args[0][0][:4] == [sys.executable, "-m", "pip", "check"]
    assert ok is True
    assert output == ""


def test_pip_check_returns_plain_text_when_requirements_are_broken():
    message = "mypkg 1.0 requires numpy>=2, but you have numpy 1.26.\n"
    fake = subprocess.CompletedProcess([], 1, stdout=message)
    with patch("subprocess.run", return_value=fake):
        ok, output = load_pip_check()()
    assert ok is False
    assert output == message


def test_broken_openvino_is_reported_as_installed_but_not_importable(tmp_path, monkeypatch, capsys):
    package = tmp_path / "openvino"
    package.mkdir()
    (package / "__init__.py").write_text('raise ImportError("DLL load failed")', encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "openvino", raising=False)

    output = run_check_install(capsys)

    assert "OpenVINO pip package installed: OK" in output
    assert "OpenVINO import succeeds: NOT OK" in output
    assert "Everything looks good!" not in output


def test_missing_openvino_is_not_reported_as_a_problem(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "openvino", None)  # makes Python treat the package as missing

    output = run_check_install(capsys)

    assert "NOT OK" not in output
    assert "each notebook installs OpenVINO" in output
    assert "Everything looks good!" in output


def test_missing_kernel_is_not_reported_as_a_mismatch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "openvino", None)

    output = run_check_install(capsys, kernel_error=NoSuchKernel("openvino_env"))

    assert "does not match" not in output
    assert "python -m ipykernel install --user --name openvino_env" in output

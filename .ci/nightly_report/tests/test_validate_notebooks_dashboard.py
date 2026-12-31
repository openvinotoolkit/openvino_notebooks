import csv
import json
import os
import shutil
import subprocess  # nosec B404 - runs the validation script under test
import sys
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

import validate_notebooks
from nightly_report import fragment as fragment_module
from nightly_report.constants import SkipReason
from nightly_report.fragment import env_id_for, parse_pip_freeze
from nightly_report.error_parser import analyze_failure
from nightly_report.report_common import Warnings
from nightly_report.results import ResultCollector
from nightly_report.workflow import job_ignore_lists, workflow_job_spec
from validate_notebooks import NotebookStatus, prepare_test_plan, run_subprocess_with_timeout

CI_DIR = Path(__file__).resolve().parents[2]
FRAGMENT_SCHEMA = json.loads((CI_DIR / "nightly_report" / "schema" / "fragment.schema.json").read_text(encoding="utf-8"))
TIMEOUT_MARKER = "[validate_notebooks] Timeout reached (2s), process killed"

ALLOCATE_AND_PRINT = "import time; data = b'x' * (64 * 1024 * 1024); print('hello'); print('world', flush=True); time.sleep(1.5)"

NOTEBOOKS = ["pass", "fail", "slow", "missing", "crash", "harness", "skipcfg", "ignored", "outofscope"]
TESTING_LIST = [n for n in NOTEBOOKS if n != "outofscope"]

SKIP_CONFIG = """\
- notebook: notebooks/skipcfg/skipcfg.ipynb
  skips:
    - os:
        - ubuntu-22.04
- notebook: notebooks/outofscope/outofscope.ipynb
  skips:
    - os:
        - ubuntu-22.04
- notebook: notebooks/other-os/other-os.ipynb
  skips:
    - os:
        - windows-2022
"""

FREEZE = "openvino==2026.1.0\nnumpy==2.2.6\nrequests==2.33.0\n"


def assert_valid_fragment(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator(FRAGMENT_SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(data)
    return data


@pytest.fixture
def restore_environ():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


# --- run_subprocess_with_timeout ---------------------------------------------------------------------------------------


def test_run_subprocess_writes_log_and_peak_rss(tmp_path, capsys):
    log_file = tmp_path / "logs" / "nb.log"
    stats = {}
    retcode, duration = run_subprocess_with_timeout([sys.executable, "-c", ALLOCATE_AND_PRINT], 60, log_file=log_file, stats=stats)
    assert retcode == 0
    assert duration > 1
    assert log_file.read_text(encoding="utf-8") == "hello\nworld\n"
    assert stats["peak_rss_bytes"] > 64 * 1024 * 1024
    assert "harness_error" not in stats
    out = capsys.readouterr().out
    assert "hello\n" in out and "world\n" in out


def test_run_subprocess_appends_to_log(tmp_path):
    log_file = tmp_path / "nb.log"
    log_file.write_text("previous\n", encoding="utf-8")
    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", "print('next')"], 60, log_file=log_file)
    assert retcode == 0
    assert log_file.read_text(encoding="utf-8") == "previous\nnext\n"


def test_run_subprocess_log_keeps_output_tail(tmp_path, capsys):
    log_file = tmp_path / "nb.log"
    code = "import sys\nfor i in range(5000): print(f'line {i}')\nprint('last line')\nsys.exit(3)"
    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", code], 60, log_file=log_file)
    assert retcode == 3
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert lines == [f"line {i}" for i in range(5000)] + ["last line"]
    assert "last line" in capsys.readouterr().out


def test_run_subprocess_timeout(tmp_path, capsys):
    log_file = tmp_path / "nb.log"
    stats = {}
    code = "import time; print('started', flush=True); time.sleep(30)"
    retcode, duration = run_subprocess_with_timeout([sys.executable, "-c", code], 2, log_file=log_file, stats=stats)
    assert retcode == -42
    assert 2 <= duration < 20
    content = log_file.read_text(encoding="utf-8")
    assert content.startswith("started\n")
    assert content.endswith(TIMEOUT_MARKER + "\n")
    assert stats["peak_rss_bytes"] > 0
    assert "timeout reached (2s), killing process" in capsys.readouterr().out


def test_run_subprocess_without_dashboard_args(tmp_path, monkeypatch, capsys):
    def no_psutil(*args, **kwargs):
        raise AssertionError("psutil must not be used without stats")

    monkeypatch.setattr(validate_notebooks.psutil, "Process", no_psutil)
    monkeypatch.chdir(tmp_path)
    retcode, duration = run_subprocess_with_timeout([sys.executable, "-c", "print('plain')"], 60, description="Plain")
    assert retcode == 0 and duration > 0
    out = capsys.readouterr().out
    assert "Running Plain:" in out and "plain\n" in out
    assert list(tmp_path.iterdir()) == []

    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", "import sys; sys.exit(5)"], 60)
    assert retcode == 5


def test_run_subprocess_unwritable_log_does_not_fail(tmp_path, capsys):
    log_dir = tmp_path / "is_a_directory"
    log_dir.mkdir()
    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", "print('still runs')"], 60, log_file=log_dir, stats={})
    assert retcode == 0
    out = capsys.readouterr().out
    assert "still runs" in out and "WARNING: cannot open output log file" in out


def test_run_subprocess_harness_error(tmp_path, monkeypatch):
    def broken_popen(*args, **kwargs):
        raise OSError("cannot spawn")

    monkeypatch.setattr(validate_notebooks.subprocess, "Popen", broken_popen)
    stats = {}
    retcode, _ = run_subprocess_with_timeout(["anything"], 60, log_file=tmp_path / "nb.log", stats=stats)
    assert retcode == -1
    assert stats["harness_error"] == "OSError: cannot spawn"

    retcode, _ = run_subprocess_with_timeout(["anything"], 60)
    assert retcode == -1


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("outcome", ["crash", "timeout", "pass"])
def test_run_test_cell_diagnostics_are_opt_in(tmp_path, monkeypatch, capsys, restore_environ, enabled, outcome):
    notebook = tmp_path / "demo.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "original()"}]}), encoding="utf-8")
    patched = tmp_path / "test_demo.ipynb"
    source = "patched_for_ci()\n\nprint('done')"
    patched.write_text(
        json.dumps({"cells": [{"cell_type": "markdown", "source": "# Demo"}, {"cell_type": "code", "source": source.splitlines(keepends=True)}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(validate_notebooks, "get_pip_package_version", lambda *args: "test-version")
    monkeypatch.setattr(validate_notebooks, "collect_python_packages", lambda *args: None)
    monkeypatch.setattr(validate_notebooks, "print_disk_usage", lambda *args: None)
    run_process = run_subprocess_with_timeout

    def fake_treon(cmd, timeout, **kwargs):
        assert cmd == [Path(sys.executable), "-m", "treon", "--verbose", patched.name]
        code = "import sys, time; print('Start executing cell 0'); print('Start executing cell 1', flush=True); "
        code += {
            "crash": "print('DeadKernelError: Kernel died'); sys.exit(7)",
            "timeout": "time.sleep(30)",
            "pass": "sys.exit(0)",
        }[outcome]
        return run_process([sys.executable, "-c", code], timeout, **kwargs)

    monkeypatch.setattr(validate_notebooks, "run_subprocess_with_timeout", fake_treon)
    log = tmp_path / "notebook.log"
    _, retcode, _, _, _ = validate_notebooks.run_test(
        notebook,
        tmp_path,
        timeout=1,
        keep_artifacts=True,
        report_dir=tmp_path,
        log_file=log,
        log_cell_on_failure=enabled,
    )
    assert retcode == {"crash": 7, "timeout": -42, "pass": 0}[outcome]
    console, artifact = capsys.readouterr().out, log.read_text(encoding="utf-8")
    if enabled and outcome != "pass":
        block = artifact[artifact.index("[validate_notebooks cell] BEGIN") :]
        assert block in console
        assert "0001: patched_for_ci()" in block and "0003: print('done')" in block
        assert "original()" not in block
        analysis = analyze_failure(artifact, "timeout" if outcome == "timeout" else "failed")
        assert analysis["cell_index"] == 1 and analysis["cell_source_excerpt"] == source
    else:
        assert "[validate_notebooks cell]" not in console + artifact


@pytest.mark.parametrize("unwritable_log", [False, True])
def test_cell_diagnostics_capture_tail_without_dashboard(tmp_path, capsys, unwritable_log):
    notebook = tmp_path / "test_demo.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "inference()"}]}), encoding="utf-8")
    diagnostics = validate_notebooks.NotebookCellDiagnostics(notebook)
    # Enough output to leave the last marker in the reader queue when the child exits; no final newline.
    code = "import sys; sys.stdout.write('noise\\n' * 5000 + 'Start executing cell 0'); sys.exit(2)"
    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", code], 30, cell_diagnostics=diagnostics, log_file=tmp_path if unwritable_log else None)
    assert retcode == 2
    assert "[validate_notebooks cell] 0001: inference()" in capsys.readouterr().out


@pytest.mark.parametrize(
    "marker,cell_type,source,reason",
    [
        (None, "code", "run()", "no Treon cell marker"),
        (2, "code", "run()", "Treon appends unittest/doctest"),
        (0, "markdown", "# Description", "not executable code"),
        (0, "code", "", "not executable code"),
    ],
)
def test_cell_diagnostics_do_not_guess_source(tmp_path, marker, cell_type, source, reason):
    notebook = tmp_path / "test_demo.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": cell_type, "source": source}]}), encoding="utf-8")
    diagnostics = validate_notebooks.NotebookCellDiagnostics(notebook)
    if marker is not None:
        diagnostics.observe(f"Start executing cell {marker}\n")
    block = diagnostics.format(-42, 30)
    assert reason in block
    assert "[validate_notebooks cell] 0001:" not in block


@pytest.mark.parametrize("source", ["\n".join(f"line_{i}()" for i in range(81)), "x" + "\u03bb" * 9000], ids=["line-limit", "utf8-limit"])
def test_cell_diagnostics_bound_source(tmp_path, source):
    notebook = tmp_path / "test_demo.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": source}]}), encoding="utf-8")
    diagnostics = validate_notebooks.NotebookCellDiagnostics(notebook)
    diagnostics.observe("Start executing cell 0")
    block = diagnostics.format(1, 30)
    lines = [line.split(": ", 1)[1] for line in block.splitlines() if line.startswith("[validate_notebooks cell] 00")]
    bounded = "\n".join(lines)
    assert len(lines) <= 80 and len(bounded.encode("utf-8")) <= 16 * 1024
    assert source.startswith(bounded) and "\ufffd" not in bounded
    assert "Source truncated" in block


@pytest.mark.parametrize("method", ["observe", "format"])
def test_cell_diagnostic_failure_preserves_exit_code(tmp_path, monkeypatch, capsys, method):
    notebook = tmp_path / "test_demo.ipynb"
    notebook.write_text('{"cells": []}', encoding="utf-8")
    diagnostics = validate_notebooks.NotebookCellDiagnostics(notebook)

    def broken_format(*args):
        raise ValueError("invalid cell source")

    monkeypatch.setattr(diagnostics, method, broken_format)
    retcode, _ = run_subprocess_with_timeout([sys.executable, "-c", "print('output'); raise SystemExit(7)"], 30, cell_diagnostics=diagnostics)
    assert retcode == 7
    assert "notebook cell diagnostics: ValueError: invalid cell source" in capsys.readouterr().out


# --- prepare_test_plan ---------------------------------------------------------------------------------------------------


def make_notebooks(root: Path, names: list[str], patched: bool = True) -> Path:
    notebooks_dir = root / "notebooks"
    for name in names:
        notebook_dir = notebooks_dir / name
        notebook_dir.mkdir(parents=True, exist_ok=True)
        (notebook_dir / f"{name}.ipynb").write_text("{}", encoding="utf-8")
        if patched:
            (notebook_dir / f"test_{name}.ipynb").write_text("{}", encoding="utf-8")
    return notebooks_dir


@pytest.fixture
def skip_files(tmp_path):
    skip_config = tmp_path / "skipped.yml"
    skip_config.write_text(SKIP_CONFIG, encoding="utf-8")
    ignore_txt = tmp_path / "ignore.txt"
    ignore_txt.write_text(
        "# Missing wheel\nnotebooks/ignored/ignored.ipynb\n# Also in the skip config\nnotebooks/skipcfg/skipcfg.ipynb\n"
        "# Outside this batch\nnotebooks/outofscope/outofscope.ipynb\n",
        encoding="utf-8",
    )
    return skip_config, ignore_txt


@pytest.mark.parametrize("moved", [False, True])
def test_prepare_test_plan_records_skip_reason(tmp_path, skip_files, moved):
    skip_config, ignore_txt = skip_files
    notebooks_dir = make_notebooks(tmp_path / "repo", NOTEBOOKS, patched=False)
    if moved:
        # Same layout as --move_notebooks_dir: an absolute notebooks directory outside of the repository
        notebooks_dir = Path(shutil.copytree(notebooks_dir, tmp_path / "moved" / "notebooks"))
    test_list = [f"notebooks/{name}/{name}.ipynb" for name in TESTING_LIST]
    test_plan = prepare_test_plan(
        {"os": "ubuntu-22.04", "python": "3.11", "device": "cpu"},
        test_list,
        str(skip_config),
        [str(ignore_txt)],
        notebooks_dir,
    )
    summary = {notebook.as_posix(): (report["status"], report["skip_reason"]) for notebook, report in test_plan.items()}
    assert summary == {
        "crash/crash.ipynb": ("", None),
        "fail/fail.ipynb": ("", None),
        "harness/harness.ipynb": ("", None),
        "ignored/ignored.ipynb": (NotebookStatus.SKIPPED, SkipReason.IGNORE_LIST),
        "missing/missing.ipynb": ("", None),
        "outofscope/outofscope.ipynb": (NotebookStatus.SKIPPED, None),
        "pass/pass.ipynb": ("", None),
        "skipcfg/skipcfg.ipynb": (NotebookStatus.SKIPPED, SkipReason.SKIP_CONFIG),
        "slow/slow.ipynb": ("", None),
    }
    assert all(report["path"] == notebooks_dir / notebook for notebook, report in test_plan.items())


def test_prepare_test_plan_without_test_list(tmp_path, skip_files):
    skip_config, _ = skip_files
    notebooks_dir = make_notebooks(tmp_path / "repo", ["a", "skipcfg"], patched=False)
    test_plan = prepare_test_plan({"os": "ubuntu-22.04", "python": "3.11", "device": "cpu"}, None, str(skip_config), ["notebooks/a/a.ipynb"], notebooks_dir)
    assert {n.as_posix(): (r["status"], r["skip_reason"]) for n, r in test_plan.items()} == {
        "a/a.ipynb": (NotebookStatus.SKIPPED, SkipReason.IGNORE_LIST),
        "skipcfg/skipcfg.ipynb": (NotebookStatus.SKIPPED, SkipReason.SKIP_CONFIG),
    }


@pytest.mark.parametrize(
    "workflow, job_key, os_name, device",
    [
        ("treon_nightly.yml", "build_treon_linux", "ubuntu-22.04", "cpu"),
        ("treon_nightly.yml", "build_treon_windows", "windows-2022", "cpu"),
        ("treon_nightly.yml", "build_treon_macos", "macos-15", "cpu"),
        ("treon_nightly.yml", "build_treon_igpu", "ubuntu-22.04", "igpu"),
        ("treon_nightly.yml", "build_treon_dgpu", "ubuntu-22.04", "dgpu"),
        ("treon_precommit.yml", "build_treon_linux", "ubuntu-22.04", "cpu"),
        ("treon_precommit.yml", "build_treon_windows", "windows-2022", "cpu"),
        ("treon_precommit.yml", "build_treon_macos", "macos-15", "cpu"),
    ],
)
@pytest.mark.parametrize("python_version, expected_skip", [("3.11", False), ("3.12", False), ("3.13", False), ("3.14", True)])
def test_python_314_skip_list_filters_both_workflows(tmp_path, workflow, job_key, os_name, device, python_version, expected_skip):
    repo_root = CI_DIR.parent
    jobs = yaml.safe_load((repo_root / ".github/workflows" / workflow).read_text(encoding="utf-8"))["jobs"]
    spec = workflow_job_spec(jobs[job_key])
    ignore_lists = job_ignore_lists({job_key: spec}, job_key, device, os_name, python_version, [])
    assert (".ci/py314_incompatible.txt" in ignore_lists) is expected_skip

    normalized_names = ["ernie-image", "flux.2-klein", "qwen-image-2.1"]
    pickle_names = ["language-quantize-bert"]
    if device == "cpu":
        # These notebooks already have separate GPU exclusions.
        normalized_names += ["ministral-3", "qwen3-asr", "text-to-speech-genai"]
        pickle_names += ["depth-anything", "siglip-zero-shot-image-classification", "whisper-asr-genai"]
    names = ["llm-code-assistant", "qwen3guard-stream", "inpainting-genai", "deepseek-r1", *normalized_names, *pickle_names, "unrelated"]
    notebooks_dir = make_notebooks(tmp_path, names, patched=False)
    skip_config = tmp_path / "empty.yml"
    skip_config.write_text("[]\n", encoding="utf-8")
    validation_config = {"os": os_name, "python": python_version, "device": "gpu" if device in ("igpu", "dgpu") else device}
    ignore_list_paths = [str(repo_root / item) for item in ignore_lists]
    test_plan = prepare_test_plan(validation_config, None, str(skip_config), ignore_list_paths, notebooks_dir)
    for name in names[:-1]:
        report = test_plan[Path(name) / f"{name}.ipynb"]
        assert (report["status"], report["skip_reason"]) == ((NotebookStatus.SKIPPED, SkipReason.IGNORE_LIST) if expected_skip else ("", None))
    assert (test_plan[Path("unrelated/unrelated.ipynb")]["status"], test_plan[Path("unrelated/unrelated.ipynb")]["skip_reason"]) == ("", None)
    sources = validate_notebooks.get_ignore_list_sources(ignore_list_paths, notebooks_dir)
    for name in names[:-1]:
        assert sources.get(f"{name}/{name}.ipynb") == ("py314_incompatible.txt" if expected_skip else None)


@pytest.mark.parametrize(
    "job_key, os_name, device, name, reason, source",
    [
        ("build_treon_linux", "ubuntu-22.04", "cpu", "language-quantize-bert", SkipReason.IGNORE_LIST, "py314_incompatible.txt"),
        ("build_treon_windows", "windows-2022", "cpu", "language-quantize-bert", SkipReason.SKIP_CONFIG, None),
        ("build_treon_igpu", "ubuntu-22.04", "igpu", "aloha-act", SkipReason.IGNORE_LIST, "not_allowed_resources.txt"),
        ("build_treon_dgpu", "ubuntu-22.04", "dgpu", "detectron2-to-openvino", SkipReason.IGNORE_LIST, "not_allowed_resources.txt"),
    ],
)
def test_nightly_python_314_skip_preserves_existing_precedence(job_key, os_name, device, name, reason, source):
    repo_root = CI_DIR.parent
    jobs = yaml.safe_load((repo_root / ".github/workflows/treon_nightly.yml").read_text(encoding="utf-8"))["jobs"]
    spec = workflow_job_spec(jobs[job_key])
    ignore_lists = job_ignore_lists({job_key: spec}, job_key, device, os_name, "3.14", [])
    collector = ResultCollector(None, "notebooks", None, repo_root, ".ci/skipped_notebooks.yml", Warnings())
    job = {
        "_os": os_name,
        "_python": "3.14",
        "_test_device": "gpu" if device in ("igpu", "dgpu") else device,
        "_ignore_lists": ignore_lists,
        "config_id": job_key,
    }
    assert collector._skip_reasons(job)[f"{name}/{name}.ipynb"] == (reason, source)


# --- main() with a fake run_test -------------------------------------------------------------------------------------------


class FakeRunTest:
    """Simulates run_test() outcomes by notebook name."""

    def __init__(self):
        self.calls = []
        self.log_cell_flags = []

    def __call__(
        self,
        notebook_path,
        root,
        timeout=7200,
        keep_artifacts=False,
        report_dir=".",
        source_venv_path=None,
        log_file=None,
        stats=None,
        log_cell_on_failure=False,
    ):
        name = Path(notebook_path).stem
        self.calls.append((name, log_file, stats))
        self.log_cell_flags.append(log_cell_on_failure)
        patched = f"test_{Path(notebook_path).name}"
        if name == "missing":
            return None
        if log_file is not None:
            Path(log_file).write_text(f"output of {name}\nTraceback (most recent call last):\nValueError: boom\n", encoding="utf-8")
        if stats is not None:
            stats["peak_rss_bytes"] = 1000
        if name == "crash":
            raise RuntimeError("harness exploded")
        (Path(report_dir) / f"test_{name}_env_after.txt").write_text(FREEZE, encoding="utf-8")
        if name == "harness":
            if stats is not None:
                stats["harness_error"] = "OSError: cannot spawn"
            return patched, -1, 0.5, "OpenVINO is missing", "OpenVINO is missing"
        return_codes = {"pass": 0, "fail": 1, "slow": -42}
        return patched, return_codes[name], 2.5, "2026.1.0", "2026.1.0"


@pytest.fixture
def main_setup(tmp_path, skip_files, monkeypatch):
    skip_config, ignore_txt = skip_files
    notebooks_dir = make_notebooks(tmp_path / "repo", NOTEBOOKS)
    fake = FakeRunTest()
    monkeypatch.setattr(validate_notebooks, "run_test", fake)

    def run_main(*extra_args, report_dir="report"):
        argv = [
            "validate_notebooks.py",
            "--notebooks_dir",
            str(notebooks_dir),
            "--ignore_config",
            str(skip_config),
            "--ignore_list",
            str(ignore_txt),
            "--test_list",
            *[f"notebooks/{name}/{name}.ipynb" for name in TESTING_LIST],
            "--os",
            "ubuntu-22.04",
            "--python",
            "3.11",
            "--device",
            "cpu",
            "--timeout",
            "1200",
            "--report_dir",
            str(tmp_path / report_dir),
            *extra_args,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        fake.calls.clear()
        return validate_notebooks.main()

    return run_main, fake, tmp_path


DASHBOARD_ARGS = ["--run_id", "123", "--run_attempt", "2", "--job_id", "", "--batch", "batch_1", "--runner_name", "", "--runner_label", "ubuntu-22.04-8-cores"]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_main_accepts_python_314_and_rejects_unsupported_version(main_setup):
    run_main, _, tmp_path = main_setup
    dashboard_dir = tmp_path / "dashboard_314"
    run_main("--python", "3.14", "--dashboard_dir", str(dashboard_dir), *DASHBOARD_ARGS, report_dir="report_314")
    data = assert_valid_fragment(dashboard_dir / "fragment.json")
    assert data["job"]["python"] == "3.14"
    assert {row["name"]: row["status"] for row in read_csv(tmp_path / "report_314" / "test_report.csv")}["pass/pass.ipynb"] == "SUCCESS"
    with pytest.raises(SystemExit) as exc:
        run_main("--python", "3.15")
    assert exc.value.code == 2


def test_main_cell_logging_flag_preserves_results(main_setup):
    run_main, fake, tmp_path = main_setup
    plain_exit = run_main(report_dir="plain")
    assert not any(fake.log_cell_flags)
    fake.log_cell_flags.clear()
    logged_exit = run_main("--log_cell_on_failure", report_dir="logged")
    assert all(fake.log_cell_flags)
    assert logged_exit == plain_exit
    assert read_csv(tmp_path / "plain" / "test_report.csv") == read_csv(tmp_path / "logged" / "test_report.csv")


def test_main_device_tag(main_setup):
    """GPU jobs validate for --device gpu; --device_tag (igpu / dgpu) only labels the fragment."""
    run_main, _, tmp_path = main_setup
    run_main("--dashboard_dir", str(tmp_path / "plain"), *DASHBOARD_ARGS, report_dir="report_plain")
    run_main("--dashboard_dir", str(tmp_path / "tagged"), *DASHBOARD_ARGS, "--device_tag", "igpu", report_dir="report_tagged")
    plain, tagged = (assert_valid_fragment(tmp_path / name / "fragment.json") for name in ("plain", "tagged"))
    assert (plain["job"]["device"], plain["job"]["test_device"]) == ("cpu", "cpu")
    assert (tagged["job"]["device"], tagged["job"]["test_device"]) == ("igpu", "cpu")
    assert [(r["notebook"], r["status"]) for r in tagged["results"]] == [(r["notebook"], r["status"]) for r in plain["results"]]
    assert read_csv(tmp_path / "report_tagged" / "test_report.csv") == read_csv(tmp_path / "report_plain" / "test_report.csv")


def test_ignore_list_sources(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("notebooks/a/a.ipynb\n\nnotebooks/b/b.ipynb\n", encoding="utf-8")
    second.write_text("notebooks/b/b.ipynb\nnotebooks/c/c.ipynb\n", encoding="utf-8")
    sources = validate_notebooks.get_ignore_list_sources([str(first), "notebooks/d/d.ipynb", str(second)], tmp_path / "repo" / "notebooks")
    assert sources == {"a/a.ipynb": "first.txt", "b/b.ipynb": "first.txt", "c/c.ipynb": "second.txt"}
    assert validate_notebooks.get_ignore_list_sources(None) == {}


def test_main_writes_fragment(main_setup, capsys):
    run_main, fake, tmp_path = main_setup

    exit_code_without = run_main(report_dir="report_plain")
    assert all(log_file is None and stats is None for _, log_file, stats in fake.calls)
    capsys.readouterr()

    dashboard_dir = tmp_path / "dashboard"
    exit_code = run_main("--dashboard_dir", str(dashboard_dir), *DASHBOARD_ARGS)
    assert exit_code == exit_code_without == 1
    assert read_csv(tmp_path / "report" / "test_report.csv") == read_csv(tmp_path / "report_plain" / "test_report.csv")
    assert "WARNING: nightly dashboard" not in capsys.readouterr().out

    data = assert_valid_fragment(dashboard_dir / "fragment.json")
    job = data["job"]
    assert job["run_id"] == 123 and job["run_attempt"] == 2 and job["job_id"] is None
    assert job["batch"] == "batch_1" and job["runner_name"] is None and job["runner_label"] == "ubuntu-22.04-8-cores"
    assert (job["device"], job["os"], job["python"], job["timeout_s"], job["separate_venv"]) == ("cpu", "ubuntu-22.04", "3.11", 1200, False)
    assert job["test_device"] == "cpu"
    assert job["complete"] is True and job["finished_at"]
    assert job["python_full_version"] and job["platform"]

    expected_planned = sorted(f"{name}/{name}.ipynb" for name in TESTING_LIST)
    assert data["planned"] == expected_planned

    results = {r["notebook"]: r for r in data["results"]}
    assert set(results) == set(expected_planned)
    assert {n: (r["status"], r["skip_reason"]) for n, r in results.items()} == {
        "pass/pass.ipynb": ("passed", None),
        "fail/fail.ipynb": ("failed", None),
        "slow/slow.ipynb": ("timeout", None),
        "missing/missing.ipynb": ("error", None),
        "crash/crash.ipynb": ("error", None),
        "harness/harness.ipynb": ("error", None),
        "skipcfg/skipcfg.ipynb": ("skipped", "skip_config"),
        "ignored/ignored.ipynb": ("skipped", "ignore_list"),
    }
    assert results["ignored/ignored.ipynb"]["skip_source"] == "ignore.txt"
    assert results["skipcfg/skipcfg.ipynb"]["skip_source"] is None and results["pass/pass.ipynb"]["skip_source"] is None
    assert results["missing/missing.ipynb"]["error_hint"] == "Patched notebook not found or invalid notebook path"
    assert results["crash/crash.ipynb"]["error_hint"] == "RuntimeError: harness exploded"
    assert results["harness/harness.ipynb"]["error_hint"] == "OSError: cannot spawn"
    assert results["harness/harness.ipynb"]["return_code"] == -1
    assert results["harness/harness.ipynb"]["openvino_before"] is None

    passed = results["pass/pass.ipynb"]
    assert passed["return_code"] == 0 and passed["duration_s"] == 2.5 and passed["peak_rss_bytes"] == 1000
    assert passed["openvino_before"] == passed["openvino_after"] == "2026.1.0"
    assert passed["log_file"] is None and not (dashboard_dir / "logs" / "pass__pass.log").exists()
    env_id = env_id_for(parse_pip_freeze(FREEZE))
    assert passed["env_id"] == env_id and passed["packages"] == {"openvino": "2026.1.0", "numpy": "2.2.6"}
    assert (dashboard_dir / "envs" / f"{env_id}.txt").is_file()
    assert passed["started_at"] <= passed["finished_at"]

    for name in ("fail", "slow", "crash", "harness"):
        result = results[f"{name}/{name}.ipynb"]
        assert result["log_file"] == f"logs/{name}__{name}.log"
        assert "ValueError: boom" in (dashboard_dir / result["log_file"]).read_text(encoding="utf-8")
    assert results["fail/fail.ipynb"]["return_code"] == 1
    assert results["slow/slow.ipynb"]["return_code"] == -42
    assert results["missing/missing.ipynb"]["log_file"] is None and results["missing/missing.ipynb"]["return_code"] is None
    assert results["crash/crash.ipynb"]["return_code"] is None and results["crash/crash.ipynb"]["peak_rss_bytes"] == 1000
    assert results["skipcfg/skipcfg.ipynb"]["started_at"] is None


def test_main_early_stop_finishes_fragment(main_setup):
    run_main, fake, tmp_path = main_setup
    dashboard_dir = tmp_path / "dashboard"
    run_main("--dashboard_dir", str(dashboard_dir), "--early_stop")
    data = assert_valid_fragment(dashboard_dir / "fragment.json")
    assert data["job"]["complete"] is True
    assert len(fake.calls) == 1
    executed = [r for r in data["results"] if r["status"] != "skipped"]
    assert [r["notebook"] for r in executed] == ["crash/crash.ipynb"]
    assert len(data["results"]) == 3


def test_main_fragment_failures_do_not_affect_testing(main_setup, monkeypatch, capsys):
    run_main, fake, tmp_path = main_setup
    exit_code_without = run_main(report_dir="report_plain")
    expected_csv = read_csv(tmp_path / "report_plain" / "test_report.csv")

    class BrokenWriter:
        def __init__(self, *args, **kwargs):
            raise PermissionError("read-only file system")

    monkeypatch.setattr(fragment_module, "FragmentWriter", BrokenWriter)
    capsys.readouterr()
    assert run_main("--dashboard_dir", str(tmp_path / "dashboard_broken"), report_dir="report_broken") == exit_code_without
    assert "WARNING: nightly dashboard fragment operation 'create_fragment_writer' failed: PermissionError" in capsys.readouterr().out
    assert all(log_file is None for _, log_file, _ in fake.calls)
    assert read_csv(tmp_path / "report_broken" / "test_report.csv") == expected_csv

    monkeypatch.undo()
    monkeypatch.setattr(validate_notebooks, "run_test", fake)

    original_add_result = fragment_module.FragmentWriter.add_result

    def broken_add_result(self, notebook, status, **kwargs):
        if status != "skipped":
            raise OSError("disk full")
        return original_add_result(self, notebook, status, **kwargs)

    def broken_finish(self):
        raise OSError("disk full")

    monkeypatch.setattr(fragment_module.FragmentWriter, "add_result", broken_add_result)
    monkeypatch.setattr(fragment_module.FragmentWriter, "finish", broken_finish)
    assert run_main("--dashboard_dir", str(tmp_path / "dashboard_full"), report_dir="report_full") == exit_code_without
    out = capsys.readouterr().out
    assert "WARNING: nightly dashboard fragment operation 'record_fragment_result' failed: OSError: disk full" in out
    assert "WARNING: nightly dashboard fragment operation 'broken_finish' failed: OSError: disk full" in out
    assert assert_valid_fragment(tmp_path / "dashboard_full" / "fragment.json")["job"]["complete"] is False
    assert read_csv(tmp_path / "report_full" / "test_report.csv") == expected_csv


# --- standalone copy without nightly_report (as in the Docker image) ------------------------------------------------------

# Mirrors the Dockerfile: only these scripts are copied to /tmp/scripts
DOCKER_SCRIPTS = ("validate_notebooks.py", "validation_config.py")

STANDALONE_MAIN = """
import sys

import validate_notebooks

sys.argv = ["validate_notebooks.py", *sys.argv[1:]]
exit_code = validate_notebooks.main()
print("imported nightly_report:", any(name.split(".")[0] == "nightly_report" for name in sys.modules))
print("exit code:", exit_code)
"""


@pytest.fixture
def standalone_scripts(tmp_path) -> Path:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for name in DOCKER_SCRIPTS:
        shutil.copy(CI_DIR / name, scripts_dir / name)
    return scripts_dir


def run_standalone(scripts_dir: Path, *args) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(  # nosec B603 - fixed command built from test data
        [sys.executable, *map(str, args)], cwd=scripts_dir, env=env, capture_output=True, text=True, timeout=120
    )


def test_standalone_script_help(standalone_scripts):
    result = run_standalone(standalone_scripts, standalone_scripts / "validate_notebooks.py", "--help")
    assert result.returncode == 0, result.stderr
    assert "--dashboard_dir" in result.stdout


@pytest.mark.parametrize("dashboard", [False, True])
def test_standalone_script_main(tmp_path, standalone_scripts, dashboard):
    notebooks_dir = make_notebooks(tmp_path / "repo", ["a", "b"])
    args = [
        "--notebooks_dir",
        notebooks_dir,
        "--ignore_config",
        tmp_path / "no_skips.yml",
        "--ignore_list",
        "notebooks/a/a.ipynb",
        "notebooks/b/b.ipynb",
        "--os",
        "ubuntu-22.04",
        "--python",
        "3.11",
        "--device",
        "cpu",
        "--report_dir",
        tmp_path / "report",
    ]
    if dashboard:
        args += ["--dashboard_dir", tmp_path / "dashboard"]
    result = run_standalone(standalone_scripts, "-c", STANDALONE_MAIN, *args)
    assert result.returncode == 0, result.stderr
    assert "exit code: 0" in result.stdout
    assert "imported nightly_report: False" in result.stdout
    assert (tmp_path / "report" / "test_report.csv").is_file()
    if dashboard:
        assert "WARNING: nightly dashboard fragment operation 'create_fragment_writer' failed: ModuleNotFoundError" in result.stdout
        assert not (tmp_path / "dashboard").exists()
    else:
        assert "WARNING" not in result.stdout


# --- end-to-end with treon -------------------------------------------------------------------------------------------------


def write_notebook(path: Path, source: str):
    nbformat = pytest.importorskip("nbformat")
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_code_cell("print('cell output')"), nbformat.v4.new_code_cell(source)]
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, str(path))


def test_main_end_to_end_with_treon(tmp_path, monkeypatch, restore_environ):
    pytest.importorskip("treon")
    pytest.importorskip("ipykernel")
    notebooks_dir = tmp_path / "repo" / "notebooks"
    for name, source in (("ok", "x = 1 + 1\nprint(x)"), ("bad", "raise ValueError('boom from notebook')")):
        write_notebook(notebooks_dir / name / f"{name}.ipynb", source)
        shutil.copy(notebooks_dir / name / f"{name}.ipynb", notebooks_dir / name / f"test_{name}.ipynb")

    monkeypatch.setattr(validate_notebooks, "print_disk_usage", lambda *args, **kwargs: None)
    dashboard_dir = tmp_path / "dashboard"
    argv = [
        "validate_notebooks.py",
        "--notebooks_dir",
        str(notebooks_dir),
        "--ignore_config",
        str(tmp_path / "no_skips.yml"),
        "--os",
        "ubuntu-22.04",
        "--python",
        f"{sys.version_info.major}.{sys.version_info.minor}",
        "--device",
        "cpu",
        "--timeout",
        "300",
        "--report_dir",
        str(tmp_path / "report"),
        "--dashboard_dir",
        str(dashboard_dir),
        "--run_id",
        "1",
        "--job_id",
        "",
        "--batch",
        "batch_0",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert validate_notebooks.main() == 1

    rows = {row["name"]: row["status"] for row in read_csv(tmp_path / "report" / "test_report.csv")}
    assert rows == {"bad/bad.ipynb": NotebookStatus.FAILED, "ok/ok.ipynb": NotebookStatus.SUCCESS}

    data = assert_valid_fragment(dashboard_dir / "fragment.json")
    assert data["job"]["complete"] is True
    assert data["planned"] == ["bad/bad.ipynb", "ok/ok.ipynb"]
    results = {r["notebook"]: r for r in data["results"]}
    assert results["ok/ok.ipynb"]["status"] == "passed" and results["ok/ok.ipynb"]["log_file"] is None
    assert results["bad/bad.ipynb"]["status"] == "failed" and results["bad/bad.ipynb"]["return_code"] != 0
    log = (dashboard_dir / results["bad/bad.ipynb"]["log_file"]).read_text(encoding="utf-8")
    assert "boom from notebook" in log
    assert sorted(p.name for p in (dashboard_dir / "logs").iterdir()) == ["bad__bad.log"]
    for result in results.values():
        assert result["peak_rss_bytes"] and result["peak_rss_bytes"] > 0
        assert result["env_id"] and (dashboard_dir / "envs" / f"{result['env_id']}.txt").is_file()
        assert result["openvino_before"] == result["packages"].get("openvino") and result["duration_s"] > 0


@pytest.mark.parametrize("remove_files", [True, False])
def test_ensure_free_disk_space_cleans_and_waits_only_when_low(tmp_path, monkeypatch, remove_files):
    gib = 2**30
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    hf_cache, torch_cache, venv = tmp_path / "home" / ".cache" / "huggingface", tmp_path / "home" / ".cache" / "torch", tmp_path / ".venv" / "sibling"
    for path in (hf_cache, torch_cache, venv):
        path.mkdir(parents=True)
    monkeypatch.setattr(validate_notebooks.time, "sleep", lambda _: None)

    monkeypatch.setattr(validate_notebooks, "get_free_disk_space", lambda _: 50 * gib)
    assert validate_notebooks.ensure_free_disk_space(tmp_path, 40 * gib, remove_files) == 50 * gib
    assert venv.exists() and hf_cache.exists()

    # Space is reclaimed with a delay after the files are removed
    free = iter([10 * gib, 20 * gib, 45 * gib])
    monkeypatch.setattr(validate_notebooks, "get_free_disk_space", lambda _: next(free))
    assert validate_notebooks.ensure_free_disk_space(tmp_path, 40 * gib, remove_files) == 45 * gib
    assert venv.parent.exists() != remove_files and hf_cache.exists() != remove_files
    assert torch_cache.exists()


def test_ensure_free_disk_space_stops_waiting_when_space_stalls(tmp_path, monkeypatch, capsys):
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(validate_notebooks.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(validate_notebooks.time, "sleep", lambda _: None)
    monkeypatch.setattr(validate_notebooks, "get_free_disk_space", lambda _: 2**30)
    assert validate_notebooks.ensure_free_disk_space(tmp_path, 40 * 2**30, remove_files=False, stall_timeout=30) == 2**30
    assert "WARNING: Disk space after cleanup: 1.0 GiB free" in capsys.readouterr().out


def test_ensure_free_disk_space_removes_only_files_created_by_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "input.txt").write_text("kept")
    (tmp_path / "helper.py").write_text("kept")
    files_before = validate_notebooks.get_tree_state(tmp_path)

    (tmp_path / "data" / "model.bin").write_text("new")
    (tmp_path / "hub" / "models--org--model").mkdir(parents=True)
    (tmp_path / ".venv" / "sibling").mkdir(parents=True)
    monkeypatch.setattr(validate_notebooks, "get_free_disk_space", lambda _: 0)
    monkeypatch.setattr(validate_notebooks.time, "sleep", lambda _: None)
    validate_notebooks.ensure_free_disk_space(tmp_path, 2**30, files_before=files_before, wait_timeout=0)

    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == ["data", "data/input.txt", "helper.py"]

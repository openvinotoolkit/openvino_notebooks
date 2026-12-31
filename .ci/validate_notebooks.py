import sys
import time
import os
import subprocess  # nosec - disable B404:import-subprocess check
import csv
import json
import shutil
import platform
import psutil
import threading
import queue
import yaml
import traceback
import re

from argparse import ArgumentParser
from pathlib import Path
from typing import TYPE_CHECKING, Optional, TypedDict
from validation_config import ValidationConfig, validation_config_arg, SkippedNotebook

if TYPE_CHECKING:
    # nightly_report is imported lazily (only with --dashboard_dir): the Docker image ships this script without it
    from nightly_report.fragment import FragmentWriter

ROOT = Path(__file__).parents[1]

NOTEBOOKS_DIR = Path("notebooks")

# Reasons for excluding a notebook of the testing list; same values as nightly_report.constants.SkipReason
# (kept local: the Docker image ships this script without the nightly_report package)
SKIP_CONFIG = "skip_config"
IGNORE_LIST = "ignore_list"

SKIPPED_NOTEBOOKS_CONFIG_FILENAME = "skipped_notebooks.yml"

# Must match `setup_notebook_venv()` in utils/notebook_utils.py: `.venv`, or `.venv/<notebook name without extension>`
# when the notebook name is passed (notebooks sharing a directory)
NOTEBOOK_VENV_DIR = Path(".venv")


def get_named_notebook_venv_dir(notebook_path: Path) -> Path:
    return (notebook_path.parent / NOTEBOOK_VENV_DIR / notebook_path.stem).absolute()


def get_notebook_venv_python(notebook_path: Path) -> Path:
    named_venv_dir = get_named_notebook_venv_dir(notebook_path)
    venv_dir = named_venv_dir if named_venv_dir.exists() else (notebook_path.parent / NOTEBOOK_VENV_DIR).absolute()
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


class NotebookStatus:
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    SKIPPED = "SKIPPED"
    NOT_RUN = "NOT_RUN"
    EMPTY = "EMPTY"


class NotebookReport(TypedDict):
    status: str
    path: Path
    duration: float = 0
    skip_reason: Optional[str]  # SKIP_CONFIG / IGNORE_LIST for notebooks of the testing list that are excluded


TestPlan = dict[Path, NotebookReport]


def parse_arguments():
    parser = ArgumentParser()
    parser.add_argument("--ignore_config", required=False, default=SKIPPED_NOTEBOOKS_CONFIG_FILENAME)
    parser.add_argument("--ignore_list", required=False, nargs="+", default=None)
    parser.add_argument("--test_list", required=False, nargs="+", default=None)
    parser.add_argument("--os", type=validation_config_arg("os"))
    parser.add_argument("--python", type=validation_config_arg("python"))
    parser.add_argument("--device", type=validation_config_arg("device"))
    parser.add_argument("--early_stop", action="store_true")
    parser.add_argument("--report_dir", default="report")
    parser.add_argument("--keep_artifacts", action="store_true")
    parser.add_argument(
        "--min_free_disk_gb",
        type=float,
        default=None,
        help="Opt-in: after each notebook, if free disk space is below this many GiB, also remove the notebook directory's shared "
        "virtual environments, everything the notebook created in its directory (models, Hugging Face cache) and "
        "~/.cache/huggingface, then wait for the space to be reclaimed",
    )
    parser.add_argument("--collect_reports", action="store_true")
    parser.add_argument(
        "--log_cell_on_failure",
        action="store_true",
        help="Log bounded CI-patched source of the last-reported cell on notebook failure (off by default)",
    )
    parser.add_argument("--move_notebooks_dir")
    parser.add_argument("--notebooks_dir", default=ROOT / NOTEBOOKS_DIR)
    parser.add_argument("--job_name")
    parser.add_argument("--upload_to_db")
    parser.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="Timeout for running single notebook in seconds",
    )
    parser.add_argument(
        "--dashboard_dir",
        type=Path,
        default=None,
        help="Opt-in: directory to write the nightly dashboard fragment (fragment.json, logs of non-passed notebooks, pip freezes) to",
    )
    # Dashboard fragment metadata; empty values (e.g. unset workflow expressions) are treated as missing
    parser.add_argument("--run_id", type=optional_int_arg, default=None)
    parser.add_argument("--run_attempt", type=optional_int_arg, default=None)
    parser.add_argument("--job_id", type=optional_int_arg, default=None)
    parser.add_argument("--batch", type=optional_str_arg, default=None)
    parser.add_argument("--runner_name", type=optional_str_arg, default=None)
    parser.add_argument("--runner_label", type=optional_str_arg, default=None)
    parser.add_argument("--container_image", type=optional_str_arg, default=None)
    parser.add_argument(
        "--device_tag",
        type=optional_str_arg,
        default=None,
        help="Dashboard device label when --device is too coarse (e.g. 'igpu' or 'dgpu' for --device gpu); defaults to --device",
    )

    return parser.parse_args()


def optional_int_arg(value: str) -> Optional[int]:
    # Lenient on purpose: dashboard metadata must never break the test run
    try:
        return int(value) if value.strip() else None
    except ValueError:
        print(f"WARNING: ignoring non-integer argument value '{value}'", flush=True)
        return None


def optional_str_arg(value: str) -> Optional[str]:
    return value if value.strip() else None


def move_notebooks(nb_dir):
    current_notebooks_dir = ROOT / NOTEBOOKS_DIR
    shutil.copytree(current_notebooks_dir, nb_dir)


def collect_python_packages(python_executable: Path, output_file: Path):
    reqs = subprocess.check_output(
        [str(python_executable), "-m", "pip", "freeze"],
        shell=(platform.system() == "Windows"),
    )
    with output_file.open("wb") as f:
        f.write(reqs)


def get_ignored_notebooks_from_yaml(validation_config: ValidationConfig, skip_config_file_path: Path) -> list[Path]:
    """Notebooks (repo-root-relative paths as written in the yaml) skipped for the given validation config."""
    ignored_notebooks: list[Path] = []
    if not skip_config_file_path.exists():
        print(f"Skipped notebooks config yaml file does not exist at path '{str(skip_config_file_path)}'.")
        return ignored_notebooks
    with open(skip_config_file_path, "r") as f:
        skipped_notebooks_config: list[SkippedNotebook] = yaml.safe_load(f)
    for skipped_notebook in skipped_notebooks_config:
        skips = skipped_notebook["skips"]
        for skip in skips:
            for key in validation_config.keys():
                if not validation_config[key]:
                    print(f"Warning: validation config argument '{key}' is not provided.")
                if validation_config[key] in skip.get(key, []):
                    ignored_notebooks.append(Path(skipped_notebook["notebook"]))

    return list(set(ignored_notebooks))


def get_ignore_list_notebooks(ignore_list: Optional[list[str]]) -> list[Path]:
    """Notebooks from `--ignore_list` items: `*.txt` files (repo-root-relative paths or comments) or notebook paths."""
    ignored_notebooks: list[Path] = []
    if ignore_list is None:
        return ignored_notebooks
    for ignore_item in ignore_list:
        if ignore_item.endswith(".txt"):
            with open(ignore_item, "r", encoding="utf-8") as f:
                for line in f:
                    item = line.strip()
                    if item and not item.startswith("#"):
                        ignored_notebooks.append(Path(item))
        else:
            ignored_notebooks.append(Path(ignore_item))
    return ignored_notebooks


def get_ignore_list_sources(ignore_list: Optional[list[str]], notebooks_dir: Path = ROOT / NOTEBOOKS_DIR) -> dict[str, str]:
    """Posix notebooks-dir-relative notebook path -> file name of the first `*.txt` ignore list containing it."""
    sources: dict[str, str] = {}
    for ignore_item in ignore_list or []:
        if not ignore_item.endswith(".txt"):
            continue
        for notebook in get_ignore_list_notebooks([ignore_item]):
            relative_notebook = Path(os.path.relpath(notebooks_dir.parent / notebook, notebooks_dir)).as_posix()
            sources.setdefault(relative_notebook, Path(ignore_item).name)
    return sources


def resolve_skip_reasons(validation_config: ValidationConfig, skip_config_file_path: Path, ignore_list: Optional[list[str]]) -> dict[str, str]:
    """Posix repo-root-relative notebook path (as written) -> SKIP_CONFIG / IGNORE_LIST; the skip config takes precedence."""
    skip_config_notebooks = get_ignored_notebooks_from_yaml(validation_config, skip_config_file_path)
    ignore_list_notebooks = get_ignore_list_notebooks(ignore_list)
    reasons: dict[str, str] = {notebook.as_posix(): IGNORE_LIST for notebook in ignore_list_notebooks}
    reasons.update({notebook.as_posix(): SKIP_CONFIG for notebook in skip_config_notebooks})
    return reasons


def get_existing_tests(test_list_to_check: list, test_plan: TestPlan) -> TestPlan:
    existing_tests: Path = []
    for test in test_list_to_check:
        if test in test_plan:
            existing_tests.append(test)
        else:
            print(f"WARNING: Notebook '{test}' is not found in notebooks directory '{str(ROOT / NOTEBOOKS_DIR)}'.")
    return existing_tests


def prepare_test_plan(
    validation_config: ValidationConfig,
    test_list: Optional[list[str]],
    ignore_config: str,
    ignore_list: Optional[list[str]],
    notebooks_dir: Optional[Path] = ROOT / NOTEBOOKS_DIR,
) -> TestPlan:
    notebooks_dir = notebooks_dir or ROOT / NOTEBOOKS_DIR
    notebooks: list[Path] = sorted(
        list([n for n in notebooks_dir.rglob("**/*.ipynb") if not n.name.startswith("test_") and NOTEBOOK_VENV_DIR.name not in n.parts])
    )

    print(f"All notebooks: {notebooks}")

    test_plan: TestPlan = {
        Path(os.path.relpath(notebook, notebooks_dir)): NotebookReport(status="", path=notebook, duration=0, skip_reason=None) for notebook in notebooks
    }

    skip_config_file_path = Path(__file__).parents[0] / ignore_config
    # Repo-root-relative paths from the skip config yaml and from `--ignore_list` items (txt files or notebook paths)
    raw_skip_reasons = resolve_skip_reasons(validation_config, skip_config_file_path, ignore_list)
    ignored_notebooks = [Path(n) for n in raw_skip_reasons]
    skip_reasons: dict[Path, str] = {}
    try:
        for n, reason in zip(ignored_notebooks, raw_skip_reasons.values()):
            relative_notebook = (
                n.relative_to(notebooks_dir)
                if n.is_absolute() and n.is_relative_to(notebooks_dir)
                else Path(os.path.relpath(notebooks_dir.parent / n, notebooks_dir))
            )
            if skip_reasons.get(relative_notebook) != SKIP_CONFIG:
                skip_reasons[relative_notebook] = reason
        ignored_notebooks = list(skip_reasons)
    except ValueError:
        raise ValueError(
            f"Ignore list items should be relative to repo root (e.g. 'notebooks/subdir/notebook.ipynb').\nInvalid ignored notebooks: {ignored_notebooks}"
        )

    ignored_notebooks = get_existing_tests(ignored_notebooks, test_plan)
    ignored_notebooks = sorted(ignored_notebooks)
    print(f"Ignored notebooks: {ignored_notebooks}")

    testing_notebooks: list[Path] = []
    if not test_list:
        testing_notebooks = [Path(n) for n in test_plan.keys()]
    elif len(test_list) == 1 and test_list[0].endswith(".txt"):
        with open(test_list[0], "r") as f:
            for line in f.readlines():
                changed_file_path = Path(line.strip())
                if changed_file_path.resolve() == (ROOT / "requirements.txt").resolve():
                    print("requirements.txt changed, check all notebooks")
                    testing_notebooks = [Path(n) for n in test_plan.keys()]
                    break
                if changed_file_path.suffix != ".ipynb":
                    continue
                try:
                    testing_notebook_path = Path(os.path.relpath(changed_file_path, NOTEBOOKS_DIR))
                except ValueError:
                    raise ValueError(
                        "Items in test list file should be relative to repo root (e.g. 'notebooks/subdir/notebook.ipynb').\n"
                        f"Invalid line: {changed_file_path}"
                    )
                testing_notebooks.append(testing_notebook_path)
    elif all(not item.endswith(".txt") for item in test_list):
        # Handle direct notebooks paths passed as arguments
        for notebook_path_str in test_list:
            notebook_path = Path(notebook_path_str.strip())
            if notebook_path.suffix != ".ipynb":
                print(f"Warning: Skipping non-notebook file: {notebook_path}")
                continue
            try:
                testing_notebook_path = Path(os.path.relpath(notebook_path, NOTEBOOKS_DIR))
            except ValueError:
                raise ValueError(
                    "Items in test list should be relative to repo root (e.g. 'notebooks/subdir/notebook.ipynb').\n" f"Invalid notebook path: {notebook_path}"
                )
            testing_notebooks.append(testing_notebook_path)
    else:
        raise ValueError(
            "Testing notebooks should be provided to '--test_list' argument as:\n"
            "  1. A single txt file (e.g., '--test_list notebooks.txt'), OR\n"
            "  2. Multiple notebook paths (e.g., '--test_list notebooks/a.ipynb notebooks/b.ipynb'), OR\n"
            "  3. Empty to test all notebooks.\n"
            f"Received test list: {test_list}"
        )

    testing_notebooks = get_existing_tests(testing_notebooks, test_plan)
    testing_notebooks = sorted(list(set(testing_notebooks)))
    print(f"Testing notebooks: {testing_notebooks}")

    for notebook in test_plan:
        if notebook not in testing_notebooks:
            test_plan[notebook]["status"] = NotebookStatus.SKIPPED
        if notebook in ignored_notebooks:
            test_plan[notebook]["status"] = NotebookStatus.SKIPPED
            if notebook in testing_notebooks:
                test_plan[notebook]["skip_reason"] = skip_reasons[notebook]

    return test_plan


def clean_test_artifacts(before_test_files: list[Path], after_test_files: list[Path]):
    for file_path in after_test_files:
        if file_path in before_test_files or not file_path.exists():
            continue
        if file_path.is_file():
            try:
                file_path.unlink()
            except Exception:  # nosec B110 - best-effort cleanup of test artifacts
                pass
        else:
            shutil.rmtree(file_path, ignore_errors=True)


def get_dir_state(dir_path: Path) -> list[Path]:
    """Returns a list containing the directory itself (if exists) and all its contents."""
    if not dir_path.exists():
        return []
    return [dir_path] + sorted(dir_path.rglob("*"))


def get_free_disk_space(path: Path) -> int:
    return shutil.disk_usage(path.absolute()).free


def get_tree_state(dir_path: Path) -> set[Path]:
    """Returns all paths below `dir_path` (recursively), skipping its notebook virtual environments directory."""
    state = set()
    for root, dirs, files in os.walk(dir_path):
        root_path = Path(root)
        if root_path == dir_path and NOTEBOOK_VENV_DIR.name in dirs:
            dirs.remove(NOTEBOOK_VENV_DIR.name)
        state.update(root_path / name for name in dirs + files)
    return state


def remove_new_files(dir_path: Path, files_before: set[Path]):
    """Removes paths below `dir_path` missing from `files_before`, e.g. models nested in pre-existing directories."""
    for root, dirs, files in os.walk(dir_path):
        root_path = Path(root)
        for name in files:
            path = root_path / name
            if path not in files_before:
                path.unlink(missing_ok=True)
        for name in list(dirs):
            path = root_path / name
            is_venv = root_path == dir_path and name == NOTEBOOK_VENV_DIR.name
            if is_venv or path not in files_before:
                dirs.remove(name)
            if not is_venv and path not in files_before:
                print(f"Removing {path}", flush=True)
                if path.is_symlink():
                    path.unlink(missing_ok=True)
                else:
                    shutil.rmtree(path, ignore_errors=True)


def ensure_free_disk_space(
    notebook_dir: Path,
    min_free_bytes: int,
    remove_files: bool = True,
    files_before: Optional[set[Path]] = None,
    wait_timeout: float = 300,
    stall_timeout: float = 30,
    poll_interval: float = 5,
) -> int:
    """Frees disk space when it drops below `min_free_bytes` and waits until it is reclaimed.

    Removes the notebook directory's virtual environments, everything created in it since `files_before` (models and
    the Hugging Face cache, which `run_test` points there) and the user-level Hugging Face cache.
    Removed files may be released with a delay (e.g. while child processes still hold them open), which otherwise
    leaves the next notebook with the previous notebook's footprint.
    """
    free = get_free_disk_space(notebook_dir)
    if free >= min_free_bytes:
        return free
    gib = 2**30
    print(f"Low disk space: {free / gib:.1f} GiB free, {min_free_bytes / gib:.1f} GiB required", flush=True)
    if remove_files:
        if files_before is not None:
            remove_new_files(notebook_dir, files_before)
        # Shared `.venv` may hold environments of sibling notebooks; they are recreated on demand
        for path in [notebook_dir / NOTEBOOK_VENV_DIR, Path.home() / ".cache" / "huggingface"]:
            if path.exists():
                print(f"Removing {path}", flush=True)
                shutil.rmtree(path, ignore_errors=True)
    start = last_growth = time.monotonic()
    best = free = get_free_disk_space(notebook_dir)
    while free < min_free_bytes:
        now = time.monotonic()
        if now - start >= wait_timeout or now - last_growth >= stall_timeout:
            break
        time.sleep(poll_interval)
        free = get_free_disk_space(notebook_dir)
        if free > best:
            best, last_growth = free, time.monotonic()
    waited = time.monotonic() - start
    level = "" if free >= min_free_bytes else "WARNING: "
    print(f"{level}Disk space after cleanup: {free / gib:.1f} GiB free (waited {waited:.0f}s)", flush=True)
    return free


def get_base_openvino_version() -> str:
    try:
        import openvino as ov

        version = ov.get_version()
        print(f"OpenVINO version in environment before tests started: {version}")
    except ImportError:
        print("OpenVINO is missing in validation environment.")
        version = "Openvino is missing"
    return version


def get_pip_package_version(python_executable: Path, package: str, text_input: str, missing_return: str) -> str:
    command = [str(python_executable), "-m", "pip", "show", package]
    try:
        output = subprocess.check_output(
            command,
            shell=(platform.system() == "Windows"),
            universal_newlines=True,
        )
        version_line = next((line for line in output.splitlines() if line.startswith("Version: ")), None)
        if version_line:
            version = version_line.split("Version: ")[1].strip()
            print(f"{text_input}: {version}")
            return version
        else:
            print(f"{package} is missing in validation environment.")
            return missing_return
    except subprocess.CalledProcessError:
        print(f"{package} is missing in validation environment.")
        return missing_return


def get_dir_size(path: Path) -> int:
    total = 0
    try:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        for entry in path.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    except Exception:  # nosec B110 - non-critical disk size estimation
        pass
    return total


def print_disk_usage(label: str, notebook_dir: Path):
    try:
        # Free disk space
        total, used, free = shutil.disk_usage(notebook_dir.absolute().anchor)

        # Notebook dir size
        nb_dir_size = get_dir_size(notebook_dir)

        # Cache dir size
        cache_dir = Path.home() / ".cache"
        cache_size = get_dir_size(cache_dir)

        print(
            f"DEBUG [{label}] Free Space: {free} | Notebook Dir: {nb_dir_size} | ~/.cache: {cache_size}",
            flush=True,
        )
    except Exception as e:
        print(f"Error checking disk usage: {e}")


def read_output_thread(process, output_queue):
    """
    Thread target helper function to read subprocess output in real-time.
    """
    try:
        for line in iter(process.stdout.readline, ""):
            if line:
                output_queue.put(line)
        output_queue.put(None)  # Signal EOF
    except Exception as e:
        print(f"Exception during read_output_thread method: {e}", flush=True)
        output_queue.put(None)  # Signal error/EOF


def print_subprocess_output(line):
    """Print subprocess output without failing on the console encoding."""
    output_encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    safe_line = line.encode(output_encoding, errors="backslashreplace").decode(output_encoding)
    print(safe_line, end="", flush=True)


def kill_process_tree(pid):
    """Kill process tree using platform-specific methods."""
    try:
        if platform.system() == "Windows":
            # On Windows, kill all children in the process group
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            print(
                f"Killing process tree: parent PID {pid} with {len(children)} children",
                flush=True,
            )
            for child in children:
                try:
                    print(f"Killing child process PID {child.pid}", flush=True)
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                    print(f"Could not kill child PID {child.pid}: {e}", flush=True)
            try:
                parent.kill()
                print(f"Killed parent process PID {pid}", flush=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                print(f"Could not kill parent PID {pid}: {e}", flush=True)
        else:
            # On Unix, kill the entire process group
            import signal

            os.killpg(pid, signal.SIGKILL)
            print(f"Killed process group PID {pid}", flush=True)
    except Exception as e:
        print(f"Error killing process tree PID {pid}: {e}", flush=True)


def process_tree_rss(pid: int) -> int:
    """Resident memory of the process and all its descendants in bytes."""
    process = psutil.Process(pid)
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.Error:
            pass
    return rss


class NotebookCellDiagnostics:
    """Track Treon's zero-based notebook cell markers without changing execution."""

    PREFIX = "[validate_notebooks cell] "

    def __init__(self, notebook: Path):
        self.notebook = notebook
        self.cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        self.cell_index: Optional[int] = None
        self.marker_time: Optional[float] = None

    def observe(self, line: str):
        match = re.fullmatch(r"Start executing cell (\d{1,9})", line.strip())
        if match:
            self.cell_index = int(match.group(1))
            self.marker_time = time.perf_counter()

    def format(self, return_code: int, timeout: int) -> str:
        index = self.cell_index
        lines = [
            f"BEGIN cell_index={index if index is not None else 'unknown'}",
            f"Notebook: {self.notebook.name}; return code: {return_code}" + (f"; notebook timeout: {timeout}s" if return_code == -42 else ""),
            "Location is the last-reported cell, not a proven failing statement.",
        ]
        if index is None:
            lines.append("Source unavailable: no Treon cell marker received.")
        elif index >= len(self.cells):
            lines.append("Source unavailable: cell is outside the patched notebook (Treon appends unittest/doctest cells).")
        else:
            cell = self.cells[index]
            lines.append(f"Cell index: {index} (zero-based); position: {index + 1}; type: {cell['cell_type']}")
            if self.marker_time is not None:
                lines.append(f"Approximate seconds since marker receipt: {time.perf_counter() - self.marker_time:.2f}")
            source = cell["source"]
            if isinstance(source, list):
                source = "".join(source)
            if cell["cell_type"] != "code" or not source.strip():
                lines.append("Source unavailable: last-reported cell is not executable code.")
            else:
                source = "\n".join(source.splitlines())
                bounded = "\n".join(source.split("\n")[:80]).encode("utf-8")[: 16 * 1024].decode("utf-8", errors="ignore")
                lines.extend(f"{number:04d}: {line}" for number, line in enumerate(bounded.split("\n"), 1))
                if bounded != source:
                    lines.append("Source truncated (maximum 80 lines / 16 KiB).")
        lines.append("END")
        return "\n" + "".join(f"{self.PREFIX}{line}\n" for line in lines)


class SubprocessOutputLog:
    """Best-effort copy of subprocess output to a file; I/O errors disable the copy instead of failing the run."""

    def __init__(self, path: Optional[Path]):
        self.file = None
        if path is None:
            return
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.file = open(path, "a", encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"WARNING: cannot open output log file '{path}': {e}", flush=True)

    def write(self, text: str):
        if self.file is None:
            return
        try:
            self.file.write(text)
            # Flush every line so the log survives a crash of the job
            self.file.flush()
        except Exception as e:
            print(f"WARNING: cannot write output log file: {e}", flush=True)
            self.close()

    def close(self):
        if self.file is None:
            return
        try:
            self.file.close()
        except Exception as e:
            print(f"WARNING: cannot close output log file: {e}", flush=True)
        self.file = None


def run_subprocess_with_timeout(
    cmd,
    timeout,
    shell=False,
    description="Process",
    log_file: Optional[Path] = None,
    stats: Optional[dict] = None,
    cell_diagnostics: Optional[NotebookCellDiagnostics] = None,
):
    """
    Run a subprocess with real-time output and timeout protection.

    Args:
        cmd: Command to run (list or string)
        timeout: Timeout in seconds
        shell: Whether to use shell=True
        description: Description for logging purposes
        log_file: Optional file to append the process output to (in addition to printing it)
        stats: Optional dict filled with "peak_rss_bytes" (sampled peak memory of the process tree)
            and "harness_error" (exception raised while running the process)
        cell_diagnostics: Opt-in notebook cell tracking and failure-source logging

    Returns:
        tuple: (return_code, duration)
    """
    # Convert all Path objects to strings in cmd list
    if isinstance(cmd, list):
        cmd = [str(item) for item in cmd]
    print(
        f"Running {description}: {' '.join(cmd) if isinstance(cmd, list) else cmd}",
        flush=True,
    )
    start_time = time.perf_counter()
    process = None
    retcode = None
    output_log = SubprocessOutputLog(log_file)
    timed_out = False
    last_rss_sample = None

    def log_output(line: str):
        nonlocal cell_diagnostics
        print_subprocess_output(line)
        output_log.write(line)
        if cell_diagnostics is not None:
            try:
                cell_diagnostics.observe(line)
            except Exception as e:
                print(f"WARNING: cannot track notebook cell diagnostics: {type(e).__name__}: {e}", flush=True)
                cell_diagnostics = None

    # Setup process group creation for proper child process management
    popen_kwargs = {
        "shell": shell,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    subprocess_env = os.environ.copy()
    subprocess_env.setdefault("PYTHONIOENCODING", "utf-8")
    popen_kwargs["env"] = subprocess_env

    if platform.system() == "Windows":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        # Use start_new_session instead of preexec_fn to avoid thread-safety warning
        popen_kwargs["start_new_session"] = True

    try:
        process = subprocess.Popen(cmd, **popen_kwargs)  # nosec B603 - cmd built internally from trusted args

        # Start output reading thread
        output_queue = queue.Queue()
        reader_thread = threading.Thread(target=read_output_thread, args=(process, output_queue), daemon=True)
        reader_thread.start()

        loop_start = time.perf_counter()
        while True:
            # Check timeout FIRST (before any potentially blocking operations)
            if time.perf_counter() - loop_start > timeout:
                print(
                    f"\n{description} timeout reached ({timeout}s), killing process...",
                    flush=True,
                )
                kill_process_tree(process.pid)
                retcode = -42  # Special timeout exit code
                timed_out = True
                break

            if stats is not None and (last_rss_sample is None or time.perf_counter() - last_rss_sample >= 1.0):
                last_rss_sample = time.perf_counter()
                try:
                    stats["peak_rss_bytes"] = max(stats.get("peak_rss_bytes") or 0, process_tree_rss(process.pid))
                except Exception:  # nosec B110 - memory sampling is best effort
                    pass

            # Check if process finished
            if process.poll() is not None:
                retcode = process.returncode
                break

            # Try to get output with short timeout (non-blocking check)
            try:
                line = output_queue.get(timeout=0.1)
                if line is None:  # EOF signal
                    break
                log_output(line)
            except queue.Empty:
                # No output available, loop continues to check timeout
                continue

        if log_file is not None or cell_diagnostics is not None:
            # Let the reader thread consume the output tail (it is lost otherwise when the process exits between polls),
            # bounded because descendants of the process may keep the pipe open
            reader_thread.join(timeout=5)

        # Drain any remaining output from the queue
        while not output_queue.empty():
            try:
                line = output_queue.get_nowait()
                if line:
                    log_output(line)
            except queue.Empty:
                break

        if timed_out:
            output_log.write(f"[validate_notebooks] Timeout reached ({timeout}s), process killed\n")

        # Wait for process to finish if not already done
        if retcode is None:
            process.wait()
            retcode = process.returncode

    except Exception as e:
        print(f"\nError running {description}: {e}", flush=True)
        if stats is not None:
            stats["harness_error"] = f"{type(e).__name__}: {e}"
        try:
            if process and process.poll() is None:
                kill_process_tree(process.pid)
        except Exception as ex:
            print(f"Error during cleanup: {ex}", flush=True)
        retcode = -1

    if cell_diagnostics is not None and retcode:
        try:
            diagnostic = cell_diagnostics.format(retcode, timeout)
            print_subprocess_output(diagnostic)
            output_log.write(diagnostic)
        except Exception as e:
            print(f"WARNING: cannot log notebook cell diagnostics: {type(e).__name__}: {e}", flush=True)
    output_log.close()
    duration = time.perf_counter() - start_time
    return retcode, duration


def run_test(
    notebook_path: Path,
    root,
    timeout=7200,
    keep_artifacts=False,
    report_dir=".",
    log_file=None,
    stats=None,
    log_cell_on_failure=False,
    min_free_disk_gb: Optional[float] = None,
) -> Optional[tuple[str, int, float, str, str]]:
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(notebook_path.parent)
    os.environ["HF_HUB_CACHE"] = str(notebook_path.parent)
    os.environ["TORCH_HOME"] = str(notebook_path.parent)
    os.environ["HF_HOME"] = str(notebook_path.parent)
    os.environ["XDG_CACHE_HOME"] = str(notebook_path.parent / "cache")
    os.environ["PIP_CACHE_DIR"] = str(notebook_path.parent / "pip_cache")
    os.environ["MPLCONFIGDIR"] = str(notebook_path.parent / "mpl_config")
    os.environ["DO_NOT_TRACK"] = "1"
    # Allow NLTK to download data through the configured proxy (SSRF opt-in).
    os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = "1"
    print(f"RUN {os.path.relpath(notebook_path, root)}", flush=True)
    try:
        relative_path = Path(os.path.relpath(notebook_path, root))
    except ValueError:
        # If notebook_path is not relative to root, use the notebook path as-is
        relative_path = notebook_path
    print(f"RUN {relative_path}", flush=True)
    result = None

    if notebook_path.is_dir():
        print(f'Notebook path "{notebook_path}" is a directory, but path to "*.ipynb" file was expected.')
        return result
    if notebook_path.suffix != ".ipynb":
        print(f'Notebook path "{notebook_path}" should have "*.ipynb" extension.')
        return result

    python_executable = Path(sys.executable)

    with cd(notebook_path.parent):
        print_disk_usage("BEFORE", Path("."))
        files_before_test = sorted(Path(".").iterdir())
        named_venv_existed = get_named_notebook_venv_dir(notebook_path).exists()
        paddle_before = get_dir_state(Path.home() / ".paddleocr")
        easyocr_before = get_dir_state(Path.home() / ".EasyOCR")
        tree_before = get_tree_state(Path(".")) if min_free_disk_gb is not None else None

        ov_version_before = get_pip_package_version(
            python_executable,
            "openvino",
            "OpenVINO before notebook execution",
            "OpenVINO is missing",
        )
        get_pip_package_version(
            python_executable,
            "openvino_tokenizers",
            "OpenVINO Tokenizers before notebook execution",
            "OpenVINO Tokenizers is missing",
        )
        get_pip_package_version(
            python_executable,
            "openvino_genai",
            "OpenVINO GenAI before notebook execution",
            "OpenVINO GenAI is missing",
        )
        patched_notebook = Path(f"test_{notebook_path.name}")
        if not patched_notebook.exists():
            print(f'Patched notebook "{patched_notebook}" does not exist.')
            return result

        collect_python_packages(
            python_executable,
            report_dir / (patched_notebook.stem + "_env_before.txt"),
        )
        print(
            f"Python executable for notebook test: {python_executable}",
            flush=True,
        )

        main_command = [
            python_executable,
            "-m",
            "treon",
            "--verbose",
            str(patched_notebook),
        ]
        cell_diagnostics = None
        if log_cell_on_failure:
            try:
                cell_diagnostics = NotebookCellDiagnostics(patched_notebook)
            except Exception as e:
                print(f"WARNING: cannot prepare notebook cell diagnostics: {type(e).__name__}: {e}", flush=True)
        retcode, duration = run_subprocess_with_timeout(
            main_command,
            timeout,
            shell=(platform.system() == "Windows"),  # nosec B604 - shell only on Windows, cmd from internal args
            description=f"Notebook test [{patched_notebook.name}]",
            log_file=log_file,
            stats=stats,
            cell_diagnostics=cell_diagnostics,
        )

        # The notebook installs its requirements into its own virtual environment on top of the validation one
        notebook_python = get_notebook_venv_python(notebook_path)
        if notebook_python.exists():
            print(f"Notebook virtual environment executable: {notebook_python}", flush=True)
            python_executable = notebook_python
        else:
            print(f"Notebook virtual environment was not created at {notebook_python}", flush=True)

        ov_version_after = get_pip_package_version(
            python_executable,
            "openvino",
            "OpenVINO after notebook execution",
            "OpenVINO is missing",
        )
        get_pip_package_version(
            python_executable,
            "openvino_tokenizers",
            "OpenVINO Tokenizers after notebook execution",
            "OpenVINO Tokenizers is missing",
        )
        get_pip_package_version(
            python_executable,
            "openvino_genai",
            "OpenVINO GenAI after notebook execution",
            "OpenVINO GenAI is missing",
        )
        result = (
            str(patched_notebook),
            retcode,
            duration,
            ov_version_before,
            ov_version_after,
        )

        collect_python_packages(
            python_executable,
            report_dir / (patched_notebook.stem + "_env_after.txt"),
        )

        if not keep_artifacts:
            # `.venv` may already hold environments of sibling notebooks, so the top-level comparison below would keep it
            if not named_venv_existed:
                shutil.rmtree(get_named_notebook_venv_dir(notebook_path), ignore_errors=True)
            clean_test_artifacts(files_before_test, sorted(Path(".").iterdir()))
            clean_test_artifacts(paddle_before, get_dir_state(Path.home() / ".paddleocr"))
            clean_test_artifacts(easyocr_before, get_dir_state(Path.home() / ".EasyOCR"))

        if min_free_disk_gb is not None:
            ensure_free_disk_space(Path("."), int(min_free_disk_gb * 2**30), remove_files=not keep_artifacts, files_before=tree_before)

        print_disk_usage("AFTER", Path("."))
        print(
            f"TEST DURATION [{notebook_path.name}]: {duration:.2f} seconds",
            flush=True,
        )

    return result


def write_csv_report(csv_path, test_report, result_queue):
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "status", "full_path", "duration"])
            writer.writeheader()
            writer.writerows(test_report)
        result_queue.put(("success", None))
    except Exception as e:
        result_queue.put(("error", str(e)))


def finalize_status(
    failed_notebooks: list[str],
    timeout_notebooks: list[str],
    test_plan: TestPlan,
    report_dir: Path,
    root: Path,
) -> int:
    return_status = 0

    if failed_notebooks:
        return_status = 1
        print("FAILED: \n{}".format("\n".join(failed_notebooks)), flush=True)

    if timeout_notebooks:
        print("FAILED BY TIMEOUT: \n{}".format("\n".join(timeout_notebooks)), flush=True)

    test_report = []

    for notebook, status in test_plan.items():
        test_status = status["status"] or NotebookStatus.NOT_RUN
        try:
            full_path_str = str(os.path.relpath(status["path"], root))
        except (ValueError, TypeError):
            full_path_str = str(status["path"].absolute())

        test_report.append(
            {
                "name": notebook.as_posix(),
                "status": test_status,
                "full_path": full_path_str,
                "duration": status["duration"],
            }
        )
    print(f"Test report built with {len(test_report)} entries", flush=True)
    csv_path = report_dir / "test_report.csv"
    print(f"Writing test report to: {csv_path.absolute()}", flush=True)
    result_queue = queue.Queue()
    csv_writer_thread = threading.Thread(target=write_csv_report, args=(csv_path, test_report, result_queue), daemon=True)
    csv_writer_thread.start()
    csv_writer_thread.join(timeout=30)

    if csv_writer_thread.is_alive():
        print(f"ERROR: CSV write hung after 30s timeout", flush=True)
        return_status = 1
    else:
        try:
            status, error = result_queue.get_nowait()
            if status == "error":
                print(f"ERROR writing test report: {error}", flush=True)
                return_status = 1
            else:
                print(f"Test report written successfully", flush=True)
        except queue.Empty:
            print(f"ERROR: CSV thread finished but produced no result", flush=True)
            return_status = 1

    return return_status


class cd:
    """Context manager for changing the current working directory"""

    def __init__(self, new_path):
        self.new_path = os.path.expanduser(new_path)

    def __enter__(self):
        self.saved_path = os.getcwd()
        os.chdir(self.new_path)

    def __exit__(self, etype, value, traceback):
        os.chdir(self.saved_path)


def write_single_notebook_report(
    base_version: str,
    notebook_name: str,
    status_code: int,
    duration: float,
    ov_version_before: str,
    ov_version_after: str,
    job_name: str,
    device: str,
    saving_dir: Path,
    notebook_content: str,
) -> Path:
    report_file = saving_dir / notebook_name.replace(".ipynb", ".json")
    report = {
        "version": base_version,
        "notebook_name": notebook_name.replace("test_", ""),
        "status": status_code,
        "duration": duration,
        "ov_version_before": ov_version_before,
        "ov_version_after": ov_version_after,
        "job_name": job_name,
        "device_used": device,
        "notebook_content": notebook_content,
    }
    with report_file.open("w") as f:
        json.dump(report, f)
    return report_file


def dashboard_call(fn, *args, **kwargs):
    """Run a nightly dashboard fragment operation; failures only print a warning and never affect testing."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print(f"WARNING: nightly dashboard fragment operation '{getattr(fn, '__name__', fn)}' failed: {type(e).__name__}: {e}", flush=True)
        return None


def dashboard_timestamp() -> str:
    from nightly_report.fragment import utc_now_iso

    return utc_now_iso()


def create_fragment_writer(args, base_version: str, test_plan: TestPlan) -> "FragmentWriter":
    from nightly_report.constants import Status
    from nightly_report.fragment import FragmentWriter

    job = {
        "run_id": args.run_id,
        "run_attempt": args.run_attempt,
        "job_id": args.job_id,
        "batch": args.batch,
        "device": args.device_tag or args.device or "unknown",
        "test_device": args.device,
        "os": args.os or "unknown",
        "python": args.python or "unknown",
        "python_full_version": platform.python_version(),
        "platform": platform.platform(),
        "runner_name": args.runner_name,
        "runner_label": args.runner_label,
        "container_image": args.container_image,
        "timeout_s": args.timeout,
        "separate_venv": False,
        "openvino_base_version": base_version,  # "missing" markers are stored as null by the writer
    }
    # Notebooks of this job's testing list (incl. skipped by skip config / ignore list), in execution order
    planned = [notebook.as_posix() for notebook, report in test_plan.items() if report["status"] != NotebookStatus.SKIPPED or report.get("skip_reason")]
    writer = FragmentWriter(Path(args.dashboard_dir).absolute(), job, planned)
    skip_sources = get_ignore_list_sources(args.ignore_list, Path(args.notebooks_dir))
    for notebook, report in test_plan.items():
        if report["status"] == NotebookStatus.SKIPPED and report.get("skip_reason"):
            skip_source = skip_sources.get(notebook.as_posix()) if report["skip_reason"] == IGNORE_LIST else None
            writer.add_result(notebook.as_posix(), Status.SKIPPED, skip_reason=report["skip_reason"], skip_source=skip_source)
    return writer


def prepare_notebook_log(writer: "FragmentWriter", notebook: Path) -> Path:
    log_file = writer.log_path(notebook.as_posix())
    # Remove a stale log of a previous run into the same dashboard directory (the output is appended)
    log_file.unlink(missing_ok=True)
    return log_file


def record_fragment_result(
    writer: "FragmentWriter",
    notebook: Path,
    notebook_path: Path,
    test_result,
    run_error: Optional[Exception],
    stats: dict,
    reports_dir: Path,
    started_at: Optional[str],
    finished_at: Optional[str],
):
    from nightly_report.constants import Status

    status_code = duration = ov_version_before = ov_version_after = None
    error_hint = None
    if run_error is not None:
        status = Status.ERROR
        error_hint = f"{type(run_error).__name__}: {run_error}"
    elif not test_result:
        status = Status.ERROR
        error_hint = "Patched notebook not found or invalid notebook path"
    else:
        _, status_code, duration, ov_version_before, ov_version_after = test_result
        if stats.get("harness_error"):
            status = Status.ERROR
            error_hint = stats["harness_error"]
        elif status_code == -42:
            status = Status.TIMEOUT
        elif status_code:
            status = Status.FAILED
        else:
            status = Status.PASSED
    writer.add_result(
        notebook.as_posix(),
        status,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration,
        return_code=status_code,
        peak_rss_bytes=stats.get("peak_rss_bytes"),
        openvino_before=ov_version_before,
        openvino_after=ov_version_after,
        # Written by collect_python_packages() in run_test()
        env_freeze_file=reports_dir / f"test_{Path(notebook_path).stem}_env_after.txt",
        error_hint=error_hint,
    )


def main():
    failed_notebooks = []
    timeout_notebooks = []
    args = parse_arguments()
    reports_dir = Path(args.report_dir).absolute()
    reports_dir.mkdir(exist_ok=True, parents=True)
    notebooks_moving_dir = args.move_notebooks_dir
    root = ROOT

    if notebooks_moving_dir is not None:
        notebooks_dir = Path(notebooks_moving_dir).absolute()
        move_notebooks(notebooks_moving_dir)
    else:
        notebooks_dir = Path(args.notebooks_dir).absolute()

    root = notebooks_dir.parent

    keep_artifacts = False
    if args.keep_artifacts:
        keep_artifacts = True

    base_version = get_base_openvino_version()

    validation_config = ValidationConfig(os=args.os, python=args.python, device=args.device)

    test_plan = prepare_test_plan(
        validation_config,
        args.test_list,
        args.ignore_config,
        args.ignore_list,
        notebooks_dir,
    )

    fragment_writer = dashboard_call(create_fragment_writer, args, base_version, test_plan) if args.dashboard_dir else None

    for notebook, report in test_plan.items():
        if report["status"] == NotebookStatus.SKIPPED:
            continue
        log_file = dashboard_call(prepare_notebook_log, fragment_writer, notebook) if fragment_writer else None
        stats = {} if fragment_writer else None
        started_at = dashboard_call(dashboard_timestamp) if fragment_writer else None
        run_error = None
        try:
            print("Testing notebook:", str(report["path"]), flush=True)
            test_result = run_test(
                report["path"],
                root,
                args.timeout,
                keep_artifacts,
                reports_dir.absolute(),
                log_file=log_file,
                stats=stats,
                log_cell_on_failure=args.log_cell_on_failure,
                min_free_disk_gb=args.min_free_disk_gb,
            )
        except Exception as e:
            run_error = e
            print(f"Error during testing notebook {str(notebook)}: {e}")
            print(traceback.format_exc(), flush=True)
            test_result = [f"test_{report['path'].name}", -1, 0.0, "N/A", "N/A"]
        if fragment_writer:
            dashboard_call(
                record_fragment_result,
                fragment_writer,
                notebook,
                report["path"],
                test_result,
                run_error,
                stats,
                reports_dir,
                started_at,
                dashboard_call(dashboard_timestamp),
            )
        timing = 0
        if not test_result:
            print(f'Testing notebooks "{str(notebook)}" is not found.')
            report["status"] = NotebookStatus.EMPTY
            report["duration"] = timing
        else:
            (
                patched_notebook,
                status_code,
                duration,
                ov_version_before,
                ov_version_after,
            ) = test_result
            if status_code:
                if status_code == -42:
                    status = NotebookStatus.TIMEOUT
                    timeout_notebooks.append(patched_notebook)
                else:
                    status = NotebookStatus.FAILED
                    failed_notebooks.append(patched_notebook)
                report["status"] = status
            else:
                report["status"] = NotebookStatus.SUCCESS if not report["status"] in [NotebookStatus.TIMEOUT, NotebookStatus.FAILED] else report["status"]

            timing += duration
            report["duration"] = timing
            if args.collect_reports:
                job_name = args.job_name or "Unknown"
                device = args.device or "Unknown"
                print(
                    f'Notebook directory content: {list(report["path"].parent.iterdir())}',
                    flush=True,
                )
                notebook_content = json.loads(report["path"].parent.joinpath(f'test_{report["path"].name}').read_text(encoding="utf-8"))
                report_path = write_single_notebook_report(
                    base_version,
                    patched_notebook,
                    status_code,
                    duration,
                    ov_version_before,
                    ov_version_after,
                    job_name,
                    device,
                    reports_dir,
                    notebook_content=notebook_content,
                )
                if args.upload_to_db:
                    cmd = [sys.executable, args.upload_to_db, report_path]
                    retcode, duration = run_subprocess_with_timeout(
                        cmd,
                        timeout=15,
                        shell=(platform.system() == "Windows"),  # nosec B604 - shell only on Windows, cmd from internal args
                        description=f"Upload notebook report to DB [{patched_notebook}]",
                    )
                    if retcode != 0:
                        print(
                            f"Database upload failed with exit code {retcode}, duration: {duration:.2f} seconds",
                            flush=True,
                        )
                    else:
                        print(
                            f"Database upload succeeded, duration: {duration:.2f} seconds",
                            flush=True,
                        )

            if args.early_stop:
                break

    if fragment_writer:
        dashboard_call(fragment_writer.finish)

    exit_status = finalize_status(failed_notebooks, timeout_notebooks, test_plan, reports_dir, root)
    return exit_status


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

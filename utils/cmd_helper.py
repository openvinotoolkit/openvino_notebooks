import logging
import subprocess  # nosec - disable B404:import-subprocess check
import sys
import os
from pathlib import Path, PureWindowsPath
import platform


def clone_repo(repo_url: str, revision: str = None, add_to_sys_path: bool = True) -> Path:
    """Clone a repository if needed and check out the requested revision, including in an existing checkout."""
    repo_path = Path(PureWindowsPath(repo_url).name.replace(".git", ""))

    if not repo_path.exists():
        try:
            subprocess.run(
                ["git", "clone", repo_url], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )  # nosec B603 B607 - hardcoded git command
        except FileNotFoundError:
            print("Failed to clone the repository: git was not found. Please install git and make sure it is available in PATH.")
            raise
        except subprocess.CalledProcessError as exc:
            print(f"Failed to clone the repository: {exc.stderr}")
            raise

    if revision:
        subprocess.run(["git", "checkout", revision], cwd=str(repo_path), check=True)  # nosec B603 B607 - hardcoded git command
    if add_to_sys_path and str(repo_path.resolve()) not in sys.path:
        sys.path.insert(0, str(repo_path.resolve()))

    return repo_path


def optimum_cli(model_id, output_dir, show_command=True, additional_args: dict[str, str] = None, debug_logs=False):
    export_command = ["optimum-cli", "export", "openvino", "--model", str(model_id), str(output_dir)]
    if additional_args is not None:
        for arg, value in additional_args.items():
            export_command.append(f"--{arg}")
            if value:
                export_command.append(str(value))

    if show_command:
        from IPython.display import Markdown, display

        display(Markdown("**Export command:**"))
        display(Markdown(f"`{' '.join(export_command)}`"))

    transofrmers_loglevel = None
    if debug_logs:
        transofrmers_loglevel = os.environ.pop("TRANSFORMERS_VERBOSITY", None)
        os.environ["TRANSFORMERS_VERBOSITY"] = "debug"

    try:
        subprocess.run(export_command, shell=(platform.system() == "Windows"), check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        logger = logging.getLogger()
        logger.error(f"Command failed with exit code {exc.returncode}")

        if exc.stdout:
            logger.error(f"STDOUT:\n{exc.stdout.decode(errors='replace')}")

        if exc.stderr:
            logger.error(f"STDERR:\n{exc.stderr.decode(errors='replace')}")

        if transofrmers_loglevel is not None:
            os.environ["TRANSFORMERS_VERBOSITY"] = transofrmers_loglevel
        raise exc
    finally:
        if transofrmers_loglevel is not None:
            os.environ["TRANSFORMERS_VERBOSITY"] = transofrmers_loglevel

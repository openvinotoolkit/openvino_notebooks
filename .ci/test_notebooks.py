import ast
import re
import os

# The CI test runs the local patcher with an argument list and no shell.
import subprocess  # nosec B404
import sys
from textwrap import dedent

import nbformat
import requests
from pathlib import Path
import pytest
from scarf_pixel import check_scarf_tag
from patch_notebooks import remove_ov_install

import toml
from pip._internal.req import parse_requirements


def get_parsed_requirements(requirements_file: str) -> set:
    """
    Returns a set of requirements that are defined in `requirements_file`,
    without versions
    """
    requirements_set = set()
    ignore_list = [
        "paddlenlp",
        "paddle2onnx",
        "paddlepaddle",
    ]  # temporary ignore paddle
    parsed_requirements = parse_requirements(requirements_file, session=False)
    separators = ("=", "<", ">", "[")
    for req in parsed_requirements:
        requirement = req.requirement
        # requirements for Windows or macOS only
        if ";" in requirement and "linux" not in requirement:
            continue
        if requirement.startswith("git+"):
            requirement = requirement.split("#egg=")[-1]
        for separator in separators:
            requirement = requirement.replace(separator, "|")
        reqname = requirement.split("|")[0]
        if reqname not in ignore_list:
            requirements_set.add(reqname)

    return requirements_set


def test_readme():
    """
    Test that all notebooks have a README file and README file includes Scarg Pixel tag
    """
    for item in Path("notebooks").iterdir():
        if item.is_dir():
            assert "README.md" in [filename.name for filename in item.iterdir()], f"README not found in {item}"
            readme_path = item / "README.md"
            assert check_scarf_tag(
                readme_path
            ), f"README file at path '{str(readme_path)}' does not contain Scarf Pixel tag.\nYou can generate Scarf Pixel tag with the following command:\n    python .ci/scarf_pixel.py -s <PATH>"


def test_requirements_docker():
    """
    Test that requirements.txt is a subset of Docker requirements in Pipfile
    This test does not check requirements versions, it only verifies existence
    """
    with open(".docker/Pipfile") as f:
        pipfile_contents = toml.load(f)
        docker_requirements = set(list(pipfile_contents["packages"].keys()))

    pip_requirements = get_parsed_requirements("requirements.txt")
    assert pip_requirements.issubset(docker_requirements), f"Docker Pipfile misses: {pip_requirements.difference(docker_requirements)}"


def test_requirements_binder():
    """
    Test that requirements.txt is a subset of Binder requirements
    This test does not check requirements versions, it only verifies existence
    """
    pip_requirements = get_parsed_requirements("requirements.txt")
    binder_requirements = get_parsed_requirements(".binder/requirements.txt")
    assert pip_requirements.issubset(binder_requirements), f"Binder requirements misses: {pip_requirements.difference(binder_requirements)}"


def test_skip_ov_install_removes_openvino_only_helper_call():
    cell = {"source": dedent("""\
            pip_install("-q", "nncf")
            pip_install(
                "-qU",
                "--pre",
                "openvino",
                "openvino-tokenizers",
                "openvino-genai",
                "--extra-index-url",
                "https://storage.openvinotoolkit.org/simple/wheels/nightly",
            )
            """)}

    remove_ov_install(cell)

    assert ast.dump(ast.parse(cell["source"])) == ast.dump(ast.parse('pip_install("-q", "nncf")'))


@pytest.mark.parametrize("core", ['"openvino"', "'openvino'", '"openvino[extras]>=2026.0"'])
def test_skip_ov_install_keeps_other_requirements(core):
    cell = {
        "source": "%pip uninstall -y optimum openvino\n"
        '%pip install -qU --pre "openvino-genai" '
        f'{core} "openvino-tokenizers" "nncf" "optimum-intel[openvino]"\n'
        'import openvino as ov\npackage_label = "openvino"'
    }

    remove_ov_install(cell)

    assert [line for line in cell["source"].splitlines() if not line.startswith("#")] == [
        "%pip uninstall -y optimum",
        '%pip install -qU --pre "nncf" "optimum-intel[openvino]"',
        "import openvino as ov",
        'package_label = "openvino"',
    ]


def test_patch_notebooks_keeps_unicode_with_cp1252_stdout(tmp_path):
    source = 'print("\u65e7")'
    target = 'print("\u65b0")'
    cell = nbformat.v4.new_code_cell(source, metadata={"test_replace": {source: target}})
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), tmp_path / "example.ipynb")

    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().with_name("patch_notebooks.py")), ".", "-td", "cpu"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        check=True,
        capture_output=True,
        encoding="cp1252",
    )

    assert "Processed example.ipynb:" in result.stdout
    patched = nbformat.read(tmp_path / "test_example.ipynb", as_version=4)
    assert patched.cells[0].source == "# Modified for testing\n" + target


@pytest.mark.skip(reason="URL existence is tested in docker_treon")
def test_urls_exist():
    """
    Test that urls that may be cached still exist on the server
    """
    urls = [
        "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
        "https://github.com/onnx/models/raw/main/vision/style_transfer/fast_neural_style/model/pointilism-9.onnx",
        "https://storage.openvinotoolkit.org/data/test_data/openvino_notebooks/kits19/case_00030.zip",
    ]
    headers = {"User-Agent": "Mozilla/5.0"}
    for url in urls:
        response = requests.get(url=url, headers=headers, timeout=30)
        if not response.status_code == 200:
            print(f"Downloading {url} failed")
            raise


NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
PY_WRITE_RE = re.compile(r"""(?:\bopen\(\s*[^,()]+|\.open\(\s*)\s*,?\s*["']w["']\s*(?:,[^()]*)?\)""")


def downloaded_py_writes():
    """Yield (notebook, cell index, line) for notebook lines that save a downloaded .py file."""
    for nb_path in sorted(NOTEBOOKS_DIR.glob("**/*.ipynb")):
        if ".ipynb_checkpoints" in nb_path.parts:
            continue
        notebook = nbformat.read(nb_path, as_version=4)
        for cell_idx, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            lines = cell.source.splitlines()
            for line_idx, line in enumerate(lines):
                if line.lstrip().startswith("#") or not PY_WRITE_RE.search(line):
                    continue
                previous = "\n".join(lines[max(0, line_idx - 6) : line_idx])
                if "openvinotoolkit/openvino_notebooks" in previous or ("huggingface.co" in previous and ".py" in previous):
                    yield nb_path.relative_to(NOTEBOOKS_DIR.parent), cell_idx, line.strip()


def test_downloaded_py_files_are_written_as_utf8():
    writes = list(downloaded_py_writes())
    assert writes, "no downloaded .py file writes found, the scan is probably broken"
    unencoded = [f"{nb}: cell {idx}: {line}" for nb, idx, line in writes if "encoding" not in line]
    assert not unencoded, 'Downloaded .py files must be written with encoding="utf-8":\n' + "\n".join(unencoded)


def test_downloaded_helper_write_works_with_cp1252_default(tmp_path, monkeypatch):
    notebook = nbformat.read(NOTEBOOKS_DIR / "llm-chatbot" / "llm-chatbot.ipynb", as_version=4)
    write_lines = [
        line.strip()
        for cell in notebook.cells
        if cell.cell_type == "code"
        for line in cell.source.splitlines()
        if line.strip().startswith('open("gradio_helper.py", "w"')
    ]
    assert len(write_lines) == 1
    helper_text = (NOTEBOOKS_DIR / "llm-chatbot" / "gradio_helper.py").read_text(encoding="utf-8")

    real_open = open

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        # behave like open() on Windows with the default cp1252 locale
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.open", cp1252_open)
    exec(write_lines[0], {"open": cp1252_open, "r": type("Response", (), {"text": helper_text})()})

    saved = tmp_path / "gradio_helper.py"
    assert saved.stat().st_size > 0
    assert saved.read_text(encoding="utf-8") == helper_text

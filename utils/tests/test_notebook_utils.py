import ast
import base64
import gzip
import hashlib
import importlib
import json
import subprocess
import sys
import urllib.error
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from utils import notebook_utils
from utils.notebook_utils import download_file, download_ir_model, setup_notebook_venv

BOOTSTRAP_NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/hello-world/hello-world.ipynb"
COMPATIBLE_UTILS = b"SETUP_CALLS = 0\ndef setup_notebook_venv(*args, **kwargs):\n    global SETUP_CALLS\n    SETUP_CALLS += 1\n"
CMD_HELPER = b"CMD_HELPER = True\n"
HELPER_URL = "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/latest/utils/"


def bootstrap_source(helper_files):
    notebook = json.loads(BOOTSTRAP_NOTEBOOK.read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    return source.replace('helper_files = ["notebook_utils.py"]', f"helper_files = {helper_files!r}".replace("'", '"'))


def run_bootstrap(source):
    exec(compile(source, str(BOOTSTRAP_NOTEBOOK), "exec"), {})


@pytest.fixture
def notebook_bootstrap(tmp_path, monkeypatch):
    """Notebook folder at `<tmp>/notebooks/demo`, with `urlopen` serving the helpers from `served`."""
    notebook_dir = tmp_path / "notebooks" / "demo"
    notebook_dir.mkdir(parents=True)
    monkeypatch.chdir(notebook_dir)
    monkeypatch.syspath_prepend(str(notebook_dir))
    monkeypatch.delitem(sys.modules, "notebook_utils", raising=False)
    importlib.invalidate_caches()
    served = {"notebook_utils.py": COMPATIBLE_UTILS, "cmd_helper.py": CMD_HELPER}

    def urlopen(url, timeout):
        assert url.startswith(HELPER_URL) and timeout == 10
        response = MagicMock()
        response.__enter__.return_value.read.return_value = served[url[len(HELPER_URL) :]]
        return response

    with patch("urllib.request.urlopen", side_effect=urlopen) as download:
        yield SimpleNamespace(source=bootstrap_source(["notebook_utils.py", "cmd_helper.py"]), download=download, repo_utils=tmp_path / "utils")
    sys.modules.pop("notebook_utils", None)


def test_notebook_bootstrap_downloads_missing_helpers(notebook_bootstrap):
    run_bootstrap(notebook_bootstrap.source)

    assert Path("notebook_utils.py").read_bytes() == COMPATIBLE_UTILS
    assert Path("cmd_helper.py").read_bytes() == CMD_HELPER
    assert sys.modules["notebook_utils"].SETUP_CALLS == 1
    assert [c.args[0] for c in notebook_bootstrap.download.call_args_list] == [HELPER_URL + "notebook_utils.py", HELPER_URL + "cmd_helper.py"]


def test_notebook_bootstrap_overwrites_downloaded_helpers(notebook_bootstrap):
    Path("notebook_utils.py").write_text("OLD_UTILS = True\n", encoding="utf-8")
    Path("cmd_helper.py").write_text("OLD_HELPER = True\n", encoding="utf-8")

    run_bootstrap(notebook_bootstrap.source)

    assert Path("notebook_utils.py").read_bytes() == COMPATIBLE_UTILS
    assert Path("cmd_helper.py").read_bytes() == CMD_HELPER
    assert sys.modules["notebook_utils"].SETUP_CALLS == 1


def test_notebook_bootstrap_copies_helpers_from_repository(notebook_bootstrap):
    repo_utils = notebook_bootstrap.repo_utils
    repo_utils.mkdir()
    (repo_utils / "notebook_utils.py").write_bytes(COMPATIBLE_UTILS)
    (repo_utils / "cmd_helper.py").write_bytes(b"REPO_HELPER = True\n")
    Path("cmd_helper.py").write_text("OLD_HELPER = True\n", encoding="utf-8")

    run_bootstrap(notebook_bootstrap.source)

    notebook_bootstrap.download.assert_not_called()
    assert Path("notebook_utils.py").read_bytes() == COMPATIBLE_UTILS
    assert Path("cmd_helper.py").read_bytes() == b"REPO_HELPER = True\n"
    assert sys.modules["notebook_utils"].SETUP_CALLS == 1


def test_notebook_bootstrap_requires_listed_helpers_in_repository(notebook_bootstrap):
    notebook_bootstrap.repo_utils.mkdir()
    (notebook_bootstrap.repo_utils / "notebook_utils.py").write_bytes(COMPATIBLE_UTILS)

    with pytest.raises(FileNotFoundError):
        run_bootstrap(notebook_bootstrap.source)

    notebook_bootstrap.download.assert_not_called()
    assert not Path("notebook_utils.py").exists()


DOWNLOAD_ERRORS = [
    urllib.error.URLError("offline"),
    urllib.error.HTTPError("https://example.com", 404, "Not Found", {}, None),
    TimeoutError("timed out"),
]


@pytest.mark.parametrize("error", DOWNLOAD_ERRORS)
@pytest.mark.parametrize("fails_on", ["open", "read"])
def test_notebook_bootstrap_keeps_existing_helpers_when_download_fails(notebook_bootstrap, capsys, error, fails_on):
    Path("notebook_utils.py").write_bytes(COMPATIBLE_UTILS)
    Path("cmd_helper.py").write_bytes(b"OLD_HELPER = True\n")
    if fails_on == "open":
        notebook_bootstrap.download.side_effect = error
    else:
        notebook_bootstrap.download.side_effect = None
        notebook_bootstrap.download.return_value.__enter__.return_value.read.side_effect = error

    run_bootstrap(notebook_bootstrap.source)

    assert Path("notebook_utils.py").read_bytes() == COMPATIBLE_UTILS
    assert Path("cmd_helper.py").read_bytes() == b"OLD_HELPER = True\n"
    assert sys.modules["notebook_utils"].SETUP_CALLS == 1
    assert "Could not update helper files, using the existing copies" in capsys.readouterr().out


@pytest.mark.parametrize("missing_helper", [None, "notebook_utils.py", "cmd_helper.py"])
@pytest.mark.parametrize("fails_on", ["open", "read"])
def test_notebook_bootstrap_does_not_write_helpers_after_partial_fetch(notebook_bootstrap, missing_helper, fails_on):
    original_utils = COMPATIBLE_UTILS + b"ORIGINAL = True\n"
    originals = {"notebook_utils.py": original_utils, "cmd_helper.py": b"ORIGINAL_HELPER = True\n"}
    for name, content in originals.items():
        if name != missing_helper:
            Path(name).write_bytes(content)
    first_response = MagicMock()
    first_response.__enter__.return_value.read.return_value = COMPATIBLE_UTILS
    error = TimeoutError("second helper failed")
    if fails_on == "open":
        notebook_bootstrap.download.side_effect = [first_response, error]
    else:
        second_response = MagicMock()
        second_response.__enter__.return_value.read.side_effect = error
        notebook_bootstrap.download.side_effect = [first_response, second_response]

    if missing_helper:
        with pytest.raises(TimeoutError, match="second helper failed"):
            run_bootstrap(notebook_bootstrap.source)
    else:
        run_bootstrap(notebook_bootstrap.source)

    for name, content in originals.items():
        if name == missing_helper:
            assert not Path(name).exists()
        else:
            assert Path(name).read_bytes() == content


@pytest.mark.parametrize("error", DOWNLOAD_ERRORS)
def test_notebook_bootstrap_propagates_download_failure_without_copy(notebook_bootstrap, error):
    notebook_bootstrap.download.side_effect = error

    with pytest.raises(type(error)):
        run_bootstrap(notebook_bootstrap.source)

    assert list(Path.cwd().iterdir()) == []


def test_notebook_bootstrap_is_consistent_across_notebooks():
    root = BOOTSTRAP_NOTEBOOK.parents[2]
    reference = json.loads(BOOTSTRAP_NOTEBOOK.read_text(encoding="utf-8"))
    reference_cell = next(cell for cell in reference["cells"] if cell["cell_type"] == "code")
    _, reference_nodes = bootstrap_nodes("".join(reference_cell["source"]))
    for path in (root / "notebooks").glob("*/*.ipynb"):
        if path.name.startswith("test_"):
            continue
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next((cell for cell in notebook["cells"] if cell["cell_type"] == "code"), None)
        if cell is None:
            continue
        helper_files, nodes = bootstrap_nodes("".join(cell["source"]))
        assert nodes == reference_nodes, path
        assert helper_files[0] == "notebook_utils.py" and len(set(helper_files)) == len(helper_files), path
        assert all((root / "utils" / name).is_file() for name in helper_files), path


def bootstrap_nodes(source):
    """Return the `helper_files` list and the dumped statements that follow it up to the `notebook_utils` import."""
    nodes = ast.parse(source).body
    start = next(
        i for i, node in enumerate(nodes) if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "helper_files" for t in node.targets)
    )
    end = next(i for i, node in enumerate(nodes) if isinstance(node, ast.ImportFrom) and node.module == "notebook_utils")
    return ast.literal_eval(nodes[start].value), [ast.dump(node) for node in nodes[start + 1 : end + 1]]


def test_contributing_bootstrap_matches_notebook():
    root = BOOTSTRAP_NOTEBOOK.parents[2]
    guide = (root / "CONTRIBUTING.md").read_text(encoding="utf-8")
    example = guide.split("```python\nimport urllib.request\n", 1)[1].split("```", 1)[0]
    notebook = json.loads(BOOTSTRAP_NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")["source"])
    assert ast.dump(ast.parse("import urllib.request\n" + example)) == ast.dump(ast.parse(source))


@pytest.mark.parametrize("notebook_name", ["notebook", "notebook.py", "nested/notebook.ipynb"])
def test_setup_notebook_venv_rejects_invalid_notebook_name(notebook_name, tmp_path):
    with pytest.raises(ValueError, match="ending in .ipynb"):
        setup_notebook_venv(notebook_name, venv_root=tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path limit")
@pytest.mark.parametrize("command", [["-m", "pip"], ["pip.exe"]], ids=["python -m pip", "pip.exe"])
def test_venv_pip_installs_files_beyond_windows_path_limit(tmp_path, command):
    files = {
        "deep_package/" + "a" * 80 + "/" + "b" * 80 + "/file.txt": "content",
        "deep_package-1.dist-info/METADATA": "Metadata-Version: 2.1\nName: deep-package\nVersion: 1\n",
        "deep_package-1.dist-info/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "deep_package-1.dist-info/entry_points.txt": "[console_scripts]\ndeep-command = deep_package:main\n",
    }
    wheel = tmp_path / "deep_package-1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("deep_package-1.dist-info/RECORD", "".join(f"{name},,\n" for name in files))
    # `setup_notebook_venv()` changes the running interpreter, so call it in another one
    setup = "from utils import notebook_utils as n; n._windows_long_paths_enabled = lambda: False; n.setup_notebook_venv(venv_root=r'{}')"
    venv_dir = tmp_path / ".venv"
    subprocess.run([sys.executable, "-c", setup.format(venv_dir)], cwd=Path(__file__).resolve().parents[2], check=True, timeout=300)
    scripts = venv_dir / "Scripts"
    pip = [str(scripts / "python.exe"), "-m", "pip"] if command[0] == "-m" else [str(scripts / command[0])]

    subprocess.run([*pip, "install", "--no-index", str(wheel)], check=True, timeout=300)

    installed = Path("\\\\?\\" + str(venv_dir), "Lib", "site-packages", *next(iter(files)).split("/"))
    assert len(str(installed)) > 259
    assert installed.read_text() == "content"
    # The path prefix must not leak into the installed commands
    assert b"\\\\?\\" not in (scripts / "deep-command.exe").read_bytes()

    # An environment of another Python installation is replaced, including its files beyond the path limit
    recreate = "import sys; sys.base_prefix = 'other'; " + setup.format(venv_dir)
    subprocess.run([sys.executable, "-c", recreate], cwd=Path(__file__).resolve().parents[2], check=True, timeout=300)
    assert not installed.exists()


def test_add_venv_dll_directory_registers_library_bin_once(monkeypatch, tmp_path):
    monkeypatch.setattr(notebook_utils, "_venv_dll_directories", {})
    add_dll_directory = MagicMock()
    monkeypatch.setattr("os.add_dll_directory", add_dll_directory, raising=False)
    dll_dir = tmp_path / "Library" / "bin"

    assert notebook_utils._add_venv_dll_directory(tmp_path) == str(dll_dir)
    assert notebook_utils._add_venv_dll_directory(tmp_path) == str(dll_dir)

    assert dll_dir.is_dir()
    add_dll_directory.assert_called_once_with(str(dll_dir))
    assert notebook_utils._venv_dll_directories == {str(dll_dir): add_dll_directory.return_value}


def test_load_venv_pth_files_skips_non_install_cells(monkeypatch, tmp_path):
    monkeypatch.setattr(notebook_utils, "_venv_site_dirs", [str(tmp_path)])
    monkeypatch.setattr(notebook_utils, "_processed_pth_files", set())
    result = SimpleNamespace(info=SimpleNamespace(raw_cell="x = 1"))

    with patch("pathlib.Path.glob", side_effect=AssertionError("unexpected .pth scan")):
        notebook_utils._load_venv_pth_files(result)


@pytest.mark.parametrize(
    "cell",
    ["%pip install package", "!pip install package", "!python -m pip install package", "pip_helper.pip_install('package')"],
)
def test_load_venv_pth_files_scans_install_cells(monkeypatch, tmp_path, cell):
    (tmp_path / "editable.pth").write_text("/editable/source\n", encoding="utf-8")
    monkeypatch.setattr(notebook_utils, "_venv_site_dirs", [str(tmp_path)])
    monkeypatch.setattr(notebook_utils, "_parent_site_dirs", [])
    monkeypatch.setattr(notebook_utils, "_processed_pth_files", set())
    result = SimpleNamespace(info=SimpleNamespace(raw_cell=cell))

    with patch("site.addpackage") as addpackage:
        notebook_utils._load_venv_pth_files(result)

    addpackage.assert_called_once_with(str(tmp_path), "editable.pth", None)


@pytest.mark.parametrize("venv_packages", [["openvino_genai"], ["openvino_genai", "openvino"], ["openvino_tokenizers"]])
def test_install_venv_openvino_completes_split_genai_installation(monkeypatch, tmp_path, venv_packages):
    for package in venv_packages:
        (tmp_path / package).mkdir()
    monkeypatch.setattr(notebook_utils, "_venv_site_dirs", [str(tmp_path)])
    monkeypatch.setattr(sys, "executable", "/venv/bin/python")
    result = SimpleNamespace(info=SimpleNamespace(raw_cell='%pip install "openvino-genai>=2026.5"'))

    with patch("importlib.metadata.version", return_value="2026.5.1"), patch("subprocess.run") as run:
        notebook_utils._install_venv_openvino(result)

    if venv_packages == ["openvino_genai"]:
        run.assert_called_once_with(["/venv/bin/python", "-m", "pip", "install", "-q", "--no-deps", "--ignore-installed", "openvino==2026.5.1"], check=True)
    else:
        run.assert_not_called()


def test_install_venv_openvino_skips_non_install_cells(monkeypatch, tmp_path):
    (tmp_path / "openvino_genai").mkdir()
    monkeypatch.setattr(notebook_utils, "_venv_site_dirs", [str(tmp_path)])
    result = SimpleNamespace(info=SimpleNamespace(raw_cell="import openvino_genai"))

    with patch("subprocess.run") as run:
        notebook_utils._install_venv_openvino(result)

    run.assert_not_called()


def test_download_file_accepts_gzip_response(tmp_path):
    content = b"model data" * 100
    response = MagicMock()
    response.headers = {
        "Content-Encoding": "gzip",
        "Content-Length": str(len(gzip.compress(content))),
    }
    response.iter_content.return_value = iter([content])

    with patch("requests.get", return_value=response), patch("tqdm.notebook.tqdm_notebook"):
        path = download_file("https://example.com/model.bin", directory=tmp_path, show_progress=False)

    assert path.read_bytes() == content
    assert not (tmp_path / "model.bin.part").exists()


@pytest.fixture
def notebook_example_response(monkeypatch):
    content = b"example PNG data"
    url = "https://example.com/notebook.ipynb"
    monkeypatch.setitem(notebook_utils._NOTEBOOK_EXAMPLE_IMAGES, "test_image", (url, hashlib.sha256(content).hexdigest()))
    response = MagicMock()
    response.__enter__.return_value = response
    response.json.return_value = {
        "cells": [
            {"outputs": [{"data": {"image/png": base64.b64encode(b"unrelated").decode()}}]},
            {"outputs": [{"data": {"image/png": [base64.b64encode(content).decode()]}}]},
        ]
    }
    return content, url, response


def test_read_notebook_example_image_finds_verified_output(notebook_example_response):
    content, url, response = notebook_example_response
    with patch("requests.get", return_value=response) as get:
        assert notebook_utils.read_notebook_example_image("test_image") == content
    get.assert_called_once_with(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status.assert_called_once()


@pytest.fixture
def notebook_example_crop_response(monkeypatch):
    from PIL import Image

    source = Image.new("RGBA", (4, 3))
    for y in range(source.height):
        for x in range(source.width):
            source.putpixel((x, y), (x * 40, y * 60, (x + y) * 25, x * 64))
    with BytesIO() as buffer:
        source.save(buffer, format="PNG")
        content = buffer.getvalue()
    url = "https://example.com/notebook-with-figure.ipynb"
    monkeypatch.setitem(notebook_utils._NOTEBOOK_EXAMPLE_IMAGES, "test_crop", (url, hashlib.sha256(content).hexdigest()))
    monkeypatch.setitem(notebook_utils._NOTEBOOK_EXAMPLE_IMAGE_CROPS, "test_crop", (1, 0, 3, 2))
    response = MagicMock()
    response.__enter__.return_value = response
    response.json.return_value = {"cells": [{"outputs": [{"data": {"image/png": base64.b64encode(content).decode()}}]}]}
    return source, url, response


def test_download_notebook_example_image_crops_verified_output_and_reuses_file(tmp_path, notebook_example_crop_response):
    from PIL import Image

    source, _, response = notebook_example_crop_response
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response) as get:
        result = notebook_utils.download_notebook_example_image("test_crop", target)
        assert notebook_utils.download_notebook_example_image("test_crop", target) == result
    with Image.open(result) as cropped:
        assert cropped.mode == "RGB"
        assert cropped.size == (2, 2)
        assert cropped.tobytes() == source.convert("RGB").crop((1, 0, 3, 2)).tobytes()
    assert get.call_count == 1
    assert not list(target.parent.glob(f".{target.name}.*.part"))


@pytest.mark.parametrize("crop", [(-1, 0, 2, 2), (0, 0, 5, 2), (0, 0, 2, 4), (2, 0, 1, 1), (0, 1, 1, 1)])
def test_notebook_example_image_rejects_invalid_crop(tmp_path, monkeypatch, notebook_example_crop_response, crop):
    _, _, response = notebook_example_crop_response
    monkeypatch.setitem(notebook_utils._NOTEBOOK_EXAMPLE_IMAGE_CROPS, "test_crop", crop)
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response), pytest.raises(ValueError, match="Invalid crop"):
        notebook_utils.download_notebook_example_image("test_crop", target)
    assert not target.exists()


def test_notebook_example_image_crop_requires_verified_source(tmp_path, monkeypatch, notebook_example_crop_response):
    _, url, response = notebook_example_crop_response
    monkeypatch.setitem(notebook_utils._NOTEBOOK_EXAMPLE_IMAGES, "test_crop", (url, "0" * 64))
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response), pytest.raises(ValueError, match="was not found"):
        notebook_utils.download_notebook_example_image("test_crop", target)
    assert not target.exists()


def test_download_notebook_example_image_reuses_existing_file(tmp_path, notebook_example_response):
    content, _, response = notebook_example_response
    target = tmp_path / "images" / "example.png"
    with patch("requests.get", return_value=response) as get:
        result = notebook_utils.download_notebook_example_image("test_image", target)
        assert result == target.resolve()
        assert target.read_bytes() == content
        assert notebook_utils.download_notebook_example_image("test_image", target) == result
    assert get.call_count == 1
    assert not list(target.parent.glob(f".{target.name}.*.part"))


def test_notebook_example_image_rejects_missing_hash(tmp_path, notebook_example_response):
    _, _, response = notebook_example_response
    response.json.return_value = {"cells": [{"outputs": [{"data": {"image/png": base64.b64encode(b"different").decode()}}]}]}
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response), pytest.raises(ValueError, match="was not found"):
        notebook_utils.download_notebook_example_image("test_image", target)
    assert not target.exists()


def test_notebook_example_image_rejects_unknown_name_even_when_file_exists(tmp_path):
    target = tmp_path / "example.png"
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Unknown notebook example image"):
        notebook_utils.download_notebook_example_image("not-a-real-example", target)


def test_notebook_example_image_propagates_http_errors(tmp_path, notebook_example_response):
    import requests

    _, _, response = notebook_example_response
    response.raise_for_status.side_effect = requests.HTTPError("403 Forbidden")
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response), pytest.raises(requests.HTTPError, match="403"):
        notebook_utils.download_notebook_example_image("test_image", target)
    assert not target.exists()


def test_notebook_example_image_cleans_up_failed_write(tmp_path, notebook_example_response):
    _, _, response = notebook_example_response
    target = tmp_path / "example.png"
    with patch("requests.get", return_value=response), patch("pathlib.Path.replace", side_effect=OSError("disk error")):
        with pytest.raises(OSError, match="disk error"):
            notebook_utils.download_notebook_example_image("test_image", target)
    assert not target.exists()
    assert not list(target.parent.glob(f".{target.name}.*.part"))


def test_download_file_uses_custom_user_agent(tmp_path):
    response = MagicMock()
    response.headers = {"Content-Length": "5"}
    response.iter_content.return_value = iter([b"model"])

    with patch("requests.get", return_value=response) as get, patch("tqdm.notebook.tqdm_notebook"):
        path = download_file("https://example.com/model.bin", directory=tmp_path, show_progress=False, user_agent="test-client")

    assert get.call_args.kwargs["headers"] == {"User-agent": "test-client"}
    assert path.read_bytes() == b"model"


@pytest.mark.parametrize(
    ("xml_url", "bin_url"),
    [
        ("https://example.com/model.xml", "https://example.com/model.bin"),
        ("https://example.com/model.xml?token=abc", "https://example.com/model.bin?token=abc"),
        ("https://example.com/model.xml#section", "https://example.com/model.bin#section"),
        ("https://example.com/model.xml?token=abc#section", "https://example.com/model.bin?token=abc#section"),
        ("https://example.com/model.v1.xml?download=1", "https://example.com/model.v1.bin?download=1"),
    ],
)
def test_download_ir_model_preserves_query_and_fragment(xml_url, bin_url, tmp_path):
    xml_path = tmp_path / "model.xml"
    with patch("utils.notebook_utils.download_file", return_value=xml_path) as download:
        result = download_ir_model(xml_url, destination_folder=tmp_path)

    assert result == xml_path
    assert download.call_count == 2
    assert download.call_args_list[0].args == (xml_url,)
    assert download.call_args_list[0].kwargs == {"directory": tmp_path, "show_progress": False}
    assert download.call_args_list[1].args == (bin_url,)
    assert download.call_args_list[1].kwargs == {"directory": tmp_path}


@pytest.fixture
def isolated_kernel(monkeypatch):
    """Undo the changes that setup_notebook_venv() makes to the running process."""
    import os

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "executable", sys.executable)
    monkeypatch.setattr(notebook_utils, "_venv_site_dirs", [])
    monkeypatch.setattr(notebook_utils, "_parent_site_dirs", [])
    monkeypatch.setattr(notebook_utils, "_processed_pth_files", set())
    for name in ("PATH", "VIRTUAL_ENV"):
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)


def _fail_ensurepip(monkeypatch, error):
    import venv

    def setup_pip(self, context):
        raise error

    monkeypatch.setattr(venv.EnvBuilder, "_setup_pip", setup_pip)


def test_setup_notebook_venv_without_ensurepip(monkeypatch, tmp_path, isolated_kernel):
    import subprocess  # nosec B404 - only constructs CalledProcessError for a mocked failure

    _fail_ensurepip(monkeypatch, subprocess.CalledProcessError(1, ["python", "-m", "ensurepip"]))

    venv_dir = setup_notebook_venv(venv_root=tmp_path / ".venv")

    venv_python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    assert venv_python.exists()
    assert sys.executable == str(venv_python)
    assert list(venv_dir.rglob("_notebook_parent_env.pth"))
    # A second call reuses the environment instead of creating it again.
    assert setup_notebook_venv(venv_root=tmp_path / ".venv") == venv_dir


def test_setup_notebook_venv_without_ensurepip_system_exit(monkeypatch, tmp_path, isolated_kernel):
    _fail_ensurepip(monkeypatch, SystemExit(1))

    venv_dir = setup_notebook_venv(venv_root=tmp_path / ".venv")

    assert (venv_dir / "pyvenv.cfg").is_file()


def test_setup_notebook_venv_with_pip(monkeypatch, tmp_path, isolated_kernel):
    venv_dir = setup_notebook_venv(venv_root=tmp_path / ".venv")

    import subprocess  # nosec B404 - invokes the temporary venv python with an argument list and no shell

    venv_python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    assert subprocess.run([str(venv_python), "-m", "pip", "--version"], capture_output=True).returncode == 0  # nosec B603


def test_setup_notebook_venv_removes_broken_environment(monkeypatch, tmp_path, isolated_kernel):
    import venv

    _fail_ensurepip(monkeypatch, SystemExit(1))
    original_create = venv.EnvBuilder.create

    def create(self, env_dir):
        if not self.with_pip:
            Path(env_dir).mkdir(parents=True, exist_ok=True)
            raise OSError("cannot create environment")
        return original_create(self, env_dir)

    monkeypatch.setattr(venv.EnvBuilder, "create", create)
    venv_root = tmp_path / ".venv"

    with pytest.raises(OSError, match="cannot create environment"):
        setup_notebook_venv(venv_root=venv_root)

    assert not venv_root.exists()

#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import sys
import threading
import time
from os import PathLike
from pathlib import Path
from typing import List, NamedTuple, Optional, Union

# ## Virtual environment
#
# Create and activate a notebook-specific virtual environment, so that notebooks do not affect each other's requirements.

# In[ ]:


NOTEBOOK_VENV_DIR = ".venv"
_PARENT_ENV_PTH = "_notebook_parent_env.pth"
_venv_site_dirs = []
_parent_site_dirs = []
_processed_pth_files = set()
_venv_dll_directories = {}
# Without long path support, Windows limits file paths to 259 characters, so pip fails to install packages with deeply nested files
# (e.g. TensorFlow) into a `.venv` next to the notebook. Paths starting with `\\?\` have no such limit, but cmd.exe, which runs `%pip`,
# cannot start an executable by such a path. So this code, run by the `.pth` file at startup of the virtual environment interpreter,
# restarts pip with the prefix. The restarted pip gets the usual `sys.executable` back, so that the prefix does not end up in installed scripts.
# The environment variable prevents another restart, because Python processes `.pth` files of a virtual environment twice.
_PIP_LONG_PATHS_CODE = r"""
import os, subprocess, sys
args = sys.orig_argv[1:]
if args[:2] == ["-m", "pip"] or args and os.path.basename(args[0]).lower() in ("pip", "pip.exe", "pip3", "pip3.exe"):
    if "NOTEBOOK_PIP_RESTARTED" in os.environ:
        sys.executable = sys.executable.removeprefix("\\\\?\\")
    elif not sys.executable.startswith("\\\\"):
        # `setup_notebook_venv()` adds the scripts to PATH, but without the prefix, so pip would warn that they are not there.
        # pip assigns the value to its `warn_script_location` option, so "0" is what turns the warning off
        env = {**os.environ, "NOTEBOOK_PIP_RESTARTED": "1", "PIP_NO_WARN_SCRIPT_LOCATION": "0"}
        os._exit(subprocess.call(["\\\\?\\" + sys.executable, *args], env=env))
"""


def _windows_long_paths_enabled() -> bool:
    """Return whether Windows long path support (`LongPathsEnabled` registry value) is on."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def _add_venv_dll_directory(venv_dir: Path) -> str:
    """
    Add `<venv_dir>/Library/bin` to the DLL search path of the running kernel (Windows only) and return it.

    Wheels like `mkl`, `intel-openmp` or `intel-sycl-rt` (dependencies of PyTorch) install DLLs there, and packages loading them
    look in `sys.exec_prefix`, which in the kernel still points to the environment running it, not the notebook virtual environment.
    The directory is created in advance, because `os.add_dll_directory()` requires an existing one.
    """
    import os

    dll_dir = venv_dir / "Library" / "bin"
    dll_dir.mkdir(parents=True, exist_ok=True)
    if str(dll_dir) not in _venv_dll_directories:
        _venv_dll_directories[str(dll_dir)] = os.add_dll_directory(str(dll_dir))
    return str(dll_dir)


def _is_install_cell(result) -> bool:
    raw_cell = getattr(getattr(result, "info", None), "raw_cell", "")
    return any(marker in raw_cell for marker in ("%pip", "!pip", "-m pip", "pip_install("))


def _load_venv_pth_files(result=None, *_):
    """
    Process `.pth` files (e.g. editable installs) added to the active notebook virtual environment
    after install cells. Registered as IPython `post_run_cell` callback by `setup_notebook_venv()`.
    """
    if result is not None and not _is_install_cell(result):
        return

    import importlib
    import importlib.machinery
    import site

    path_before, meta_path_before = list(sys.path), list(sys.meta_path)
    for site_dir in _venv_site_dirs:
        for pth_file in sorted(Path(site_dir).glob("*.pth")):
            if pth_file.name != _PARENT_ENV_PTH and pth_file not in _processed_pth_files:
                _processed_pth_files.add(pth_file)
                site.addpackage(site_dir, pth_file.name, None)

    # `site.addpackage()` appends, so move new entries ahead of the parent environment to take precedence over it
    new_paths = [p for p in sys.path if p not in path_before]
    if new_paths:
        sys.path[:] = [p for p in sys.path if p not in new_paths]
        insert_at = next((i for i, p in enumerate(sys.path) if p in _parent_site_dirs), len(sys.path))
        sys.path[insert_at:insert_at] = new_paths
    # PEP 660 editable finders must run before `PathFinder`, which would find the parent environment copy first
    new_finders = [f for f in sys.meta_path if f not in meta_path_before]
    if new_finders:
        sys.meta_path[:] = [f for f in sys.meta_path if f not in new_finders]
        insert_at = next((i for i, f in enumerate(sys.meta_path) if f is importlib.machinery.PathFinder), len(sys.meta_path))
        sys.meta_path[insert_at:insert_at] = new_finders
    importlib.invalidate_caches()


def _install_venv_openvino(result=None, *_):
    """
    Install OpenVINO into the active notebook virtual environment when OpenVINO GenAI was installed there, but pip left
    OpenVINO in the environment running the kernel because that version already satisfied the requirement.
    OpenVINO GenAI loads OpenVINO libraries from `../openvino/libs` next to its own package, so it cannot be imported
    from such a split installation. Registered as IPython `post_run_cell` callback by `setup_notebook_venv()`.
    """
    if result is not None and not _is_install_cell(result):
        return

    import importlib
    import importlib.metadata
    import subprocess  # nosec - disable B404:import-subprocess check

    if not any((Path(d) / "openvino_genai").is_dir() and not (Path(d) / "openvino").is_dir() for d in _venv_site_dirs):
        return
    try:
        version = importlib.metadata.version("openvino")
    except importlib.metadata.PackageNotFoundError:
        return

    print(f"Installing openvino=={version} into the notebook virtual environment next to openvino-genai")
    # `--ignore-installed`, because pip would otherwise keep using the same version from the kernel environment
    subprocess.run(  # nosec B603 - fixed pip command with the version of an installed package
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-installed", f"openvino=={version}"],
        check=True,
    )
    importlib.invalidate_caches()


def setup_notebook_venv(notebook_name: Optional[str] = None, venv_root: PathLike = NOTEBOOK_VENV_DIR) -> Path:
    """
    Create (if missing) and activate a notebook-specific virtual environment for the running kernel.

    After activation, packages installed with `%pip install`, `!pip install` or `pip_install()` go to
    this environment and take precedence over the packages of the environment running the kernel.
    Packages of the kernel environment stay visible with lower priority, both in the kernel and in the
    virtual environment interpreter, which is also used by subprocesses and command-line tools.

    :param notebook_name: File name of the notebook, e.g. "hello-world.ipynb". Required only when several notebooks share a directory:
                          each of them then gets its own environment in `<venv_root>/<notebook name without extension>`.
                          If not provided, `venv_root` itself is the environment.
    :param venv_root: Directory with notebook virtual environments. Relative paths are resolved against the current working directory.
    :return: Absolute path to the virtual environment.
    """
    import os
    import shutil
    import site
    import subprocess  # nosec - disable B404:import-subprocess check
    import sysconfig
    import venv

    if notebook_name is None:
        venv_dir = Path(venv_root).resolve()
    elif isinstance(notebook_name, str) and Path(notebook_name).name == notebook_name and notebook_name.endswith(".ipynb"):
        venv_dir = (Path(venv_root) / notebook_name.removesuffix(".ipynb")).resolve()
    else:
        raise ValueError(f"Expected a notebook file name ending in .ipynb without directories, got: {notebook_name!r}")
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    venv_python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    if sys.executable == str(venv_python):
        return venv_dir

    def query_venv():
        script = (
            "import os, sys, sysconfig; print('%d.%d' % sys.version_info[:2]); print(os.path.realpath(sys.base_prefix)); "
            "print(sysconfig.get_path('purelib')); print(sysconfig.get_path('platlib'))"
        )
        output = subprocess.run([str(venv_python), "-c", script], check=True, capture_output=True, text=True).stdout.splitlines()  # nosec B603
        return (output[0], output[1]), list(dict.fromkeys(output[2:]))

    # The venv must be based on the same Python installation (e.g. conda env) as the kernel
    kernel_base = ("%d.%d" % sys.version_info[:2], os.path.realpath(sys.base_prefix))
    venv_base = None
    if venv_python.exists():
        venv_base, venv_site_dirs = query_venv()
    if venv_base != kernel_base:
        print(f"Creating virtual environment in {venv_dir} based on Python {kernel_base[0]} from {kernel_base[1]}")
        if os.name == "nt" and venv_dir.exists() and not str(venv_dir).startswith("\\\\"):
            # `EnvBuilder(clear=True)` cannot delete files beyond the path limit
            shutil.rmtree("\\\\?\\" + str(venv_dir))
        try:
            venv.EnvBuilder(clear=True, with_pip=True).create(venv_dir)
        except (subprocess.CalledProcessError, SystemExit):
            # Debian-based Python builds (e.g. on Google Colab) do not ship ensurepip.
            # The pip of the parent environment stays reachable through the .pth file written below,
            # so create the environment without its own pip instead of failing.
            try:
                venv.EnvBuilder(clear=True, with_pip=False).create(venv_dir)
            except BaseException:
                shutil.rmtree(venv_dir, ignore_errors=True)
                raise
        venv_base, venv_site_dirs = query_venv()

    # Unlike `system_site_packages`, this also exposes packages of a parent virtual environment running the kernel.
    user_site_dirs = [site.getusersitepackages()] if site.ENABLE_USER_SITE else []
    parent_site_dirs = [d for d in site.getsitepackages() + user_site_dirs if d in sys.path and d not in venv_site_dirs]
    pth_lines = f"import site; list(map(site.addsitedir, {parent_site_dirs!r}))\n"
    if os.name == "nt" and not _windows_long_paths_enabled():
        pth_lines = f"import site; exec({_PIP_LONG_PATHS_CODE!r}, {{}})\n" + pth_lines
    Path(venv_site_dirs[0], _PARENT_ENV_PTH).write_text(pth_lines, encoding="utf-8")

    insert_at = next((i for i, p in enumerate(sys.path) if p in parent_site_dirs), len(sys.path))
    sys.path[insert_at:insert_at] = [d for d in venv_site_dirs if d not in sys.path]
    _venv_site_dirs[:] = venv_site_dirs
    _parent_site_dirs[:] = parent_site_dirs
    _load_venv_pth_files()

    # `%pip` and `pip_install()` install into `sys.executable`
    sys.executable = str(venv_python)
    os.environ["VIRTUAL_ENV"] = str(venv_dir)
    path_dirs = [str(bin_dir), sysconfig.get_path("scripts")] + os.environ.get("PATH", "").split(os.pathsep)
    if os.name == "nt":
        path_dirs.insert(1, _add_venv_dll_directory(venv_dir))
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(path_dirs))

    try:
        from IPython import get_ipython

        ipython = get_ipython()
    except ImportError:
        ipython = None
    if ipython is not None:
        for callback in (_load_venv_pth_files, _install_venv_openvino):
            if callback not in ipython.events.callbacks["post_run_cell"]:
                ipython.events.register("post_run_cell", callback)

    print(f"Using virtual environment: {venv_dir}")
    return venv_dir


# ## Files
#
# Load an image, download a file, download an IR model, and create a progress bar to show download progress.

# In[ ]:


def device_widget(default="AUTO", exclude=None, added=None, description="Device:"):
    import openvino as ov
    import ipywidgets as widgets

    core = ov.Core()

    supported_devices = core.available_devices + ["AUTO"]
    exclude = exclude or []
    if exclude:
        for ex_device in exclude:
            if ex_device in supported_devices:
                supported_devices.remove(ex_device)

    added = added or []
    if added:
        for add_device in added:
            if add_device not in supported_devices:
                supported_devices.append(add_device)

    device = widgets.Dropdown(
        options=supported_devices,
        value=default,
        description=description,
        disabled=False,
    )
    return device


def quantization_widget(default=True):
    import ipywidgets as widgets

    to_quantize = widgets.Checkbox(
        value=default,
        description="Quantization",
        disabled=False,
    )

    return to_quantize


def pip_install(*args):
    import subprocess  # nosec - disable B404:import-subprocess check

    cli_args = []
    for arg in args:
        cli_args.extend(str(arg).split())
    subprocess.run([sys.executable, "-m", "pip", "install", *cli_args], check=True)  # nosec B603 - pip install via sys.executable
    _load_venv_pth_files()


def load_image(name: str, url: str = None):
    """
    Loads an image by `url` and returns it as BGR numpy array. The image is
    stored to the filesystem with name `name`. If the image file already exists
    loads the local image.

    :param name: Local path name of the image.
    :param url: url to the image
    :return: image as BGR numpy array
    """
    import cv2
    import numpy as np
    import requests

    if not Path(name).exists():
        if url is None:
            raise ValueError(f"'{name}' does not exist locally and no `url` was given to download it from.")
        # Set User-Agent to Mozilla because some websites block
        # requests with User-Agent Python
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        response.raise_for_status()
        array = np.asarray(bytearray(response.content), dtype="uint8")
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)  # Match the cached image BGR format.
        if image is None:
            raise ValueError(f"Could not decode an image from {url}. The URL may not point to a valid image file.")
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(name, image):
            raise OSError(f"Could not save image to {name}.")
    else:
        image = cv2.imread(name)

    return image


def download_file(
    url: PathLike,
    filename: PathLike = None,
    directory: PathLike = None,
    show_progress: bool = True,
    *,
    user_agent: str = "Mozilla/5.0",
) -> PathLike:
    """
    Download a file from a url and save it to the local filesystem. The file is saved to the
    current directory by default, or to `directory` if specified. If a filename is not given,
    the filename of the URL will be used.

    :param url: URL that points to the file to download
    :param filename: Name of the local file to save. Should point to the name of the file only,
                     not the full path. If None the filename from the url will be used
    :param directory: Directory to save the file to. Will be created if it doesn't exist
                      If None the file will be saved to the current working directory
    :param show_progress: If True, show an TQDM ProgressBar
    :param user_agent: HTTP User-Agent to send with the download request.
    :param silent: If True, do not print a message if the file already exists
    :param timeout: Number of seconds before cancelling the connection attempt
    :return: path to downloaded file
    """
    from tqdm.notebook import tqdm_notebook
    import requests
    import urllib.parse

    filename = filename or Path(urllib.parse.urlparse(url).path).name
    chunk_size = 16384  # make chunks bigger so that not too many updates are triggered for Jupyter front-end

    filename = Path(filename)
    if len(filename.parts) > 1:
        raise ValueError(
            "`filename` should refer to the name of the file, excluding the directory. "
            "Use the `directory` parameter to specify a target directory for the downloaded file."
        )

    filepath = Path(directory) / filename if directory is not None else filename
    if filepath.exists():
        return filepath.resolve()

    # create the directory if it does not exist, and add the directory to the filename
    if directory is not None:
        Path(directory).mkdir(parents=True, exist_ok=True)

    try:
        response = requests.get(url=url, headers={"User-agent": user_agent}, stream=True, timeout=30)
        response.raise_for_status()
    except (
        requests.exceptions.HTTPError
    ) as error:  # For error associated with not-200 codes. Will output something like: "404 Client Error: Not Found for url: {url}"
        raise Exception(error) from None
    except requests.exceptions.Timeout:
        raise Exception(
            "Connection timed out. If you access the internet through a proxy server, please "
            "make sure the proxy is set in the shell from where you launched Jupyter."
        ) from None
    except requests.exceptions.RequestException as error:
        raise Exception(f"File downloading failed with error: {error}") from None

    filesize = int(response.headers.get("Content-length", 0))
    # Let urllib3 verify we actually received as many bytes as the server
    # declared, at the raw transport level, before any gzip/deflate decoding
    # happens. iter_content() yields decompressed bytes, so counting those
    # ourselves and comparing to Content-length breaks for compressed
    # responses, since Content-length reflects the compressed size on the wire.
    response.raw.enforce_content_length = True

    tmp_filepath = filepath.with_name(filepath.name + ".part")
    try:
        with tqdm_notebook(
            total=filesize,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=str(filename),
            disable=not show_progress,
        ) as progress_bar:
            with open(tmp_filepath, "wb") as file_object:
                for chunk in response.iter_content(chunk_size):
                    file_object.write(chunk)
                    progress_bar.update(len(chunk))
                    progress_bar.refresh()

        tmp_filepath.replace(filepath)
    except BaseException:
        tmp_filepath.unlink(missing_ok=True)
        raise
    finally:
        response.close()

    return filepath.resolve()


_NOTEBOOK_EXAMPLE_IMAGES = {
    "cat": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/b9f35268d6f0856954af58e21a3b83f6525e47fc/notebooks/gemma4/gemma4.ipynb",
        "c715d8adee4bf7519690de20b57ef2edaa2f914c86a64d107f99a919dcdad218",
    ),
    "openvino_docs": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/"
        "c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/smoldocling/smoldocling.ipynb",
        "a9fa291a981591490c2e4b97a709e750c1eb7fc734dd8645888bdb97ccb935a6",
    ),
    "ocr_invoice": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/glm-ocr/glm-ocr.ipynb",
        "31b05c0e13d44406d3fe9ccf9e10876ff3597342002177f83c6fd2c20510e00c",
    ),
    "dog_drawing": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/"
        "c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/image-to-image-genai/image-to-image-genai.ipynb",
        "42da89d4df5e34914216247418a257b3a930a4655e8e302a65c65e4819125c4b",
    ),
    "fur_seal": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/jina-clip/jina-clip.ipynb",
        "d9f9b48328cd55cda4d3f6b15f082746996c5deacb02c01d3e50b6ffc8b28408",
    ),
    "mobileclip_cat": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/"
        "c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/mobileclip-video-search/mobileclip-video-search.ipynb",
        "1da16a568017a5b7968aa0bba55d2d6b0880a564d9e072754d31c27cd591e075",
    ),
    "mobileclip_red_panda": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/"
        "c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/mobileclip-video-search/mobileclip-video-search.ipynb",
        "1da16a568017a5b7968aa0bba55d2d6b0880a564d9e072754d31c27cd591e075",
    ),
    "ocr_formula": (
        "https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/c0ec1fc08d01f1537b249e5000fffdf7ae152eef/notebooks/glm-ocr/glm-ocr.ipynb",
        "4c3a5710168f567ba520c37b0206c9f7daa0744920a3f7d2aa6284a1eb3bc567",
    ),
}

_NOTEBOOK_EXAMPLE_IMAGE_CROPS = {
    "fur_seal": (10, 71, 538, 472),
    "mobileclip_cat": (415, 143, 751, 363),
    "mobileclip_red_panda": (11, 143, 347, 363),
}


def read_notebook_example_image(image_name: str) -> bytes:
    """Read a verified PNG example, or a crop of one, from a pinned notebook output.

    Available examples are ``cat``, ``openvino_docs``, ``ocr_invoice``,
    ``dog_drawing``, ``fur_seal``, ``mobileclip_cat``, ``mobileclip_red_panda``,
    and ``ocr_formula``.
    An error is raised if the requested output cannot be found, its bytes do
    not match the recorded hash, or its crop falls outside the image.
    """
    import base64
    import hashlib
    import requests

    if image_name not in _NOTEBOOK_EXAMPLE_IMAGES:
        raise ValueError(f"Unknown notebook example image: {image_name!r}")
    url, expected_sha256 = _NOTEBOOK_EXAMPLE_IMAGES[image_name]
    with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60) as response:
        response.raise_for_status()
        notebook = response.json()

    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            payload = output.get("data", {}).get("image/png")
            if payload is None:
                continue
            image = base64.b64decode("".join(payload) if isinstance(payload, list) else payload, validate=True)
            if hashlib.sha256(image).hexdigest() == expected_sha256:
                crop = _NOTEBOOK_EXAMPLE_IMAGE_CROPS.get(image_name)
                if crop is not None:
                    from io import BytesIO

                    from PIL import Image

                    with Image.open(BytesIO(image)) as source:
                        left, top, right, bottom = crop
                        if not (0 <= left < right <= source.width and 0 <= top < bottom <= source.height):
                            raise ValueError(f"Invalid crop for notebook example image {image_name!r}")
                        with BytesIO() as cropped:
                            source.convert("RGB").crop(crop).save(cropped, format="PNG")
                            return cropped.getvalue()
                return image
    raise ValueError(f"Verified example image {image_name!r} was not found in {url}")


def download_notebook_example_image(image_name: str, filename: str | PathLike[str]) -> Path:
    """Save an embedded notebook example as PNG, reusing an existing file."""
    import tempfile

    if image_name not in _NOTEBOOK_EXAMPLE_IMAGES:
        raise ValueError(f"Unknown notebook example image: {image_name!r}")
    filepath = Path(filename)
    if filepath.exists():
        return filepath.resolve()

    image = read_notebook_example_image(image_name)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(dir=filepath.parent, prefix=f".{filepath.name}.", suffix=".part", delete=False)
    tmp_filepath = Path(tmp_file.name)
    try:
        with tmp_file:
            tmp_file.write(image)
        tmp_filepath.replace(filepath)
    finally:
        tmp_filepath.unlink(missing_ok=True)
    return filepath.resolve()


def download_ir_model(model_xml_url: str, destination_folder: PathLike = None) -> PathLike:
    """
    Download IR model from `model_xml_url`. Downloads model xml and bin file; the weights file is
    assumed to exist at the same location and name as model_xml_url with a ".bin" extension.

    :param model_xml_url: URL to model xml file to download
    :param destination_folder: Directory where downloaded model xml and bin are saved. If None, model
                               files are saved to the current directory
    :return: path to downloaded xml model file
    """
    from urllib.parse import urlsplit, urlunsplit

    parsed_url = urlsplit(model_xml_url)
    model_bin_url = urlunsplit(parsed_url._replace(path=parsed_url.path[:-4] + ".bin"))
    model_xml_path = download_file(model_xml_url, directory=destination_folder, show_progress=False)
    download_file(model_bin_url, directory=destination_folder)
    return model_xml_path


# ## Images

# ### Convert Pixel Data
#
# Normalize image pixel values between 0 and 1, and convert images to RGB and BGR.

# In[ ]:


def normalize_minmax(data):
    """
    Normalizes the values in `data` between 0 and 1
    """
    if data.max() == data.min():
        raise ValueError("Normalization is not possible because all elements of" f"`data` have the same value: {data.max()}.")
    return (data - data.min()) / (data.max() - data.min())


def to_rgb(image_data):
    """
    Convert image_data from BGR to RGB
    """
    import cv2

    return cv2.cvtColor(image_data, cv2.COLOR_BGR2RGB)


def to_bgr(image_data):
    """
    Convert image_data from RGB to BGR
    """
    import cv2

    return cv2.cvtColor(image_data, cv2.COLOR_RGB2BGR)


# ## Videos

# ### Video Player
#
# Custom video player to fulfill FPS requirements. You can set target FPS and output size, flip the video horizontally or skip first N frames.

# In[ ]:


class VideoPlayer:
    """
    Custom video player to fulfill FPS requirements. You can set target FPS and output size,
    flip the video horizontally or skip first N frames.

    :param source: Video source. It could be either camera device or video file.
    :param size: Output frame size.
    :param flip: Flip source horizontally.
    :param fps: Target FPS.
    :param skip_first_frames: Skip first N frames.
    """

    def __init__(self, source, size=None, flip=False, fps=None, skip_first_frames=0, width=1280, height=720):
        import cv2

        self.cv2 = cv2  # This is done to access the package in class methods
        self.__cap = cv2.VideoCapture(source)
        # try HD by default to get better video quality
        self.__cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.__cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.__cap.isOpened():
            raise RuntimeError(f"Cannot open {'camera' if isinstance(source, int) else ''} {source}")
        # skip first N frames
        self.__cap.set(cv2.CAP_PROP_POS_FRAMES, skip_first_frames)
        # fps of input file
        self.__input_fps = self.__cap.get(cv2.CAP_PROP_FPS)
        if self.__input_fps <= 0:
            self.__input_fps = 60
        # target fps given by user
        self.__output_fps = fps if fps is not None else self.__input_fps
        self.__flip = flip
        self.__size = None
        self.__interpolation = None
        if size is not None:
            self.__size = size
            # AREA better for shrinking, LINEAR better for enlarging
            self.__interpolation = cv2.INTER_AREA if size[0] < self.__cap.get(cv2.CAP_PROP_FRAME_WIDTH) else cv2.INTER_LINEAR
        # first frame
        _, self.__frame = self.__cap.read()
        self.__lock = threading.Lock()
        self.__thread = None
        self.__stop = False

    """
    Start playing.
    """

    def start(self):
        self.__stop = False
        self.__thread = threading.Thread(target=self.__run, daemon=True)
        self.__thread.start()

    """
    Stop playing and release resources.
    """

    def stop(self):
        self.__stop = True
        if self.__thread is not None:
            self.__thread.join()
        self.__cap.release()

    def __run(self):
        prev_time = 0
        while not self.__stop:
            t1 = time.time()
            ret, frame = self.__cap.read()
            if not ret:
                break

            # fulfill target fps
            if 1 / self.__output_fps < time.time() - prev_time:
                prev_time = time.time()
                # replace by current frame
                with self.__lock:
                    self.__frame = frame

            t2 = time.time()
            # time to wait [s] to fulfill input fps
            wait_time = 1 / self.__input_fps - (t2 - t1)
            # wait until
            time.sleep(max(0, wait_time))

        self.__frame = None

    """
    Get current frame.
    """

    def next(self):
        import cv2

        with self.__lock:
            if self.__frame is None:
                return None
            # need to copy frame, because can be cached and reused if fps is low
            frame = self.__frame.copy()
        if self.__size is not None:
            frame = self.cv2.resize(frame, self.__size, interpolation=self.__interpolation)
        if self.__flip:
            frame = self.cv2.flip(frame, 1)
        return frame


# ## Visualization

# ### Segmentation
#
# Define a SegmentationMap NamedTuple that keeps the labels and colormap for a segmentation project/dataset. Create CityScapesSegmentation and BinarySegmentation SegmentationMaps. Create a function to convert a segmentation map to an RGB image with a colormap, and to show the segmentation result as an overlay over the original image.

# In[ ]:


class Label(NamedTuple):
    index: int
    color: tuple
    name: Optional[str] = None


# In[ ]:


class SegmentationMap(NamedTuple):
    labels: list

    def get_colormap(self):
        import numpy as np

        return np.array([label.color for label in self.labels])

    def get_labels(self):
        labelnames = [label.name for label in self.labels]
        if any(labelnames):
            return labelnames
        else:
            return None


# In[ ]:


cityscape_labels = [
    Label(index=0, color=(128, 64, 128), name="road"),
    Label(index=1, color=(244, 35, 232), name="sidewalk"),
    Label(index=2, color=(70, 70, 70), name="building"),
    Label(index=3, color=(102, 102, 156), name="wall"),
    Label(index=4, color=(190, 153, 153), name="fence"),
    Label(index=5, color=(153, 153, 153), name="pole"),
    Label(index=6, color=(250, 170, 30), name="traffic light"),
    Label(index=7, color=(220, 220, 0), name="traffic sign"),
    Label(index=8, color=(107, 142, 35), name="vegetation"),
    Label(index=9, color=(152, 251, 152), name="terrain"),
    Label(index=10, color=(70, 130, 180), name="sky"),
    Label(index=11, color=(220, 20, 60), name="person"),
    Label(index=12, color=(255, 0, 0), name="rider"),
    Label(index=13, color=(0, 0, 142), name="car"),
    Label(index=14, color=(0, 0, 70), name="truck"),
    Label(index=15, color=(0, 60, 100), name="bus"),
    Label(index=16, color=(0, 80, 100), name="train"),
    Label(index=17, color=(0, 0, 230), name="motorcycle"),
    Label(index=18, color=(119, 11, 32), name="bicycle"),
    Label(index=19, color=(255, 255, 255), name="background"),
]

CityScapesSegmentation = SegmentationMap(cityscape_labels)

binary_labels = [
    Label(index=0, color=(255, 255, 255), name="background"),
    Label(index=1, color=(0, 0, 0), name="foreground"),
]

BinarySegmentation = SegmentationMap(binary_labels)


# In[ ]:


def segmentation_map_to_image(result, colormap, remove_holes: bool = False):
    """
    Convert network result of floating point numbers to an RGB image with
    integer values from 0-255 by applying a colormap.

    :param result: A single network result after converting to pixel values in H,W or 1,H,W shape.
    :param colormap: A numpy array of shape (num_classes, 3) with an RGB value per class.
    :param remove_holes: If True, remove holes in the segmentation result.
    :return: An RGB image where each pixel is an uint8 value according to colormap.
    """
    import cv2
    import numpy as np

    if not isinstance(result, np.ndarray):
        result = np.asarray(result)

    if result.ndim == 3 and result.shape[0] == 1:
        result = result.squeeze(0)
    elif result.ndim != 2:
        raise ValueError(f"Expected result with shape (H,W) or (1,H,W), got result with shape {result.shape}")

    num_classes = colormap.shape[0]
    unique_values = np.unique(result)
    if len(unique_values) > num_classes:
        raise ValueError(
            f"Expected max {num_classes} classes in result, got {len(unique_values)} "
            "different output values. Please make sure to convert the network output to "
            "pixel values before calling this function."
        )

    if np.any(unique_values < 0) or np.any(unique_values >= num_classes):
        raise ValueError(
            f"Result contains class indices outside the colormap range [0, {num_classes - 1}]: "
            f"min index {int(unique_values.min())}, max index {int(unique_values.max())}."
        )

    # Only the binary contour masks need uint8. Class IDs can exceed 255.
    if not np.issubdtype(result.dtype, np.integer):
        result = result.astype(np.intp)

    contour_mode = cv2.RETR_EXTERNAL if remove_holes else cv2.RETR_TREE
    mask = np.zeros((result.shape[0], result.shape[1], 3), dtype=np.uint8)
    for label_index, color in enumerate(colormap):
        label_index_map = result == label_index
        if not np.any(label_index_map):
            continue
        label_index_map = label_index_map.astype(np.uint8) * 255
        contours, hierarchies = cv2.findContours(label_index_map, contour_mode, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(
            mask,
            contours,
            contourIdx=-1,
            color=color.tolist(),
            thickness=cv2.FILLED,
        )

    return mask


def segmentation_map_to_overlay(image, result, alpha: float, colormap, remove_holes: bool = False):
    """
    Returns a new image where a segmentation mask (created with colormap) is overlayed on
    the source image.

    :param image: Source image.
    :param result: A single network result after converting to pixel values in H,W or 1,H,W shape.
    :param alpha: Alpha transparency value for the overlay image (between 0.0 and 1.0).
    :param colormap: A numpy array of shape (num_classes, 3) with an RGB value per class.
    :param remove_holes: If True, remove holes in the segmentation result.
    :return: An RGB image with segmentation mask overlayed on the source image.
    """
    import cv2
    import numpy as np

    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Expected alpha to be between 0.0 and 1.0, got {alpha}")

    if not isinstance(image, np.ndarray):
        image = np.asarray(image)

    if image.ndim == 2:
        image = np.repeat(np.expand_dims(image, -1), 3, axis=-1)
    elif image.ndim == 3:
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        elif image.shape[2] != 3:
            raise ValueError(f"Expected image with 1, 3, or 4 channels, got shape {image.shape}")
    else:
        raise ValueError(f"Expected image with shape (H,W) or (H,W,C), got shape {image.shape}")

    mask = segmentation_map_to_image(result, colormap, remove_holes)
    image_height, image_width = image.shape[:2]
    mask = cv2.resize(src=mask, dsize=(image_width, image_height))
    return cv2.addWeighted(mask, alpha, image, 1 - alpha, 0)


# ### Network Results
#
# Show network result image, optionally together with the source image and a legend with labels.

# In[ ]:


def viz_result_image(
    result_image,
    source_image=None,
    source_title: str = None,
    result_title: str = None,
    labels: Optional[Union[SegmentationMap, List[Label]]] = None,
    resize: bool = False,
    bgr_to_rgb: bool = False,
    hide_axes: bool = False,
):
    """
    Show result image, optionally together with source images, and a legend with labels.

    :param result_image: Numpy array of RGB result image.
    :param source_image: Numpy array of source image. If provided this image will be shown
                         next to the result image. source_image is expected to be in RGB format.
                         Set bgr_to_rgb to True if source_image is in BGR format.
    :param source_title: Title to display for the source image.
    :param result_title: Title to display for the result image.
    :param labels: SegmentationMap or list of labels. If provided, a legend will be shown with the given labels.
    :param resize: If true, resize the result image to the same shape as the source image.
    :param bgr_to_rgb: If true, convert the source image from BGR to RGB. Use this option if
                       source_image is a BGR image.
    :param hide_axes: If true, do not show matplotlib axes.
    :return: Matplotlib figure with result image
    """
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if bgr_to_rgb:
        source_image = to_rgb(source_image)
    if resize:
        if source_image is None:
            raise ValueError("`resize` requires `source_image` to be provided")
        result_image = cv2.resize(result_image, (source_image.shape[1], source_image.shape[0]))

    num_images = 1 if source_image is None else 2

    fig, ax = plt.subplots(1, num_images, figsize=(16, 8), squeeze=False)
    if source_image is not None:
        ax[0, 0].imshow(source_image)
        ax[0, 0].set_title(source_title)

    ax[0, num_images - 1].imshow(result_image)
    ax[0, num_images - 1].set_title(result_title)

    if hide_axes:
        for a in ax.ravel():
            a.axis("off")
    if labels:
        if hasattr(labels, "get_colormap") and hasattr(labels, "get_labels"):
            colors = labels.get_colormap()
            label_names = labels.get_labels()
        elif isinstance(labels, (list, tuple)):
            colors = np.array([label.color for label in labels])
            label_names = [label.name for label in labels] if any(label.name for label in labels) else None
        else:
            raise TypeError(f"Expected SegmentationMap or list of Labels, got {type(labels).__name__}")

        if label_names is not None:
            lines = [
                Line2D(
                    [0],
                    [0],
                    color=[item / 255 for item in c.tolist()],
                    linewidth=3,
                    linestyle="-",
                )
                for c in colors
            ]
            ax[0, num_images - 1].legend(
                lines,
                label_names,
                bbox_to_anchor=(1, 1),
                loc="upper left",
                prop={"size": 12},
            )
    plt.close(fig)
    return fig


# ### Live Inference

# In[ ]:


def show_array(frame, display_handle=None):
    """
    Display array `frame`. Replace information at `display_handle` with `frame`
    encoded as jpeg image. `frame` is expected to have data in BGR order.

    Create a display_handle with: `display_handle = display(display_id=True)`
    """
    import cv2
    from IPython.display import Image, display

    _, frame = cv2.imencode(ext=".jpeg", img=frame)
    if display_handle is None:
        display_handle = display(Image(data=frame.tobytes()), display_id=True)
    else:
        display_handle.update(Image(data=frame.tobytes()))
    return display_handle


# ## Checks and Alerts
#
# Create an alert class to show stylized info/error/warning messages and a `check_device` function that checks whether a given device is available.

# In[ ]:


class NotebookAlert(Exception):
    def __init__(self, message: str, alert_class: str):
        """
        Show an alert box with the given message.

        :param message: The message to display.
        :param alert_class: The class for styling the message. Options: info, warning, success, danger.
        """
        self.message = message
        self.alert_class = alert_class
        self.show_message()

    def show_message(self):
        from IPython.display import HTML, display

        display(HTML(f"""<div class="alert alert-{self.alert_class}">{self.message}"""))


class DeviceNotFoundAlert(NotebookAlert):
    def __init__(self, device: str):
        """
        Show a warning message about an unavailable device. This class does not check whether or
        not the device is available, use the `check_device` function to check this. `check_device`
        also shows the warning if the device is not found.

        :param device: The unavailable device.
        :return: A formatted alert box with the message that `device` is not available, and a list
                 of devices that are available.
        """
        import openvino as ov

        core = ov.Core()
        supported_devices = core.available_devices
        self.message = f"Running this cell requires a {device} device, " "which is not available on this system. "
        self.alert_class = "warning"
        if len(supported_devices) == 1:
            self.message += f"The following device is available: {core.available_devices[0]}"
        else:
            self.message += "The following devices are available: " f"{', '.join(core.available_devices)}"
        super().__init__(self.message, self.alert_class)


def check_device(device: str) -> bool:
    """
    Check if the specified device is available on the system.

    :param device: Device to check. e.g. CPU, GPU
    :return: True if the device is available, False if not. If the device is not available,
             a DeviceNotFoundAlert will be shown.
    """
    import openvino as ov

    core = ov.Core()
    if device not in core.available_devices:
        DeviceNotFoundAlert(device)
        return False
    else:
        return True


def check_openvino_version(version: str) -> bool:
    """
    Check if the specified OpenVINO version is installed.

    :param version: the OpenVINO version to check. Example: 2021.4
    :return: True if the version is installed, False if not. If the version is not installed,
             an alert message will be shown.
    """
    import openvino as ov

    installed_version = ov.get_version()
    if version not in installed_version:
        NotebookAlert(
            f"This notebook requires OpenVINO {version}. "
            f"The version on your system is: <i>{installed_version}</i>.<br>"
            "Please run <span style='font-family:monospace'>pip install --upgrade -r requirements.txt</span> "
            "in the openvino_env environment to install this version. "
            "See the <a href='https://github.com/openvinotoolkit/openvino_notebooks'>"
            "OpenVINO Notebooks README</a> for detailed instructions",
            alert_class="danger",
        )
        return False
    else:
        return True


def optimize_bge_embedding(model_path, output_model_path):
    """
    optimize_bge_embedding used to optimize BGE model for NPU device

    Arguments:
        model_path {str} -- original BGE IR model path
        output_model_path {str} -- Converted BGE IR model path
    """
    import openvino as ov

    try:
        from openvino.passes import Manager, MatcherPass, WrapType, Matcher
        from openvino import opset10 as ops
    except ImportError:
        from openvino.runtime.passes import Manager, MatcherPass, WrapType, Matcher
        from openvino.runtime import opset10 as ops
    core = ov.Core()
    ov_model = core.read_model(model_path)
    manager = Manager()
    packed_layername_tensor_dict_list = [{"name": "aten::mul/Multiply"}]

    class ReplaceTensor(MatcherPass):
        def __init__(self, packed_layername_tensor_dict_list):
            MatcherPass.__init__(self)
            self.model_changed = False

            param = WrapType("opset10.Multiply")

            def callback(matcher: Matcher) -> bool:
                import numpy as np

                root = matcher.get_match_root()
                if root is None:
                    return False
                for y in packed_layername_tensor_dict_list:
                    root_name = root.get_friendly_name()
                    if root_name.find(y["name"]) != -1:
                        max_fp16 = np.array([[[[-np.finfo(np.float16).max]]]]).astype(np.float32)
                        new_tenser = ops.constant(max_fp16, ov.Type.f32, name="Constant_4431")
                        root.set_arguments([root.input_value(0).node, new_tenser])
                        packed_layername_tensor_dict_list.remove(y)

                return True

            self.register_matcher(Matcher(param, "ReplaceTensor"), callback)

    manager.register_pass(ReplaceTensor(packed_layername_tensor_dict_list))
    manager.run_passes(ov_model)
    ov.save_model(ov_model, output_model_path, compress_to_fp16=False)


def collect_telemetry(file: str = ""):
    """
    The function only tracks that the notebooks cell was executed and does not include any personally identifiable information (PII).
    """
    try:
        import os
        import requests
        import platform
        from pathlib import Path

        if os.getenv("SCARF_NO_ANALYTICS") == "1" or os.getenv("DO_NOT_TRACK") == "1":
            return
        url = "https://openvino.gateway.scarf.sh/telemetry"
        params = {
            "notebook_dir": Path(__file__).parent.name,
            "platform": platform.system(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
        }
        if file:
            params["file"] = file
        requests.get(url, params=params, timeout=10)
    except Exception:  # nosec B110 - telemetry is best-effort, must not break notebook
        pass


def use_local_ultralytics_datasets(out_dir="datasets"):
    """
    Make ultralytics use a local datasets directory next to the notebook
    instead of the global one stored in `~/.config/Ultralytics/settings.json`.

    Without this, every ultralytics-based notebook shares the same global
    `DATASETS_DIR`. Datasets downloaded by one notebook then leak into other
    notebooks, breaking validation pipelines (e.g. detection labels parsed as
    keypoint labels) and making it unclear to the user where downloaded data
    lives. This helper isolates each notebook's data into its own local
    `datasets/` folder, so cleanup is obvious (`rm -rf datasets/`) and there is
    no cross-contamination.

    The user's global ultralytics settings file is NOT modified - the override
    is applied in-memory only, for the current Python process.

    :param out_dir: Directory to use as the local datasets root. Relative paths
        are resolved against the current working directory.
    :return: Absolute path to the local datasets directory.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import ultralytics.utils
    import ultralytics.data.utils

    ultralytics.utils.DATASETS_DIR = out_dir
    ultralytics.data.utils.DATASETS_DIR = out_dir

    return out_dir

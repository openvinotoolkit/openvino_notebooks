# DINOv2 ViT-S/14 with registers with OpenVINO (FP32 / FP16 / INT8)

This notebook demonstrates dense per-patch feature extraction with
[DINOv2](https://arxiv.org/abs/2304.07193) (*DINOv2*, Meta AI 2023) using the ViT-S/14 backbone
**with registers** ([facebook/dinov2-with-registers-small](https://huggingface.co/facebook/dinov2-with-registers-small),
the Hugging Face port of the original `dinov2_vits14_reg4` checkpoint) with OpenVINO. Register
tokens are four extra learnable tokens inserted after the CLS token that push high-magnitude
attention out of the patch features; the notebook works on the patch tokens only.

The notebook does the following:

1. Loads the pretrained DINOv2 ViT-S/14-with-registers weights from the Hugging Face Hub (pinned
   to one repository revision, so every run loads byte-identical weights) into an **inline**
   architecture defined with plain `torch.nn` (no model library needed) and wraps it so it emits
   **dense per-patch features** `(B, D, h, w)` — the token sequence is `[CLS]` + 4 register
   tokens + patch tokens and the wrapper drops the prefix — the representation DINOv2 uses for
   dense tasks (segmentation, correspondence, PCA).
2. Converts it to **OpenVINO IR** at **FP32**, then optimizes the IR to **FP16** with OpenVINO
   graph passes (each toggled by its own flag in the configuration cell): split Q/K/V
   projections, tanh-approximation GELU and native half-precision compute (an FP16 graph with
   zero Convert nodes).
3. Quantizes the FP16 IR to **INT8** with **NNCF post-training quantization (PTQ)** — 128 COCO
   images (the `coco128` subset other notebooks of this repository use) are downloaded
   into `data/` and calibrate the quantizers (MIXED preset, transformer-aware, target device
   following the selected device). A **weights-only INT8** variant (`nncf.compress_weights`, no
   calibration data) is built alongside it for comparison.
4. Runs inference on the selected device (any OpenVINO device in the dropdown — Intel GPU by
   default; GPU and CPU are the tested paths; the notebook also handles NPU, where the FP32 IR
   is skipped as that plugin has no f32 inference precision) and visualizes the dense features
   as **PCA-RGB**, **KMeans segmentation** and a per-patch **cosine-similarity** map against the
   PyTorch reference.
5. Evaluates each precision with **cosine similarity, MSE and MAE**, plus a median-latency
   benchmark per engine (PyTorch on CPU and, with an XPU build of torch, on the Intel GPU).

For illustration, the notebook uses a single sample image (`coco.jpg`, a COCO image served from
this repository's own data bucket; COCO images are published under the Flickr Terms of Use),
downloaded once into `data/`. The backbone weights
are the LVD-142M self-supervised checkpoints published by the DINOv2 authors on the Hugging Face
Hub.

## Notebook Contents

- Create a notebook-specific virtual environment (`.venv`) with `setup_notebook_venv()` and
  install the dependencies into it with a single `%pip` cell (CPU wheels by default; a commented
  variant installs the XPU build of torch for the Intel GPU).
- Download the DINOv2 ViT-S/14-with-registers weights into `model/`, then build the inline
  architecture with the register tokens (the fused QKV matrix is the concatenation of the
  separate query/key/value matrices — exact, bit for bit), checked once against
  `transformers.Dinov2WithRegistersModel` on the same weights, and wrap it for the dense-feature
  output and the preprocessing transform of the original model (resize → center-crop →
  normalize).
- Download the sample image into `data/`.
- Compute the PyTorch dense-feature reference.
- Convert to OpenVINO IR at FP32, apply the OpenVINO graph passes for the FP16 IR, and quantize to
  INT8 (PTQ and weights-only) with NNCF — all under `model/`, each folder with a `manifest.json`
  recording the effective recipe (pass flags, source-IR hash, NNCF target, calibration source),
  the versions and the hashes of both the `.xml` and the `.bin`. A cached IR is reused only
  while its recipe and hashes still match, so changing a flag or a quantization setting
  rebuilds it instead of silently reusing the old graph.
- Select a device with a dropdown (Intel GPU if present, else CPU, with an automatic fallback if
  the GPU driver aborts device enumeration) and run each precision on the same input.
- Report cosine similarity, MSE and MAE against the PyTorch reference.
- Benchmark median latency per engine.
- Visualize PCA-RGB, segmentation and per-patch cosine similarity, torch vs each precision.
- Print a summary of fidelity, latency and IR sizes; a commented cleanup cell removes all cached
  artifacts.

## Cached Artifacts

Everything the notebook fetches or produces is written next to it and reused, so a second run
goes straight to inference and prints what it skipped (all three folders are covered by the
repository's `.gitignore`):

| folder | contents | re-run behaviour |
| --- | --- | --- |
| `model/` | DINOv2 ViT-S/14-with-registers weights, the FP32 IR and the FP16 / INT8 IRs built by the graph passes | download / conversion skipped if present |
| `data/` | the sample image and the INT8 calibration images | download skipped if present |
| `output/` | the result figure written by the visualization section | overwritten on every run |

## INT8 Calibration Set

PTQ calibrates on up to 128 images from an ImageFolder-style tree. By default the notebook
downloads the 128-image `coco128` subset into `data/` (the archive checksum is verified before
extraction). To calibrate on your own data
instead, point `CALIB_DIR` in the configuration cell at any ImageFolder-style image tree (one
folder of images per class).

## Tested Environment

The notebook was validated end-to-end (Run All from a fresh clone with empty caches) on
Ubuntu 24.04, Python 3.12, OpenVINO 2026.4.1, NNCF 3.4.0 and torch 2.14 (XPU build) on an
Intel Arc B390 GPU, with the CPU path also exercised (NPU is handled in the code but not
physically tested). The install cell declares the dependency ranges
(`openvino>=2025.1,<2027`, `nncf>=2.13,<4`, `torch>=2.4,<3`, `transformers>=4.48,<5`); the lower
bounds are compatibility floors, and the versions listed above are the ones actually tested.

## Installation Instructions

This is a self-contained example. It is recommended to run the notebook in a virtual environment,
it only needs a Jupyter server to start; the first code cell fetches the shared helper files and
creates a notebook-specific virtual environment (`.venv`) with `setup_notebook_venv()`, and the
`%pip` cell below it installs the dependencies there. For general environment setup, please refer
to
[Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md#-installation-guide).

The [`facebook/dinov2-with-registers-small`](https://huggingface.co/facebook/dinov2-with-registers-small)
repository on the Hugging Face Hub is **public**: no token or license acceptance is needed before
the first run.
The inline architecture code in the notebook is ported from
[DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0); both the code and the weights
are Apache-2.0 and recorded in `licensing/third-party-programs.txt`.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/dinov2-s-reg/README.md" />

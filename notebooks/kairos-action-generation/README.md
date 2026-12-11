# KAIROS action generation with OpenVINO

[KAIROS](https://github.com/DAXIAORobotics/kairos) combines instruction, camera
and robot-state conditioning to predict robot actions. This tutorial converts
the action-generation pipeline of
[KAIROS 4B LIBERO-Plus](https://huggingface.co/ACERobotics/kairos-4B-robot-LIBERO-plus)
to seven OpenVINO IR components. It does not export future-video generation.

## Notebook Contents

- Run a small proprioception-encoder architecture example: convert ONNX to
  OpenVINO, save/read IR, compile, infer and compress weights directly in cells.
  This default example uses deterministic demonstration weights, **not learned
  KAIROS weights**, and does not establish policy accuracy.
- Optionally download pinned public source/checkpoints and export all components.
- Run native XPU and OpenVINO full-pipeline/component benchmarks on the same input.
- Compress Qwen language weights to INT8 and compare action outputs.
- Optionally run matched LIBERO-Plus simulator episodes and count completed results.

Open [kairos-action-generation.ipynb](./kairos-action-generation.ipynb).
The runtime workflows use [export_kairos.py](./export_kairos.py),
[run_kairos.py](./run_kairos.py), and [kairos-notebook.patch](./kairos-notebook.patch).
The patch adds inference/evaluation integration to the pinned public
[KAIROS PR #63](https://github.com/DAXIAORobotics/kairos/pull/63) source.
No kernel-fusion implementation or custom OpenVINO compiler build is included.
Historical optimized measurements are not results of the released-wheel workflow.

The seven-loop Gated DeltaNet optimization can be achieved with an OpenVINO
build containing the corresponding compiler-pass PR:

**OpenVINO PR:** [#40953](https://github.com/openvinotoolkit/openvino/pull/40953) (draft).

Using that optimized path requires an
OpenVINO build containing the PR; the notebook does not build or patch OpenVINO.

## Requirements and limitations

<div class="alert alert-danger">
The default component example runs on CPU with Python 3.11–3.14 and needs no
checkpoint, XPU, simulator or system driver changes. The optional full-policy
workflow is currently Linux/x86-64 only and uses a separate Python 3.11
environment plus git and uv. Native policy inference requires a supported
Intel GPU/XPU runtime; OpenVINO inference can use CPU instead.
The optional simulator additionally requires bash, curl, EGL, ImageMagick,
render-device access, and a separate legacy Python 3.10 environment.
That simulator environment is outside the default notebook's Python range and
must remain separate from the notebook and inference environments.
</div>

The default CPU example uses the repository's supported Python 3.11–3.14 range.
Python 3.11 is retained for the separate native environment because of the
upstream MMEngine/Triton-XPU compatibility constraints. The optional simulator
retains Python 3.10 for its existing Hydra 1.2/Matplotlib 3.5 dependency stack;
the notebook does not claim that stack supports Python 3.11–3.14.
Linux, EGL and these legacy dependencies are explicit simulator-only exceptions
for maintainers to assess, not an expansion of the repository's support matrix.

Full checkpoint downloads are approximately 37 GB. Plan for at least 100 GiB
of free disk for checkpoints, FP16/INT8 IRs, environments and outputs, and at least
64 GiB of system RAM for full export (more may be necessary). These are conservative
planning estimates, **not measured peak requirements or guarantees**. CPU export
temporarily materializes Qwen weights in FP32. Full simulator suites take hours;
start with one episode. No pre-converted full-policy IR is provided.

The default example is small; heavy downloads, installation, full export,
benchmarks and simulator runs remain explicit opt-ins. No GPU is required to
execute the default notebook. CPU full-policy inference is not performance-equivalent
to the historical GPU measurements. Kernel execution precision is selected per
device; FP16 IR means compressed weight storage, not FP16 execution everywhere.

## Licensing and responsible use

KAIROS source and the KAIROS, Qwen2.5-VL-7B and Wan2.1 model cards declare
Apache-2.0. Source-derived adapters and patch changes are attributed in
[third-party-programs.txt](../../licensing/third-party-programs.txt).
No model weights or simulator source are bundled.

The [LIBERO-Plus dataset](https://huggingface.co/datasets/Sylvest/LIBERO-plus)
declares MIT, but the pinned
[LIBERO-Plus code repository](https://github.com/sylvestf/LIBERO-plus) has no
verified license. **The dataset license must not be assumed to license the code.**
The missing declaration is a documented draft-review exception, not a notebook
execution blocker. Simulator installation and execution remain explicit opt-ins.
The pinned code's `README.md` and `setup.py` provide no license declaration,
and GitHub reports no repository license. This is an uncertainty, not a claim
that simulator use is prohibited. The original LIBERO project's MIT license
does not by itself establish permission for all LIBERO-Plus additions.
This exception does not grant permission or establish a code license. Obtain
clarification from the LIBERO-Plus maintainers if your permission is unclear.
No simulator source is redistributed by this notebook. Do not use generated
actions on a physical robot without independent safety validation.

Initial-state loading uses PyTorch's restricted `weights_only=True` loader
with a scoped NumPy allowlist for the official numeric arrays. Unexpected
pickle globals, object arrays, malformed shapes and nonfinite values are
rejected; there is no unrestricted-loading fallback.

## Installation Instructions

We recommend running the notebook in a virtual environment. Start Jupyter using
the [Installation Guide](../../README.md#-installation-guide). The first code cell
fetches the shared notebook helper and calls `setup_notebook_venv()`; the next cell
installs the small example's dependencies with `%pip`.

Read the platform and resource restrictions above before enabling the separate
full-policy or simulator environments. Never install GPU drivers from the notebook
or modify drivers on a shared host.

## Manual simulator setup and run

1. Prepare the KAIROS checkout and inference environment with
   `PREPARE_REPOSITORY=True` and `INSTALL_DEPENDENCIES=True` in section 2.
2. Review the simulator licensing note, then enable `INSTALL_SIMULATOR`
   and `DOWNLOAD_SIMULATOR_ASSETS`. Configure EGL/ImageMagick libraries.
3. Export FP16 models in section 3. For INT8 evaluation, also prepare the mixed
   deployment in section 6.
4. In section 8, choose `VARIANT`, the device, service port, EGL device, task count
   and trials. Set `SETUP_SIMULATOR_RUN=True` in the dedicated setup cell.
   It prepares paths and configuration **without launching episodes**.
5. Enable `RUN_SIMULATOR=True` in the separate launch cell when you want to run.
   Results are saved under `work/results/` and summarized by completed episodes.
   `RUN_INT8_SIMULATOR=True` runs the same settings with the mixed INT8 deployment.

Observation capture is optional. Setup and episode execution are separate manual
steps; the default notebook does not start a simulator or policy service.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/kairos-action-generation/README.md" />

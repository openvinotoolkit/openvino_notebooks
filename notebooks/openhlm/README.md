# OpenHLM with OpenVINO

[OpenHLM](https://github.com/OpenHLM-project/OpenHLM) ([paper](https://arxiv.org/abs/2606.22174)) is a vision-language-action
policy for the Unitree G1 humanoid robot, built on the pi0.5 architecture. A PaliGemma vision and language model reads
three camera images and a text prompt, and a smaller Gemma action expert turns random noise into a 50-step chunk of 34-dimensional actions with ten
flow-matching denoising steps.

This notebook converts the official 12-task OpenHLM checkpoint into OpenVINO IR, compares the OpenVINO outputs with
PyTorch, and measures how FP16, mixed inference precision and INT8 weight compression change the predicted actions on
recorded robot frames. It is a numerical conversion experiment: it does not evaluate task success, and its output must
not be used to control a robot.

## Notebook Contents

- Setup: a pinned clone of the OpenHLM source code, the checkpoint download from Hugging Face, and OpenHLM's
  Transformers patch, applied only to the copy in the notebook's virtual environment.
- PyTorch reference outputs on synthetic inputs and on recorded frames, computed before conversion so that the PyTorch
  model can be released before OpenVINO compiles.
- Conversion with `ov.convert_model` into two models: a *prefix* model that encodes the images and the prompt into a
  key-value cache once, and a *denoiser* model that reuses the cache in each of the ten denoising steps.
- Compilation with static shapes and an inference precision hint, an Euler sampling loop over the two compiled models,
  and a comparison with PyTorch.
- An evaluation of precision variants on frames from the public
  [OpenHLM-data](https://huggingface.co/datasets/OpenHLM/OpenHLM-data) set (`g1_HLM-12_full_teleop`, MIT license):
  - FP32, the default on every device;
  - mixed precision, which keeps precision-sensitive operations in FP32 (GPU);
  - FP16 (GPU);
  - optional INT8 weight compression with [NNCF](https://github.com/openvinotoolkit/nncf) that keeps the most
    sensitive weight groups in FP16 (GPU).

  [validation_manifest.json](validation_manifest.json) fixes 20 frames for each of the 12 tasks. The default run uses
  one frame per task on a GPU-equipped system and four distinct tasks on a CPU-only system. Set
  `SMOKE_FRAME_LIMIT = None` for all 12 smoke-test frames, or set `SAMPLES_PER_TASK` to 10 or 20 for the larger slices.
  A variant passes when every output is finite and, for every sampled task, the mean absolute error against recorded
  demonstration actions is within +2% of PyTorch FP32 and of OpenVINO FP32 on the same device.

## System Requirements

- Python 3.11 or 3.12. OpenHLM pins `numpy<2`, which has no wheel for newer Python versions.
- About 30 GiB of free disk space: the 7 GiB checkpoint, the 12.1 GiB FP32 IR, the notebook environment and, with
  `RUN_INT8`, a 3.8 GiB INT8 IR.
- About 20 GiB of free memory. The measured peak was about 16 GiB on CPU and 17 GiB on GPU, including the integrated
  GPU's buffers in system memory.
- Git, and network access to GitHub and Hugging Face.
- Tested on Linux with an Intel Core Ultra X7 358H processor (CPU and integrated Intel Arc B390 GPU). Windows, discrete
  GPUs, macOS and NPU were not tested.

From a clean environment with a fast network connection, the default GPU run took about 7 minutes, including package
installation and downloads. The default CPU smoke test took about 3 minutes with a cached IR on the tested processor,
excluding package installation and downloads. On a GPU-equipped system, set `SMOKE_FRAME_LIMIT = 4` before
computing the PyTorch reference to use the same slice with the CPU device.

## Validation Results

All 240 manifest frames, Intel Arc B390 GPU, OpenVINO 2026.5.1 and NNCF 3.5.0. The change is in the mean demonstration
error relative to PyTorch FP32 (mean 0.006802), with a paired 95% bootstrap interval over the finite frames. Times are
warm medians per frame, including transfers and ten denoising steps.

| Variant | Weights | Change (95% CI) | Worst task | Non-finite frames | s/frame | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| OpenVINO FP32 | 12.1 GiB | +0.000% | +0.000% | 0 | 1.05 | pass |
| Mixed precision | 12.1 GiB | +0.014% (−0.007, +0.049) | +0.169% | 0 | 0.31 | pass |
| FP16 | 12.1 GiB | +0.037% (−0.007, +0.104) | +0.350% | 1 | 0.28 | fail |
| INT8 weights, FP32 hint | 3.8 GiB | +0.093% (−0.21, +0.37) | +0.724% | 0 | 1.19 | pass |
| INT8 weights, mixed hint | 3.8 GiB | +0.552% (+0.18, +0.93) | +1.517% | 0 | 0.23 | pass |
| Checkpoint-native BF16 PyTorch | | +0.630% (+0.37, +0.98) | +2.412% | 0 | | fail |

- **FP32** matches PyTorch FP32 to within 0.0002 on every frame. On CPU, FP32 also passes on all 240 frames (within
  0.0001, 10.4 s per frame).
- **FP16** produces all-NaN actions on one frame, where the key-value cache of the last prefix layer becomes
  non-finite. **Mixed precision** keeps every operation except the weight MatMuls and the fused attention in FP32 and
  passes on every frame at 3.4 times the speed of FP32. Its largest difference from PyTorch FP32 is 0.15 on one frame.
- **INT8** uses NNCF symmetric per-channel weight-only compression and keeps the token embedding, the adaRMS modulation
  projections and the language-model attention projections in FP16. With the mixed hint, it passes on all 240 frames
  but fails on the 120-frame slice (`SAMPLES_PER_TASK = 10`, worst task +2.42%), so its margin is small. With OpenVINO
  2026.0, compressing every weight failed the gate (+2.0%, worst task +3.1%), mostly because of the token embedding,
  and INT8 weights with the plain FP16 hint failed (worst task +23.7%). Do not combine INT8 weights with the plain FP16
  hint. On CPU, with OpenVINO 2026.0, the plugin's default dynamic INT8 activation quantization added error, so the
  notebook offers INT8 on GPU only.
- With one frame per task, a single frame moves a task's error by several percent, so the default 12-frame smoke test
  cannot resolve a 2% budget for the INT8 variants and is not an accuracy claim.
- OpenVINO 2026.0 gave similar results: mixed precision +0.002% (worst task +0.016%) at 0.48 s per frame, INT8 with the
  FP32 hint +0.093% and with the mixed hint +0.831% (worst task +1.596%). In OpenVINO 2026.5, the GPU plugin fuses more
  RMS normalization and attention patterns into FP16 primitives, which is why `keep_sensitive_ops_fp32` rewrites the
  RMS normalization; check the mixed-precision results again with other OpenVINO versions.

Limits of this validation:

- The frames are the checkpoint's own training data; the public data set has no held-out split. With OpenVINO 2026.0,
  on 120 further frames from episodes outside the manifest, FP32, mixed precision and both passing INT8 variants passed
  again (worst INT8 task +1.29%). The INT8 weight groups were chosen on the manifest frames, so the INT8 result is
  optimistic.
- The demonstration error measures imitation, not task success or safety, and each frame uses one noise draw. Nine
  noise draws of OpenVINO FP32 change the overall error by up to 5.2%, so the 2% budget is meaningful only because every
  variant shares its noise draw with the reference.

## Licenses

The OpenHLM source code is Apache-2.0. The model and data cards state MIT, but the upstream NOTICE also applies the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms) to the PaliGemma-derived weights. The notebook downloads the
weights and the PaliGemma tokenizer from their original locations. Review these terms before use.

## Installation Instructions

The notebook installs its packages, including CPU PyTorch for the reference, into a notebook-specific virtual
environment. It also needs Git, and it clones the OpenHLM source code and downloads the checkpoint and data into its
workspace folder (`openhlm_models`, or the `OPENHLM_WORKDIR` environment variable).

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/openhlm/README.md" />

# Moonshine Streaming automatic speech recognition with OpenVINO

[Moonshine Streaming Medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium) is a 245M-parameter English automatic speech recognition (ASR) model. It combines a sliding-window encoder with an autoregressive decoder and is designed for low-latency, on-device transcription.

This tutorial downloads the pinned official Hugging Face checkpoint, optionally runs it with PyTorch XPU, converts it to a dynamic OpenVINO IR, and prints an offline whole-utterance transcript using growing decoder-prefix generation. It also demonstrates data-free NNCF INT8 weight-only compression.

"Streaming" is the model family name: this notebook does not implement live audio streaming or a decoder KV cache. The full encoder and decoder prefix are evaluated for every generated token. Medium is retained to match the validated checkpoint; its approximately 1 GB FP32 download and conversion require several GB of host RAM. Tiny and Small are lower-resource alternatives requiring separate export and accuracy validation.

## Notebook Contents

The tutorial covers:

1. License and evaluation-data prerequisites.
2. Package installation and source-model preparation.
3. Optional PyTorch XPU enablement and source-framework transcription.
4. Dynamic OpenVINO model export.
5. Growing-prefix OpenVINO inference.
6. OpenVINO device selection and dynamic/static fixed-forward latency benchmarks.
7. Optional LibriSpeech `test-clean` WER and PyTorch XPU logit validation.
8. Data-free NNCF INT8 weight-only compression, size comparison, and optional matched WER evaluation.
9. Dynamic execution considerations and explicitly labelled external reference measurements.

Device selection is not a guarantee that every device supports the model; compilation errors are surfaced directly. Fixed-forward benchmarks are not complete transcription latency or streaming response latency.

### License and data

- The [Moonshine Streaming Medium checkpoint](https://huggingface.co/moonshine-ai/moonshine-streaming-medium) is published under the [MIT license](https://huggingface.co/moonshine-ai/moonshine-streaming-medium).
- The optional evaluation corpus is [LibriSpeech](https://www.openslr.org/12/), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Installation Instructions

This is a self-contained example. Start it with Jupyter installed. The first code cell fetches repository helpers and sets up a notebook-specific virtual environment; the next cell installs dependencies into that environment. For the general setup, see the [OpenVINO Notebooks Installation Guide](../../README.md).

The optional PyTorch XPU checks require an Intel XPU-enabled PyTorch build and a system with `torch.xpu.is_available()` set to `True`. After the CPU installation, use the commented cell to install `torch==2.14.1+xpu` from the official XPU index. This explicit build replaces the CPU wheel. Restart the kernel, rerun from the first cell, then enable the desired checks.

Audio is decoded with SoundFile and `Audio(decode=False)`; the `datasets[audio]` extra and TorchCodec are not required.

WER and XPU checks are disabled by default. Benchmarks use two warmups and ten timed forwards; CI metadata reduces shapes and iteration counts. Cold checkpoint download and conversion can exceed five minutes. External 500-utterance WER and latency tables were measured separately with OpenVINO 2026.3.1 and are not promised outputs of a Run All execution.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/moonshine-streaming-asr/README.md" />

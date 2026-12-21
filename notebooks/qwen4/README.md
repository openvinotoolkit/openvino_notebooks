# Qwen4-35B-A3B with OpenVINO

Qwen4-35B-A3B is a vision-language mixture-of-experts model from the Qwen team. It has 35B parameters, but only about 3B of them are active for each token. The model understands text, images and video, and can think before answering.

This notebook shows how to download the [published INT4 OpenVINO model](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov) or export Qwen4-35B-A3B locally with [NNCF](https://github.com/openvinotoolkit/nncf) compression, then run it with [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) on CPU or GPU.

⚠️ **EXPERIMENTAL NOTEBOOK**

This model has not been fully validated with OpenVINO. Local export uses pinned development versions of Optimum Intel and Transformers.

## Notebook contents

The tutorial consists of the following steps:

1. Install the required packages.
2. Select the weight format (INT4, INT8 or FP16).
3. Download the preconverted OpenVINO model, or export the selected format to OpenVINO IR with Optimum Intel.
4. Generate text with OpenVINO GenAI.
5. Ask questions about images and compare two images.
6. Continue a conversation.
7. Describe a short video.
8. Try speculative decoding with the model's multi-token prediction (MTP) head. It is turned off by default.
9. Chat with the model about text, images and video in an interactive Gradio demo.

## Installation Instructions

This is a self-contained example that relies solely on its own code.

Use matching OpenVINO, OpenVINO Tokenizers, and OpenVINO GenAI nightlies from December 17, 2026 or later. These include native `qwen4_moe` support and support for the model's original chat template.

The notebook reuses an existing model folder. To pick up a newer Hub revision or replace an IR modified by an earlier notebook version, move the existing model folder aside before rerunning the download cell.

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to the [Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/qwen4/README.md" />

# Local tool calling with MiniCPM5 and OpenVINO

[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) is a mixture-of-experts language model with 15B parameters, 2.5B of which are active per token. This notebook runs it locally with OpenVINO GenAI and builds a small assistant that calls local Python functions and uses their results in the answer.

⚠️ **EXPERIMENTAL NOTEBOOK**

This notebook demonstrates a model that has not been fully validated with OpenVINO. It may be fully supported and validated in the future.

## Notebook contents

- Convert the model to OpenVINO format with [Optimum Intel](https://huggingface.co/docs/optimum-intel/openvino/export).
- Chat with the model, with thinking on or off.
- Run an assistant that calls two local tools (price lookup and calculator) and answers with their results.
- Try the assistant in a Gradio demo.
- Try the [DSpark draft model](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), and offload part of the expert weights on GPUs with little memory.
- Try Lookahead Expert Speculation (LES) with GPU offload for INT4, INT8 or FP16. Loading expert weights ahead of time may speed up generation.

## Installation Instructions

The notebook installs Optimum Intel from GitHub and OpenVINO Beta2 on x86-64 Windows and Linux. Other platforms use OpenVINO nightly packages without LES. Python 3.11 or newer is required. The original checkpoint is about 28 GB and the exported INT4 model about 16 GB.

To try LES, select GPU, set the offload ratio between 1% and 99%, enable **Use LES**, and leave DSpark off. The notebook downloads the published model in the selected precision and the shared [LES predictor](https://huggingface.co/OpenVINO/MiniCPM5-15B-A2.5B-int4-ov/blob/main/les_predictor.safetensors) instead of exporting the original checkpoint.

For details, please refer to the [Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md#-installation-guide).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/minicpm5-agent/README.md" />

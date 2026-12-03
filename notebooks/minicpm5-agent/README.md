# Local tool calling with MiniCPM5 and OpenVINO

[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) is a mixture-of-experts language model with 15B parameters, 2.5B of which are active per token. This notebook runs it locally with OpenVINO GenAI and builds a small assistant that calls local Python functions and uses their results in the answer.

⚠️ **EXPERIMENTAL NOTEBOOK**

This notebook demonstrates a model that has not been fully validated with OpenVINO. It may be fully supported and validated in the future.

## Notebook contents

- Convert the model to OpenVINO format with [Optimum Intel](https://huggingface.co/docs/optimum-intel/openvino/export).
- Chat with the model, with thinking on or off.
- Run an assistant that calls two local tools (price lookup and calculator) and answers with their results.
- Try the assistant in a Gradio demo.
- Optionally speed up generation with the [DSpark draft model](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), and offload part of the expert weights on GPUs with little memory.

## Installation Instructions

MiniCPM5 support is not in released packages yet, so the notebook installs Optimum Intel from GitHub and OpenVINO nightly packages. Python 3.11 or newer is required. The original checkpoint is about 28 GB and the INT4 model about 16 GB.

For details, please refer to the [Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md#-installation-guide).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/minicpm5-agent/README.md" />

# Muse Glimmer 1.5 30B multimodal reasoning with OpenVINO™

Muse Glimmer-30B is a dense multimodal model from Meta Superintelligence Lab designed for local agentic workloads. It combines a causal language model with a dedicated perception encoder and supports image understanding, video understanding, code generation, tool use, and controllable multi-step reasoning.

This tutorial demonstrates how to:

- run the preconverted Muse Glimmer 1.5 QAT INT4 model with the OpenVINO GenAI `VLMPipeline`;
- optionally select [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (1.0) for local conversion, video, and the Gradio demo;
- separate the model's ATEM reasoning channel from its final response;
- use visual coding to recreate a playable browser game from a reference image;
- generate a playable browser game from a text-only prompt;
- launch a multimodal Gradio chat that presents reasoning and answers separately.

The notebook defaults to the preconverted 1.5 QAT INT4 model, so local conversion is not needed. While the model repository is private, authenticate with `hf auth login` using an account that has access. For the optional 1.0 conversion path, use the Optimum Intel and Transformers versions installed in the notebook.

On Intel integrated GPUs, the 1.5 pipeline disables dynamic quantization as recommended by the model card. The optional DFlash-2 assistant requires access to a separate Hugging Face repository and uses greedy decoding.

## Installation Instructions

This is a self-contained example that relies solely on its own code.

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to the [Installation Guide](../../README.md#-installation-guide).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/muse-glimmer/README.md" />

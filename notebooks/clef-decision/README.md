# Structured Decisions with Cloudflare Clef and OpenVINO

This notebook demonstrates structured decisions over text, images, and video using [Cloudflare Clef](https://huggingface.co/Cloudflare/clef) models. The vision encoder, language backbone, and joint schema head all execute in OpenVINO. The model's Hugging Face processor prepares text, image, and video inputs, and NumPy handles the remaining preprocessing and postprocessing. PyTorch is retained for conversion, reference validation, and the processor, not neural-network inference in the decision function.

[Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) (9.4B) is the default model. [Clef](https://huggingface.co/Cloudflare/clef) (27B) can be selected from the model dropdown. Both are Apache-2.0 licensed and share the same architecture, processor, and reference code.

**Resources:** Clef-Flash needs about 40 GB of free disk space and a BF16-capable CPU with at least 32 GB RAM. Without CPU BF16 support, its FP32 fallback can require over 35 GiB. Clef needs about 110 GB of disk space; its FP32 fallback can require over 110 GiB. The optional INT4 model reduces memory use for inference only; producing it still requires the BF16 conversion path.

## Notebook Contents

- Select Clef-Flash or Clef, download the pinned checkpoint, and convert it to OpenVINO IR, including the vision encoder.
- Compile the three OpenVINO models on CPU and compare hidden states and decision probabilities with PyTorch for text, image, and video samples.
- Run typed decision requests on text, a photo, and a video clip.
- Optionally compress the language backbone to INT4 with NNCF and compare its decisions with the BF16 OpenVINO pipeline.
- Experiment with an interactive widget that accepts uploaded images.

![Sample photo used for the image decision request](https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/image/coco_bike.jpg)

## Generated Models

- `openvino_vision_model.xml` and `.bin`: the vision encoder, which converts one image or video frame group into vectors in the language model's embedding space.
- `openvino_language_model.xml` and `.bin`: the language backbone. It embeds the tokens, inserts the vision vectors at the image and video placeholder tokens, and applies multimodal rotary positions (M-RoPE).
- `openvino_schema_head.xml` and `.bin`: the joint schema head, including output embeddings.

The head accepts dynamic question/option spans for one record at a time, without padding. The separate `output_embeddings.safetensors` is a conversion intermediate, not a fourth IR model. Once all IR models exist, cached inference does not require that intermediate or the original backbone weights. The processor and pinned reference encoding code are still required; they also require the PyTorch and torchvision packages.

## Validation

Validation used Linux with an Intel Core Ultra 9 285, 125 GiB RAM, OpenVINO 2026.5.1, PyTorch 2.15.0+cpu, torchvision 0.29.2, Transformers 5.15.1, and Optimum Intel 2.4.0.

| Model | Checkpoint | Converted models | Peak memory (CPU BF16) | Run All after checkpoint download | Text / image / video latency |
|---|---|---|---|---|---|
| Clef-Flash, default | 19 GB | 20 GB | 25.2 GiB | 226 s | 7.2 / 20.0 / 30.5 s |
| Clef | 55 GB | 54 GB | 56.8 GiB through conversion and validation | 704 s in the earlier full run | 26.1 / 63.6 / 96.1 s |

These memory measurements assume a CPU with BF16 inference support. Without BF16 support, OpenVINO falls back to FP32, which can require over 35 GiB for Clef-Flash and over 110 GiB for Clef. The optional INT4 model reduces memory use for inference only; producing it still requires the BF16 conversion path.

Each sample was compared with the BF16 PyTorch reference. For Clef-Flash, maximum per-option probability differences were at most 0.0058 for text, 0.0013 for the image, and 0.0012 for the video. For Clef, they were at most 0.0047, 0.0005, and 0.0002. All answers matched the reference. Hidden states at image and video tokens are sensitive to small rounding differences in vision features, so image and video samples are checked by their decision probabilities.

The optional INT4 cell was validated with Clef-Flash. It created an 8.21 GiB copy and changed per-option probabilities by at most 0.043 compared with the BF16 OpenVINO pipeline, with every top answer unchanged.

Only CPU inference is validated. A local Intel integrated GPU test with Clef-Flash did not finish compiling after 40 minutes, so the notebook offers only CPU. Windows, macOS, NPU, and discrete GPU execution have not been validated.

## Installation Instructions

This is a self-contained example that relies solely on its own code.

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/clef-decision/README.md" />

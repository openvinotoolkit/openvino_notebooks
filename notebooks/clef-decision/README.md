# Structured Decisions with Cloudflare Clef and OpenVINO

This notebook demonstrates structured decisions over text, images, and video using [Cloudflare Clef](https://huggingface.co/Cloudflare/clef). The vision encoder, language backbone, and joint schema head all execute in OpenVINO. The model's Hugging Face processor prepares text, image, and video inputs, and NumPy handles the remaining preprocessing and postprocessing. PyTorch is retained for conversion, reference validation, and the processor, not neural-network inference in the decision function.

## Notebook Contents

- Download and convert the Clef 27B checkpoint, including its vision encoder.
- Compile the three OpenVINO models and compare hidden states and decision probabilities with PyTorch for text, image, and video samples.
- Run typed decision requests on text, a photo, and a video clip, and experiment with an interactive widget that accepts uploaded images.
- Optionally export a separate copy with INT4 language-backbone weights.

Allow at least 120 GB of free disk space for the approximately 55 GB checkpoint, converted models, and conversion intermediates. A machine with 128 GB RAM is recommended. Download and initial setup can exceed the usual five-minute notebook runtime guideline.

## Generated Models

- `openvino_vision_model.xml` and `.bin`: the vision encoder, which converts one image or video frame group into vectors in the language model's embedding space.
- `openvino_language_model.xml` and `.bin`: the language backbone. It embeds the tokens, inserts the vision vectors at the image and video placeholder tokens, and applies multimodal rotary positions (M-RoPE).
- `openvino_schema_head.xml` and `.bin`: the joint schema head, including output embeddings.

The head accepts dynamic question/option spans for one record at a time, without padding. The separate `output_embeddings.safetensors` is a conversion intermediate, not a fourth IR model. Once all IR models exist, cached inference does not require that intermediate or the original backbone weights. The processor and pinned reference encoding code are still required; they also require the PyTorch and torchvision packages.

## Validation

The full notebook, including environment setup, dependency installation, and a fresh conversion of all three models from the full checkpoint, passed through a real Jupyter kernel in 672 seconds on Linux with an Intel Core Ultra 9 285, 125 GiB RAM, OpenVINO 2026.5.0, PyTorch 2.15.0+cpu, torchvision 0.29.2, and Transformers 5.15.0. The FP32 backbone fallback can require over 110 GiB.

Each of the three samples was compared with the BF16 PyTorch model:

| Sample | Input tokens | Hidden-state cosine similarity | Maximum per-option probability difference | CPU BF16 latency after warm-up |
|---|---|---|---|---|
| Text (invoice) | 333 | 0.99954 | 0.0047 | 27.0 s |
| Image (`coco_bike.jpg`) | 801 | 0.97382 | 0.0005 | 64.2 s |
| Video (8 frames of `Coco Walking in Berkeley.mp4`) | 1221 | 0.93708 | 0.0002 | 98.6 s |

All answers matched PyTorch. Hidden states at image and video tokens are very sensitive to small rounding differences in the vision features. Diagnostics found that the OpenVINO vision encoder, converted from FP32 weights, matches PyTorch FP32 within 0.0002 relative error, yet even exact FP32 vision features reduce image hidden-state cosine similarity to about 0.98 against the BF16 reference. The notebook therefore checks image and video samples by their decision probabilities. A small random-weight model also verified that the OpenVINO pipeline, including NumPy M-RoPE positions, matches Transformers for images, videos, mixed image and video requests, and text-only requests. These are conversion checks, not a task-level accuracy benchmark. Cached runs do not repeat the PyTorch reference comparison.

The optional INT4 cell was also run. Its copy totals 17.6 GiB, and on the three samples its per-option probabilities differed from the BF16 PyTorch reference by at most 0.0086 with every answer unchanged.

## Installation Instructions

Clone the repository, create a virtual environment, and install Jupyter using the [installation guide](../../README.md). Open [clef-decision.ipynb](./clef-decision.ipynb) alongside its conversion helper. The notebook installs its own dependencies and imports Clef's Python reference implementation from a pinned Hugging Face revision.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/clef-decision/README.md" />
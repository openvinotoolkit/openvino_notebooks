# Convert and Optimize FastReID person re-identification with OpenVINO™

<p align="center" width="100%">
    <img width="80%" src="fast-reid.png" alt="Five person crops extracted from the sample video by the HOG people detector built into OpenCV">
</p>

Person re-identification (ReID) answers the question "have I seen this person before?". A ReID network turns a cropped
image of a person into a vector of numbers, an *embedding*, so that crops of the same person are close together (high
cosine similarity) and crops of different people are far apart. Embeddings are used to search a gallery of people
across cameras and to keep object IDs stable in multi-object trackers such as [BoT-SORT](https://github.com/NirAharon/BoT-SORT).

[FastReID](https://github.com/JDAI-CV/fast-reid) ([paper](https://arxiv.org/abs/2006.12056)) is an open-source ReID
toolbox. This tutorial converts one FastReID model, **SBS-R50** trained on
[Market-1501](https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html) (`configs/Market1501/sbs_R50.yml`,
checkpoint `market_sbs_R50.pth` from the FastReID model zoo), to OpenVINO IR and optimizes it with NNCF. The model is
a ResNet-50 backbone with non-local blocks, generalized-mean (GeM) pooling and a batch-normalization neck; it takes
`8×3×384×128` person crops (RGB, raw `0..255` — the network normalizes them itself) and returns `8×2048` embeddings
that must be L2-normalized before cosine similarity.

[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openvinotoolkit/openvino_notebooks/blob/2026.3/notebooks/fast-reid/fast-reid.ipynb)

## Notebook Contents

The [fast-reid.ipynb](fast-reid.ipynb) notebook is self-contained — it downloads the FastReID code and the
Market-1501 SBS-R50 checkpoint on first run — and follows these steps:

- Install prerequisites
- Download the FastReID code and checkpoint and build the PyTorch model
- Run the PyTorch model on public sample crops and use the embeddings for retrieval
- Convert the model to OpenVINO FP32 and FP16 IR and verify it against PyTorch
- Optimize the model with NNCF: INT8 post-training quantization, and INT8 weight-only
  quantization that needs no calibration data
- Compare the latency and throughput of all precisions with `benchmark_app`

## Installation Instructions

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start. For details,
please refer to the [Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md).

The FastReID code and the checkpoint are downloaded automatically on first run; nothing from them is stored in this
repository. The notebook is pinned to FastReID commit `c9bc3ce`. The five sample person crops are extracted at runtime
from `people-detection.mp4`, a person-detection sample video publicly hosted on the
[OpenVINO test data bucket](https://storage.openvinotoolkit.org/data/test_data/videos/people-detection.mp4), using
the HOG people detector built into OpenCV, so the default inputs do not come from a research-only dataset.

The model weights are **not redistributed** in this repository: the `market_sbs_R50.pth` checkpoint is fetched on
first run from the official FastReID model zoo and its SHA-256 checksum is verified before it is loaded. The
checkpoint was trained on the **Market-1501** dataset, and the optimization highlighted in the notebook is INT8
**weight-only** quantization (`nncf.compress_weights`), which needs no calibration dataset.

INT8 quantization is **optional**, not redistributed here, and calibrated on data you supply: set `REID_DATA` to a
folder of person crop images, or to a MOT17 `train` folder, which in that case is **used for quantization only** -
the notebook does not evaluate accuracy on MOT17 and shows no MOT17 image or metric. Without `REID_DATA`, INT8 is
calibrated on augmented copies of the sample crops, which lets the notebook run end to end; that INT8 model is
validated as an in-sample sanity check only, and its benchmark numbers are speed only. The weight-only quantized
models are unaffected, as they need no calibration data at all.

### Licenses

- FastReID code and model zoo: [Apache License 2.0](https://github.com/JDAI-CV/fast-reid/blob/master/LICENSE).
- Market-1501 (training data of the checkpoint): released for research use; check
  its terms before any commercial use.
- Sample video `people-detection.mp4`: publicly hosted OpenVINO test data from the
  [OpenVINO test data bucket](https://storage.openvinotoolkit.org/data/test_data/videos/people-detection.mp4).
- MOT17 (optional, supplied by you): [CC BY-NC-SA 3.0](https://motchallenge.net/data/MOT17/), non-commercial.

The notebook works on cropped images of whole bodies and does not perform face recognition or analyze demographics.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/fast-reid/README.md" />

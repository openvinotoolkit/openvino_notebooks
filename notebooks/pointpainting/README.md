# Semantic Segmentation for PointPainting with OpenVINO™

[PointPainting](https://arxiv.org/abs/1911.10150) fuses camera and LiDAR data for 3D object detection: a semantic segmentation network scores every
camera pixel, each LiDAR point is projected into the image and "painted" with the scores of its pixel, and a LiDAR detector runs on the painted point
cloud. The segmentation network runs on every camera frame and dominates the cost of the painting stage.

This notebook converts the DeepLabV3 segmentation model used by the [PointPainting implementation](https://github.com/Song-Jingyu/PointPainting), together
with the computation of the PointPainting class scores (background, bicycle, car, person), to OpenVINO and applies INT8 post-training quantization with
NNCF. Without labeled data, accuracy is estimated as the agreement of the OpenVINO FP16 and INT8 scores with the PyTorch scores on 8 frames of a single
static camera scene. Performance is measured as the time from a camera frame to the painting scores, including preprocessing, for PyTorch on CPU and
OpenVINO FP16 and INT8 on CPU, GPU or NPU.

## Notebook Contents

The tutorial consists of the following steps:

- Download a sample video with pedestrians, cyclists and cars and split it into calibration and validation frames.
- Load the [DeepLabV3](https://docs.pytorch.org/vision/stable/models/deeplabv3.html) model from torchvision (ResNet-101 backbone by default,
  MobileNetV3-Large as a faster option), with the same preprocessing as PointPainting (native frame resolution, ImageNet normalization).
- Convert the model, together with the upsampling and the PointPainting class scores, to OpenVINO IR with FP16 weights, so that the whole computation
  runs on the selected device.
- Compute and visualize PointPainting class scores.
- Quantize the network to INT8 with [NNCF](https://github.com/openvinotoolkit/nncf) post-training quantization, keeping the score computation at full
  precision.
- Check how closely the FP16 and INT8 models reproduce the PyTorch scores on the validation frames.
- Measure the time from a camera frame to the painting scores for PyTorch, OpenVINO FP16 and OpenVINO INT8.

LiDAR projection and the 3D detector are not part of this notebook.

### Models and data

- Model: [torchvision](https://github.com/pytorch/vision) `deeplabv3_resnet101` / `deeplabv3_mobilenet_v3_large` (BSD-3-Clause code), weights
  `COCO_WITH_VOC_LABELS_V1`, trained on a subset of [COCO](https://cocodataset.org/) with the 20 Pascal VOC categories.
- Data: [`person-bicycle-car-detection.mp4`](https://github.com/intel-iot-devkit/sample-videos) from Intel's sample videos,
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), downloaded from the OpenVINO storage.
- The PointPainting class reassignment follows `Painter.get_score` from the
  [PointPainting repository](https://github.com/Song-Jingyu/PointPainting) (MIT License).

<img src="https://github.com/user-attachments/assets/7110b151-f3f8-4d6e-ae5a-1d75e09b3602" width=800 alt="Parking-lot frame with PointPainting class overlay for PyTorch, OpenVINO FP16 and INT8">

## Installation Instructions

This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/pointpainting/README.md" />

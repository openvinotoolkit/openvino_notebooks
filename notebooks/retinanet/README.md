# Object Detection with RetinaNet and OpenVINO™

[RetinaNet](https://arxiv.org/abs/1708.02002) is a single-stage dense object detector combining a Feature Pyramid Network (FPN) backbone with Focal Loss to handle foreground-background class imbalance across scales. This tutorial demonstrates how to convert and run the TorchVision [`retinanet_resnet50_fpn_v2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.retinanet_resnet50_fpn_v2.html) model (trained on 80 COCO object categories, BSD-3-Clause license) with OpenVINO™ on **CPU**, **GPU**, and **NPU**.

To make RetinaNet exportable as a static-shape OpenVINO IR with low decode overhead, the notebook wraps the model with a fused pre-NMS global top-K decode head (`PreNMSRetinaNet`) and runs fast host-side per-class Non-Maximum Suppression (NMS) in NumPy.

## Notebook Contents

The tutorial consists of the following steps:

* Convert TorchVision RetinaNet ResNet50-FPN v2 to OpenVINO IR (FP16-compressed weights)
* Select an OpenVINO inference device (`CPU`, `GPU`, `NPU`, or `AUTO`). Selecting `NPU` exports an NPU-compatible IR (`axis=0` gather) instead of the GPU-optimized one
* Run COCO object detection on a sample image
* Run general COCO object detection on a sample street-scene video
* Launch an interactive Gradio demo supporting image and video detection with live device switching, confidence/NMS sliders, and COCO class filtering

## Installation Instructions

This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/retinanet/README.md" />

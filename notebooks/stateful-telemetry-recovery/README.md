# Stateful Telemetry Forecast Recovery

This notebook demonstrates how OpenVINO request state affects a small recurrent forecaster when synthetic sensor samples are missing. It compares keeping state, resetting state, and resetting then replaying a short valid window, with an uninterrupted sanity check and a genuine fault that begins during the gap.

## Notebook Contents

The notebook trains a small CPU PyTorch LSTM on deterministic periodic telemetry, exports its single-step graph, converts it with OpenVINO, and turns its explicit hidden/cell inputs and outputs into state variables. It reports false alarms and recovery samples across several gap lengths, then compares alarm latency on a regime-shift fault. No pretrained model or external dataset is used.

## Installation Instructions

Install OpenVINO, NumPy, Matplotlib, and CPU-only PyTorch in a virtual environment. For CPU PyTorch, use `pip install --index-url https://download.pytorch.org/whl/cpu torch`. Install these packages into the active Jupyter kernel environment; the notebook imports them directly and performs no downloads. For details on the repository environment, see the [Installation Guide](../../README.md#-installation-guide).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/stateful-telemetry-recovery/README.md" />

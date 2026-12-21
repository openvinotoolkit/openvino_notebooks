# OpenHLM with OpenVINO

This experimental notebook converts the official OpenHLM 12-task pi0.5
checkpoint into OpenVINO prefix and denoising models and compares their
synthetic-input outputs with PyTorch.

Run [openhlm.ipynb](openhlm.ipynb) in an isolated Python 3.11 environment.
Set `OPENHLM_WORKDIR` before starting Jupyter to choose where source,
checkpoint, and IR files are stored. The notebook pins the upstream code and
checkpoint revisions and applies OpenHLM's Transformers patch to the active
environment. Allow at least 30 GiB of free disk space and substantial RAM.
Review the upstream code, checkpoint, and component licenses before use.

On the tested CPU, the three-camera synthetic case had a maximum absolute error
of 0.0083 and mean absolute error of 0.0016. A masked-camera case had a maximum
error of 0.158 and mean error of 0.0035, so further accuracy analysis is
needed. These errors are on normalized model outputs, not physical actions.
GPU/NPU execution, task success, and latency on real observations have not
been validated. The notebook does not implement the complete G1 preprocessing
or postprocessing pipeline and must not be used to control a robot.

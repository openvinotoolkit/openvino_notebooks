<!--
Copyright (C) 2018-2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# RLDX-1.1 VLA policies with OpenVINO

_This work depends on [RLDX-1](https://github.com/RLWRLD/RLDX-1) (v1.1.0, commit 021f776)_.
The flow can be used with RLDX-1.1 models, for example `RLDX-1.1-FT-ROBOCASA`,
`RLDX-1.1-FT-GR1` and `RLDX-1.1-FT-LIBERO`.

For further details about the model, please refer to the [RLDX-1 repository](https://github.com/RLWRLD/RLDX-1).

The [rldx.ipynb](rldx.ipynb) notebook describes a step-by-step manual guide to export an RLDX-1.1 checkpoint
into an OpenVINO IR (`rldx.xml` + `rldx.bin`) and run OpenVINO inference on Intel GPU (`f16` with an
`f32` diffusion head) or CPU (`f32`). The same flow can be used for
the ROBOCASA, GR1 and LIBERO checkpoints, one IR directory per checkpoint.

## Files

- `rldx.ipynb` - the step-by-step guide (run the commands in a terminal from this folder).
- `setup.sh` - clones `RLDX-1` (pinned to `v1.1.0`) into `rldx_repo/` and installs `requirements.txt`.
- `requirements.txt` - pinned Python dependencies for Python 3.14.
- `rldx_ov.py` - export and inference for one OpenVINO IR.

## Quick start

```bash
./setup.sh
python -u rldx_ov.py --export --model /path/to/RLDX-1.1-FT-ROBOCASA --ir-dir ov_ir
python -u rldx_ov.py --model /path/to/RLDX-1.1-FT-ROBOCASA --ir-dir ov_ir --device GPU --precision f16
```

## References

- [RLDX-1 Technical Report](https://arxiv.org/abs/2605.03269)
- [RLDX-1 repository](https://github.com/RLWRLD/RLDX-1)
- [RLDX-1: A Dexterity-First Foundation Model for Robot Hands](https://www.rlwrld.ai/en/insight/blog/14)

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/rldx/README.md" />

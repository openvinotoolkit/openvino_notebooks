<!--
Copyright (C) 2018-2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Note
_This work depends on [OmniXtreme](https://github.com/Perkins729/OmniXtreme) (commit 6f2716d)_, which can be cited as:

```bibtex
@misc{wang2026omnixtreme,
      title={OmniXtreme: Breaking the Generality Barrier in High-Dynamic Humanoid Control},
      author={Yunshen Wang and Shaohang Zhu and Peiyuan Zhi and Yuhan Li and Jiaxin Li and Yong-Lu Li and Yuchen Xiao and Xingxing Wang and Baoxiong Jia and Siyuan Huang},
      year={2026},
      eprint={2602.23843},
      archivePrefix={arXiv},
      primaryClass={cs.RO}
}
```

For further details about the model, please refer to the [OmniXtreme repository](https://github.com/Perkins729/OmniXtreme) and the [project page](https://extreme-humanoid.github.io/).

The [omnixtreme.ipynb](omnixtreme.ipynb) notebook describes a step-by-step manual guide to run the OmniXtreme humanoid control policy in MuJoCo with OpenVINO.

## Installation Instructions

Follow the notebook's terminal setup instructions. For GPU FP16 inference, the [requirements file](requirements.txt) uses a tested OpenVINO nightly as the minimum version. The notebook also shows how to run without a GPU.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/omnixtreme/README.md" />

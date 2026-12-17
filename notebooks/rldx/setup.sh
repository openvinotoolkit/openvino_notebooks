#!/usr/bin/env bash
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Prepares `rldx_repo` for OpenVINO export and inference: clones the upstream
# RLDX-1 repository (pinned to tag v1.1.0 / commit 021f776) as is
# and installs the Python requirements.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$HERE/rldx_repo"
UPSTREAM_URL="https://github.com/RLWRLD/RLDX-1"
UPSTREAM_COMMIT="021f776"
REQUIREMENTS="$HERE/requirements.txt"

cd "$HERE"

# 1. Clone only if missing.
if [ -d "$REPO_DIR/.git" ]; then
  echo "rldx_repo already present, skipping clone."
else
  echo "Cloning $UPSTREAM_URL ..."
  git clone "$UPSTREAM_URL" "$REPO_DIR"
fi

# 2. Pin to the v1.1.0 release commit.
git -C "$REPO_DIR" checkout "$UPSTREAM_COMMIT"

# 3. Install CPU torch and torchvision from the PyTorch CPU wheel index.
python -m pip install --upgrade \
  torch==2.15.0 \
  torchvision==0.29.2 \
  --index-url https://download.pytorch.org/whl/cpu

# 4. Install the remaining Python requirements.
python -m pip install --upgrade -r "$REQUIREMENTS"

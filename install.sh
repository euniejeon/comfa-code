#!/usr/bin/env bash
# Installs RLinf at the tested commit, applies the ComFa patch and installs ComFa.
# Arguments are passed to the RLinf installer, e.g. --no-root.
set -euo pipefail

RLINF_COMMIT=4677808adb9caa5fc3eaddeed0d5e360ed66070a
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RLINF=$ROOT/third_party/RLinf

if [ ! -d "$RLINF" ]; then
  git clone https://github.com/RLinf/RLinf.git "$RLINF"
  git -C "$RLINF" checkout "$RLINF_COMMIT"
  git -C "$RLINF" apply "$ROOT/third_party/rlinf.patch"
fi

cd "$RLINF"
export UV_TORCH_BACKEND=${UV_TORCH_BACKEND:-cu128}
bash requirements/install.sh embodied --model openpi --env libero --torch 2.7.0 \
  --no-flash-attn "$@"
export PYTHONPATH=${PYTHONPATH:-}
source .venv/bin/activate
cd "$ROOT"
env -u UV_TORCH_BACKEND uv pip install --no-deps --index-strategy unsafe-best-match \
  -r requirements.txt
uv pip install --no-deps -e .

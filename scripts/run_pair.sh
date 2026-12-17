#!/usr/bin/env bash
# Pair A4 from CSVs. Keep Transformers 4 and 5 in separate environments.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${PYTHON:-python3.11}
unset PYTHONPATH PYTHONHOME
export USE_TF=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export AVITO_DECODER_HUB_CACHE="$HF_HOME/hub"
"$base" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,11), "Use Python 3.10 or 3.11"'
for role in encoder decoder; do
    dir=".venv-$role"
    req=requirements-train.txt
    if [[ $role == decoder ]]; then req=requirements-pair.txt; fi
    "$base" -m venv "$dir"
    py="$dir/bin/python"
    "$py" -m pip install --upgrade pip setuptools wheel typing-extensions
    "$py" -m pip install 'torch==2.7.1+cu118' 'nvidia-cuda-cupti-cu11==11.8.87' \
        --extra-index-url https://download.pytorch.org/whl/cu118
    "$py" -m pip install -r "$req"
    "$py" -m pip check
    lib=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    paths=$(printf '%s:' "$lib"/nvidia/*/lib "$lib/torch/lib")
    export LD_LIBRARY_PATH="$paths${LD_LIBRARY_PATH:-}"
    "$py" -c 'import torch, transformers; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required"; print(torch.cuda.get_device_name(), transformers.__version__)'
done
.venv-encoder/bin/python -u -m avito_price.from_csv "$@"

#!/bin/bash
# One-time setup on the Wahab LOGIN node (needs internet). Takes ~10-15 minutes.
#   bash scripts/setup_env.sh
# Creates a conda environment at $ENV_DIR (default ~/envs/halluc), then downloads
# the datasets and models into data/ and $HF_HOME (default ~/hf_cache, ~25 GB).
set -eo pipefail

ENV_DIR=${ENV_DIR:-$HOME/envs/halluc}
export HF_HOME=${HF_HOME:-$HOME/hf_cache}
cd "$(dirname "$0")/.."

echo "== free space where models will go ($HF_HOME needs ~25 GB):"
mkdir -p "$HF_HOME"; df -h "$HF_HOME" | tail -1

# 1. conda (installs Miniconda in your home folder if conda is not available)
if ! command -v conda >/dev/null 2>&1; then
  if [ ! -d "$HOME/miniconda3" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  fi
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi

# 2. environment (conda-forge only, so no Anaconda terms-of-service prompt)
if [ ! -d "$ENV_DIR" ]; then
  conda create -y -p "$ENV_DIR" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV_DIR"

# 3. packages. torch 2.6 + CUDA 12.4 works on both V100 and A100 GPUs.
#    If the job later says the NVIDIA driver is too old, reinstall torch with cu118 instead:
#    pip install --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. data and models
python scripts/prepare.py

echo
echo "== setup finished. Add these two lines to ~/.bashrc so jobs find the same paths:"
echo "export ENV_DIR=$ENV_DIR"
echo "export HF_HOME=$HF_HOME"

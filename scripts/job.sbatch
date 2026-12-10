#!/bin/bash
# GPU job for Wahab. Anything after the script name is passed to run.py.
#   sbatch scripts/job.sbatch --smoke        # quick check first (~10-20 min)
#   sbatch scripts/job.sbatch                # full experiment
#   sbatch -p high-gpu-mem scripts/job.sbatch   # same, on an A100 80GB node (faster, if you have access)
#SBATCH -J halluc-risk
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

ENV_DIR=${ENV_DIR:-$HOME/envs/halluc}
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate "$ENV_DIR"

export HF_HOME=${HF_HOME:-$HOME/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available(), '| transformers', transformers.__version__)"

python run.py "$@"
echo "finished at $(date)"

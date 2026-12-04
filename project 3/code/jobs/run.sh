#!/bin/bash
# Snellius job for any stage:
#     sbatch jobs/run.sh full prompting
#     sbatch jobs/run.sh full finetune --models qwen-0.5b-instruct
#     sbatch --time=12:00:00 jobs/run.sh full final
# Run it from the project3 folder (sbatch keeps the folder you submit from).
#SBATCH --job-name=nlp1-p3
#SBATCH --time=08:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

PROFILE=$1      # full or small
STAGE=$2        # data, prompting, finetune, paraphrase, final or all
shift 2         # everything after this is passed on to run.py (e.g. --models ...)

# ---- set these once ----------------------------------------------------------------------
VENV=${VENV:-$HOME/p3-venv}
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf_cache}
export P3_ADAPTERS_DIR=${P3_ADAPTERS_DIR:-/scratch-shared/$USER/p3-adapters/$PROFILE}
# Llama 3.2 is a gated model: accept the licence on huggingface.co and run `huggingface-cli login` once
# ------------------------------------------------------------------------------------------

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
date '+[%H:%M:%S-%d/%m/%y]'
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

python3 run.py --config "configs/$PROFILE.yaml" --stage "$STAGE" "$@"

date '+[%H:%M:%S-%d/%m/%y]'

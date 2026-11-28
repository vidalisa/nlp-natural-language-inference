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
VENV=${VENV:-$HOME/nlp1-student/.venv}                     # your virtual environment
export HF_HOME=${HF_HOME:-/projects/0/gusr0466/$USER/hf_cache}   # models are big: keep them off $HOME
export P3_ADAPTERS_DIR=${P3_ADAPTERS_DIR:-/projects/0/gusr0466/$USER/p3-adapters/$PROFILE}
# Llama 3.2 is a gated model: accept the licence on huggingface.co and run `huggingface-cli login` once
# ------------------------------------------------------------------------------------------

mkdir -p logs
date '+[%H:%M:%S-%d/%m/%y]'
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

python3 run.py --config "configs/$PROFILE.yaml" --stage "$STAGE" "$@"

date '+[%H:%M:%S-%d/%m/%y]'

#!/bin/bash
#SBATCH --job-name=argmining-train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm/train_%j.log
#SBATCH --error=outputs/slurm/train_%j.err

set -e

# Load modules (JeanZay specific — adjust as needed)
module purge
module load python/3.11.5

# Project root (set WORKDIR to your project path on JeanZay)
WORKDIR=${WORKDIR:-$WORK/ArgMining}
cd "$WORKDIR"

# Activate uv venv
source .venv/bin/activate

# HuggingFace cache — use $STORE for large model weights
export HF_HOME=${HF_HOME:-$STORE/huggingface}
export TRANSFORMERS_CACHE=$HF_HOME

# Config to use (can override: sbatch train_llama3_8b.slurm configs/experiments/other.yaml)
CONFIG=${1:-configs/experiments/llama3-8b-aaec-essay.yaml}

echo "Starting training with config: $CONFIG"
python scripts/train.py --config "$CONFIG"
echo "Training complete."

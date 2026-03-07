#!/bin/bash
#SBATCH --job-name=argmining-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm/eval_%j.log
#SBATCH --error=outputs/slurm/eval_%j.err

set -e

module purge
module load python/3.11.5

WORKDIR=${WORKDIR:-$WORK/ArgMining}
cd "$WORKDIR"

source .venv/bin/activate

export HF_HOME=${HF_HOME:-$STORE/huggingface}
export TRANSFORMERS_CACHE=$HF_HOME

CONFIG=${1:-configs/experiments/llama3-8b-aaec-essay.yaml}
MODEL_PATH=${2:-}

if [ -z "$MODEL_PATH" ]; then
    python scripts/evaluate.py --config "$CONFIG"
else
    python scripts/evaluate.py --config "$CONFIG" --model-path "$MODEL_PATH"
fi

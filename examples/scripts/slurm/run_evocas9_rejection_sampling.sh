#!/bin/bash
#SBATCH --job-name=evocas9_rejection_sampling
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=256G
#SBATCH --time=24:00:00
# Set --partition to your site's GPU partition(s), e.g. via `sbatch --partition=<name>`.
#SBATCH --requeue
# Site-specific node exclusions, if any, via: sbatch --exclude=<node[,node...]>
#SBATCH --output=logs/slurm/evocas9_rejection_sampling_%j.log
#SBATCH --error=logs/slurm/evocas9_rejection_sampling_%j.log

echo "=========================================="
echo "evocas9_rejection_sampling.py — 2000 samples per combo"
echo "=========================================="
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU')"
echo "=========================================="

eval "$(conda shell.bash hook)"
conda activate gpro

set -euo pipefail

# Override PROTO_LANGUAGE_DIR to point at your checkout; defaults to ~/proto-language.
cd "${PROTO_LANGUAGE_DIR:-$HOME/proto-language}"

echo "Python: $(which python)"
echo "Torch: $(python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())')"

mkdir -p logs/slurm

# 2000 samples × 3 temps × 2 top_ks = 12000 total sequences
python examples/scripts/evocas9_rejection_sampling.py \
    --n-samples 2000 \
    --batch-size 200 \
    --output cas9_rejection_sampling_2000_proposals.fasta \
    --verbose

echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="

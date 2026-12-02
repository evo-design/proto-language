#!/bin/bash
#SBATCH --job-name=proteinhunter_sweep
# Set --partition to your site's GPU partition(s), e.g. via `sbatch --partition=<name>`.
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --array=0-11
#SBATCH --output=logs/slurm/proteinhunter_sweep_%A_%a.out
#SBATCH --error=logs/slurm/proteinhunter_sweep_%A_%a.err
#SBATCH --requeue

# Define Arrays.
TOOLS=("boltz2" "chai1")
LENGTHS=(200 300 400 500 600 700)

# Map Array ID to Parameters
# Logic: We have 6 lengths per tool (2 tools x 6 lengths = 12 jobs, array 0-11).
# TOOL_IDX = ID / 6  (Integer division)
# LEN_IDX  = ID % 6  (Modulus)

TOOL_IDX=$((SLURM_ARRAY_TASK_ID / 6))
LEN_IDX=$((SLURM_ARRAY_TASK_ID % 6))

TOOL=${TOOLS[$TOOL_IDX]}
LENGTH=${LENGTHS[$LEN_IDX]}

echo "=========================================================="
echo "Job ID: ${SLURM_JOB_ID} | Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Configuration: Tool=${TOOL} | Length=${LENGTH}"
echo "=========================================================="

# Run Protein Hunter.
# Using --cycles 5 and --proposals 1 to keep it lightweight.
python examples/scripts/protein_hunter.py \
    --structure-tool $TOOL \
    --length $LENGTH \
    --cycles 5 \
    --proposals 1 \
    --output-dir ./outputs

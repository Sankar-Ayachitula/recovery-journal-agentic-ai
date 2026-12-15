#!/bin/bash
# Northeastern Explorer: merge the shards, judge every reply with the 32B model, make the figures
# and the judge-human agreement table. Run when the run jobs are done (or cancelled at your cutoff):
#   sbatch scripts/explorer_finish.sbatch
#SBATCH --job-name=rj-finish
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_finish_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load explorer 2>/dev/null || true
export PORT_BASE=$((20000 + SLURM_JOB_ID % 20000))
bash scripts/gpu_finish.sh

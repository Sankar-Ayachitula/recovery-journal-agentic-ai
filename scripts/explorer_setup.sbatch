#!/bin/bash
# Northeastern Explorer: one-time setup as a CPU batch job (no GPU needed; it only downloads
# Ollama, the models, Python and tau2-bench). Tell it the GPU the run jobs will get:
#   sbatch --export=ALL,GPUS=1,VRAM_GB=80 scripts/explorer_setup.sbatch      # A100 80 GB -> 32B, 4 workers
# The run jobs can wait on it:  --dependency=afterok:<setup job id>
#SBATCH --job-name=rj-setup
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=logs/slurm_setup_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load explorer 2>/dev/null || true      # sets the proxy compute nodes use to reach the internet
export PORT_BASE=$((20000 + SLURM_JOB_ID % 20000))
export OLLAMA_MODELS=/scratch/$USER/ollama-models
export TAU2_DIR=/scratch/$USER/tau2-bench
bash scripts/gpu_setup.sh

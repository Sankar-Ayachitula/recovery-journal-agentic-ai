#!/bin/bash
# Northeastern Explorer: one A100 80 GB per job, 4 workers per GPU (PARALLEL=4 in .gpu_env).
# The gpu partition allows 1 GPU per job, up to 8 hours and 4 running jobs, so the work is split
# over 4 jobs (16 workers). This is how the FP4 results were produced:
#   for k in 0 1 2 3; do sbatch --export=ALL,TOTAL=16,FIRST=$((k*4)) scripts/explorer_job.sbatch; done
# The 8B comparison, as 4 more jobs that start when slots free up:
#   for k in 0 1 2 3; do sbatch --export=ALL,TOTAL=16,FIRST=$((k*4)),RUN_MODEL=qwen3:8b scripts/explorer_job.sbatch; done
# (On H200s, 140 GB, setup picks 8 workers per GPU: use TOTAL=32 and FIRST=$((k*8)) with gpu:h200:1.)
# If a job stops (time limit, preemption), submit the same command again for that k: it resumes.
#SBATCH --job-name=rj-run
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100@80g
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load explorer 2>/dev/null || true      # sets the proxy compute nodes use to reach the internet
export PORT_BASE=$((20000 + SLURM_JOB_ID % 20000))   # own port, in case two jobs share a node
nvidia-smi -L
SKIP_FINISH=1 bash scripts/gpu_run.sh ${RUN_MODEL:-}

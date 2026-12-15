#!/bin/bash
# Template for a Slurm cluster (e.g. Northeastern Explorer). Check your cluster's
# partition names, GPU types and time limits first (sinfo; the cluster docs), then:
#   sbatch scripts/slurm_job.sbatch
# When the job hits its time limit, submit it again: every worker resumes where it stopped.
#SBATCH --job-name=recovery-journal
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load python/3.11     # uncomment / adjust if the cluster uses environment modules
[ -f .gpu_env ] || bash scripts/gpu_setup.sh   # first job only (run it once on a GPU node)
bash scripts/gpu_run.sh

#!/bin/bash
# NCSA DeltaAI: one node, 4 GH200 GPUs (96 GB each), one Ollama server per GPU,
# 6 workers per GPU = 24 workers. Submit from the repo folder:
#   sbatch --account=<your account> scripts/deltaai_job.sbatch
# (run `accounts` on DeltaAI to see your account name, like abcd-dtai-gh).
# If the job hits its time limit, submit it again: every worker resumes where it stopped.
#SBATCH --job-name=recovery-journal
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=200g
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load cray-python        # Python 3.11 (the venv was made from it in setup)
nvidia-smi -L
[ -f .gpu_env ] || bash scripts/gpu_setup.sh      # normally already done (see README)
bash scripts/gpu_run.sh

#!/usr/bin/env bash
#SBATCH --job-name=dccf-v2
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=dccf-v2-%A_%a.out

set -euo pipefail
repo="${DCCF_REPO:-${SLURM_SUBMIT_DIR:?Set DCCF_REPO or submit from the repository root}}"
cd "$repo"
bash experiments/hpc/check_env.sh --require-cuda
bash experiments/hpc/run_grid.sh "${1:?Pass the TSV grid file}"

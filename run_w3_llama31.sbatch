#!/usr/bin/env bash
#SBATCH --job-name=qkacl-w3
#SBATCH --partition=gpu_container
#SBATCH --account=g26a0039
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=qkacl-%j.out
#SBATCH --export=ALL

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the QKACL repository root}"
export QKACL_MODEL_PATH=/scratch_f/g26a0039/hf_models/llama31-8b

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-unknown}"
bash run.sh

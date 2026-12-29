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
export QKACL_SCRATCH_ROOT=/scratch_f/g26a0039/QKACL
export QKACL_OUTPUT_ROOT="$QKACL_SCRATCH_ROOT/results/llama31_8b_w3g128"
export QKACL_CACHE_ROOT="$QKACL_SCRATCH_ROOT/cache"
export QKACL_C4_TRAIN_FILE="$QKACL_SCRATCH_ROOT/datasets/c4-train.00000-of-01024.json.gz"
export HF_HOME="$QKACL_SCRATCH_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

mkdir -p "$QKACL_OUTPUT_ROOT" "$QKACL_CACHE_ROOT" "$(dirname "$QKACL_C4_TRAIN_FILE")" "$HF_HOME"
if [[ ! -d "$QKACL_OUTPUT_ROOT/seed42" && -d "$SLURM_SUBMIT_DIR/results/llama31_8b_w3g128" ]]; then
    cp -a "$SLURM_SUBMIT_DIR/results/llama31_8b_w3g128/." "$QKACL_OUTPUT_ROOT/"
fi

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-unknown}"
bash run.sh

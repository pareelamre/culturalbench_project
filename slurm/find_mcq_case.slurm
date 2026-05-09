#!/bin/bash
#SBATCH --job-name=cb_find_mcq_case
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

cd $SLURM_SUBMIT_DIR
mkdir -p logs outputs

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load python/3.10 2>/dev/null || true
  module load cuda/12.1 2>/dev/null || true
fi

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$SLURM_SUBMIT_DIR

python scripts/find_mcq_case.py \
    --config configs/config.yaml \
    --checkpoint checkpoints/lora_mcq_42_20260119_001531/mcq \
    --country US \
    --error_type missing_cultural_fact \
    --output outputs/mcq_case_us_missing.json \
    --batch_size 8 \
    --seed 42

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

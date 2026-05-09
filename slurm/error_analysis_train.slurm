#!/bin/bash
#SBATCH --job-name=cb_error_analysis_train
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - Train-set error analysis (MCQ + SAQ)
# =============================================================================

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

# source venv/bin/activate  # if created via slurm/setup_env.sh

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$SLURM_SUBMIT_DIR

python scripts/error_analysis_train.py \
    --config configs/config.yaml \
    --mcq_checkpoint checkpoints/lora_mcq_42_20260119_001531/mcq \
    --saq_checkpoint checkpoints/lora_saq_42_20260119_001531/saq \
    --batch_size 8 \
    --seed 42

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

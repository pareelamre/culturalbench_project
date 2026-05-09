#!/bin/bash
#SBATCH --job-name=cb_sc_samples_mcq
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - Collect SC Samples for LoRA MCQ (GPU)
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

# source venv/bin/activate  # if you created one via slurm/setup_env.sh

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$SLURM_SUBMIT_DIR

python scripts/collect_sc_samples.py \
    --checkpoint checkpoints/lora_mcq_42_20260119_001531/mcq \
    --data data/train_dataset_mcq.csv \
    --config configs/config.yaml \
    --output outputs/sc_samples_lora_mcq.jsonl \
    --max_items 100 \
    --sc_samples 5 \
    --sc_temperature 0.7 \
    --seed 42 \
    --stop_on_failure

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

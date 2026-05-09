#!/bin/bash
#SBATCH --job-name=cb_lora_sc_mcq
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - LoRA + Self-Consistency on MCQ Task
# Note: Longer time limit due to multiple inference passes
# =============================================================================

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

cd $SLURM_SUBMIT_DIR
mkdir -p logs

module purge
module load python/3.10
module load cuda/12.1

# source venv/bin/activate

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

echo "Starting LoRA MCQ training with Self-Consistency..."

python scripts/run_experiment.py \
    --method lora \
    --task mcq \
    --config configs/experiment_config.yaml \
    --epochs 3 \
    --lora_r 16 \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --seed 42 \
    --self_consistency \
    --sc_samples 5 \
    --sc_temperature 0.7 \
    --generate_submission

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

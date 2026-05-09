#!/bin/bash
#SBATCH --job-name=cb_lora_saq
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
# CulturalBench - LoRA Training on SAQ Task
# =============================================================================

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

cd $SLURM_SUBMIT_DIR
mkdir -p logs

# Load modules
module purge
module load python/3.10
module load cuda/12.1

# Activate environment
# source venv/bin/activate
# conda activate culturalbench

# Environment variables
export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

# Run training
echo "Starting LoRA SAQ training..."

python scripts/run_experiment.py \
    --method lora \
    --task saq \
    --config configs/experiment_config.yaml \
    --epochs 3 \
    --lora_r 16 \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --seed 42 \
    --generate_submission

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

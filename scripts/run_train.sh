#!/bin/bash
#SBATCH --job-name=culturalbench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# ============================================
# CulturalBench Training Job Script
# ============================================
# Adjust the SBATCH parameters above based on your cluster's configuration.
# Common partitions: gpu, gpu-long, a100, v100, etc.

# Exit on error
set -e

# Print job info
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "============================================"

# Load modules (adjust based on your cluster)
# module load python/3.10
# module load cuda/12.1
# module load cudnn/8.9

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate culturalbench

# Create logs directory
mkdir -p logs

# Set environment variables
export TRANSFORMERS_CACHE="./cache/transformers"
export HF_HOME="./cache/huggingface"
export WANDB_MODE="offline"  # Set to "online" if you have W&B configured

# Print GPU info
echo "GPU Info:"
nvidia-smi

# Parse command line arguments
TASK=${1:-mcq}
EPOCHS=${2:-3}
BATCH_SIZE=${3:-4}
LORA_R=${4:-16}

echo "============================================"
echo "Training Configuration:"
echo "  Task: $TASK"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  LoRA Rank: $LORA_R"
echo "============================================"

# Run training
python scripts/train.py \
    --task $TASK \
    --config configs/config.yaml \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lora_r $LORA_R \
    --seed 42

echo "============================================"
echo "Training complete!"
echo "End time: $(date)"
echo "============================================"

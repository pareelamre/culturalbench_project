#!/bin/bash
#SBATCH --job-name=cb_full_ft
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - Full Fine-Tuning
# Requires high-memory GPU (A100 80GB recommended)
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

# HuggingFace Authentication
if [ -f "$HOME/.huggingface/token" ]; then
    export HF_TOKEN=$(cat $HOME/.huggingface/token)
elif [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat $HOME/.cache/huggingface/token)
fi

# Parameters
TASK=${TASK:-mcq}
EPOCHS=${EPOCHS:-3}
SEED=${SEED:-42}

echo "Task: $TASK"
echo "Epochs: $EPOCHS"
echo "=========================================="

python scripts/run_experiment.py \
    --method full_finetune \
    --task $TASK \
    --config configs/experiment_config.yaml \
    --epochs $EPOCHS \
    --batch_size 1 \
    --learning_rate 1e-5 \
    --seed $SEED \
    --generate_submission

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="
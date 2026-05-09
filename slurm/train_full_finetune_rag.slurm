#!/bin/bash
#SBATCH --job-name=cb_full_ft_rag
#SBATCH --partition=capella
#SBATCH --account=p_scads_lv_llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - Full Fine-Tuning on RAG-augmented datasets
# Requires high-memory GPU (A100 80GB recommended)
# =============================================================================
#
# Usage:
#   sbatch slurm/train_full_finetune_rag.slurm
#   sbatch --export=TASK=saq,EPOCHS=3,LEARNING_RATE=1e-5 slurm/train_full_finetune_rag.slurm
#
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

TASK=${TASK:-mcq}
EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-1}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
SEED=${SEED:-42}
CONFIG=${CONFIG:-configs/rag_lora_config.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-}

echo "Configuration:"
echo "  Method: full_finetune"
echo "  Task: $TASK"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Seed: $SEED"
echo "  Config: $CONFIG"
echo "  Output Dir: ${OUTPUT_DIR:-<auto>}"
echo "=========================================="

OUTPUT_FLAG=""
if [ -n "$OUTPUT_DIR" ]; then
    OUTPUT_FLAG="--output_dir $OUTPUT_DIR"
fi

python scripts/train_rag.py \
    --method full_finetune \
    --task $TASK \
    --config $CONFIG \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --seed $SEED \
    $OUTPUT_FLAG

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

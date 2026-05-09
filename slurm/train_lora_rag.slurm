#!/bin/bash
#SBATCH --job-name=cb_lora_rag
#SBATCH --partition=capella
#SBATCH --account=p_scads_lv_llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# =============================================================================
# CulturalBench - LoRA Training on RAG-augmented datasets
# =============================================================================
#
# Usage:
#   sbatch slurm/train_lora_rag.slurm
#   sbatch --export=TASK=mcq slurm/train_lora_rag.slurm
#   sbatch --export=TASK=saq slurm/train_lora_rag.slurm
#   sbatch --export=TASK=both,EPOCHS=3,BATCH_SIZE=4,LORA_R=16,LEARNING_RATE=2e-4 slurm/train_lora_rag.slurm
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
# conda activate culturalbench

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

METHOD=${METHOD:-lora}
TASK=${TASK:-both}
EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-4}
LORA_R=${LORA_R:-16}
LEARNING_RATE=${LEARNING_RATE:-2e-4}
SEED=${SEED:-42}
CONFIG=${CONFIG:-configs/rag_lora_config.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-}

echo "Configuration:"
echo "  Method: $METHOD"
echo "  Task: $TASK"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  LoRA Rank: $LORA_R"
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
    --method $METHOD \
    --task $TASK \
    --config $CONFIG \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --lora_r $LORA_R \
    --seed $SEED \
    $OUTPUT_FLAG

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

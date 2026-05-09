#!/bin/bash
#SBATCH --job-name=cb_rag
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
# CulturalBench - RAG Inference with Wikivoyage
# =============================================================================
#
# Usage:
#   sbatch --export=MCQ_CKPT=./checkpoints/full_finetune_mcq_*/mcq,SAQ_CKPT=./checkpoints/full_finetune_saq_*/saq slurm/run_rag.slurm
#   sbatch --export=MCQ_CKPT=./checkpoints/lora_rag_42_*/mcq,SAQ_CKPT=./checkpoints/lora_rag_42_*/saq,OUTPUT_DIR=./submissions/lora_rag slurm/run_rag.slurm
#
# Required files:
#   - rag_data/faiss_e5.index (your existing FAISS index)
#   - rag_data/wikivoyage_passages.json (run prepare_wikivoyage.py first)
#
# =============================================================================

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

cd $SLURM_SUBMIT_DIR
mkdir -p logs submissions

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
MCQ_CKPT=${MCQ_CKPT:-$(ls -d checkpoints/full_finetune_mcq_42_20260117_152950/mcq 2>/dev/null | head -1)}
SAQ_CKPT=${SAQ_CKPT:-$(ls -d checkpoints/full_finetune_saq_42_20260117_152951/saq 2>/dev/null | head -1)}
FAISS_INDEX=${FAISS_INDEX:-./rag_data/faiss_e5.index}
WIKIVOYAGE=${WIKIVOYAGE:-./rag_data/wikivoyage_passages.json}
TOP_K=${TOP_K:-5}
MAX_CONTEXT=${MAX_CONTEXT:-1500}
TASK=${TASK:-both}
OUTPUT_DIR=${OUTPUT_DIR:-./submissions/lora_rag}


echo "Configuration:"
echo "  MCQ Checkpoint: $MCQ_CKPT"
echo "  SAQ Checkpoint: $SAQ_CKPT"
echo "  FAISS Index: $FAISS_INDEX"
echo "  Wikivoyage: $WIKIVOYAGE"
echo "  Top-K: $TOP_K"
echo "  Max Context: $MAX_CONTEXT"
echo "  Task: $TASK"
echo "  Output Dir: $OUTPUT_DIR"
echo "=========================================="

# Check files exist
if [ ! -f "$FAISS_INDEX" ]; then
    echo "ERROR: FAISS index not found at $FAISS_INDEX"
    exit 1
fi

if [ ! -f "$WIKIVOYAGE" ]; then
    echo "ERROR: Wikivoyage passages not found at $WIKIVOYAGE"
    exit 1
fi

# Run RAG inference
mkdir -p "$OUTPUT_DIR"
python scripts/run_rag_inference.py \
    --mcq_checkpoint $MCQ_CKPT \
    --saq_checkpoint $SAQ_CKPT \
    --faiss_index $FAISS_INDEX \
    --wikivoyage $WIKIVOYAGE \
    --top_k $TOP_K \
    --max_context $MAX_CONTEXT \
    --task $TASK \
    --output_dir $OUTPUT_DIR

echo "=========================================="
echo "Results saved to $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

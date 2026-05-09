#!/bin/bash
#SBATCH --job-name=cb_rag_pre_saq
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
# CulturalBench - Static RAG Precompute (SAQ)
# =============================================================================
#
# Usage:
#   sbatch slurm/precompute_rag_saq.slurm
#   sbatch --export=TOP_K=5,MAX_CONTEXT=1500 slurm/precompute_rag_saq.slurm
#   sbatch --export=OVERWRITE=1 slurm/precompute_rag_saq.slurm
#   sbatch --export=SPLIT=test slurm/precompute_rag_saq.slurm
#   sbatch --export=INPUT=data/test_dataset_saq.csv,OUTPUT=data/test_dataset_saq_rag.csv slurm/precompute_rag_saq.slurm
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

# Parameters
SPLIT=${SPLIT:-train}
if [ "$SPLIT" = "test" ]; then
    DEFAULT_INPUT=data/test_dataset_saq.csv
    DEFAULT_OUTPUT=data/test_dataset_saq_rag.csv
else
    DEFAULT_INPUT=data/train_dataset_saq.csv
    DEFAULT_OUTPUT=data/train_dataset_saq_rag.csv
fi
INPUT=${INPUT:-$DEFAULT_INPUT}
OUTPUT=${OUTPUT:-$DEFAULT_OUTPUT}
FAISS_INDEX=${FAISS_INDEX:-rag_data/faiss_e5.index}
WIKIVOYAGE=${WIKIVOYAGE:-rag_data/wikivoyage_passages.json}
TOP_K=${TOP_K:-5}
MAX_CONTEXT=${MAX_CONTEXT:-1500}
OVERWRITE=${OVERWRITE:-1}

echo "Configuration:"
echo "  Input: $INPUT"
echo "  Output: $OUTPUT"
echo "  FAISS Index: $FAISS_INDEX"
echo "  Wikivoyage: $WIKIVOYAGE"
echo "  Top-K: $TOP_K"
echo "  Max Context: $MAX_CONTEXT"
echo "  Overwrite: $OVERWRITE"
echo "=========================================="

if [ ! -f "$FAISS_INDEX" ]; then
    echo "ERROR: FAISS index not found at $FAISS_INDEX"
    exit 1
fi

if [ ! -f "$WIKIVOYAGE" ]; then
    echo "ERROR: Wikivoyage passages not found at $WIKIVOYAGE"
    exit 1
fi

OVERWRITE_FLAG=""
if [ "$OVERWRITE" = "1" ]; then
    OVERWRITE_FLAG="--overwrite"
fi

python scripts/precompute_rag_context.py \
    --task saq \
    --input $INPUT \
    --output $OUTPUT \
    --faiss_index $FAISS_INDEX \
    --wikivoyage $WIKIVOYAGE \
    --top_k $TOP_K \
    --max_context $MAX_CONTEXT \
    $OVERWRITE_FLAG

echo "=========================================="
echo "Saved: $OUTPUT"
echo "End Time: $(date)"
echo "=========================================="

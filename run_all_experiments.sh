#!/bin/bash
# =============================================================================
# CulturalBench Research - Experiment Runner
# =============================================================================
# 
# Usage:
#   ./run_all_experiments.sh [OPTIONS]
#
# Options:
#   --debug         Run in debug mode (small data subset)
#   --quick         Quick experiments (1 epoch each)
#   --methods-only  Only compare training methods
#   --sc-only       Only run self-consistency ablation
#
# =============================================================================

set -e

# Configuration
SEED=42
EPOCHS=3
CONFIG="configs/experiment_config.yaml"
OUTPUT_BASE="./experiment_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${OUTPUT_BASE}/${TIMESTAMP}"

# Parse arguments
DEBUG_FLAG=""
QUICK_FLAG=""
RUN_METHODS=true
RUN_SC=true

for arg in "$@"; do
    case $arg in
        --debug)
            DEBUG_FLAG="--debug"
            echo "🔍 Debug mode enabled"
            ;;
        --quick)
            EPOCHS=1
            echo "⚡ Quick mode: 1 epoch"
            ;;
        --methods-only)
            RUN_SC=false
            echo "📊 Running method comparison only"
            ;;
        --sc-only)
            RUN_METHODS=false
            echo "📊 Running self-consistency ablation only"
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"
mkdir -p "./submissions"

echo "=============================================="
echo "CulturalBench Research Experiments"
echo "=============================================="
echo "Output directory: $OUTPUT_DIR"
echo "Epochs: $EPOCHS"
echo "Seed: $SEED"
echo "=============================================="

# =============================================================================
# Function: Run single experiment
# =============================================================================
run_experiment() {
    local method=$1
    local task=$2
    local extra_args=$3
    local exp_name="${method}_${task}"
    
    echo ""
    echo ">>> Running: $exp_name $extra_args"
    echo "-------------------------------------------"
    
    python scripts/run_experiment.py \
        --method "$method" \
        --task "$task" \
        --config "$CONFIG" \
        --epochs "$EPOCHS" \
        --seed "$SEED" \
        --output_dir "${OUTPUT_DIR}/${exp_name}" \
        --generate_submission \
        $DEBUG_FLAG \
        $extra_args
    
    echo "<<< Completed: $exp_name"
}

# =============================================================================
# Part 1: Training Method Comparison
# =============================================================================
if [ "$RUN_METHODS" = true ]; then
    echo ""
    echo "=============================================="
    echo "Part 1: Training Method Comparison"
    echo "=============================================="
    
    # LoRA (default)
    run_experiment "lora" "mcq" "--lora_r 16"
    run_experiment "lora" "saq" "--lora_r 16"
    
    # Prompt Tuning
    run_experiment "prompt_tuning" "mcq" "--num_virtual_tokens 20"
    run_experiment "prompt_tuning" "saq" "--num_virtual_tokens 20"
    
    # Prefix Tuning
    run_experiment "prefix_tuning" "mcq" "--num_virtual_tokens 30"
    run_experiment "prefix_tuning" "saq" "--num_virtual_tokens 30"
    
    # (IA)³
    run_experiment "ia3" "mcq" ""
    run_experiment "ia3" "saq" ""
fi

# =============================================================================
# Part 2: LoRA Rank Ablation
# =============================================================================
if [ "$RUN_METHODS" = true ]; then
    echo ""
    echo "=============================================="
    echo "Part 2: LoRA Rank Ablation"
    echo "=============================================="
    
    for rank in 4 8 16 32; do
        run_experiment "lora" "mcq" "--lora_r $rank"
    done
fi

# =============================================================================
# Part 3: Self-Consistency Ablation
# =============================================================================
if [ "$RUN_SC" = true ]; then
    echo ""
    echo "=============================================="
    echo "Part 3: Self-Consistency Ablation"
    echo "=============================================="
    
    # Greedy baseline
    run_experiment "lora" "mcq" "--lora_r 16"
    
    # Self-consistency with different sample counts
    for samples in 3 5 7; do
        exp_name="lora_mcq_sc${samples}"
        echo ""
        echo ">>> Running: $exp_name"
        
        python scripts/run_experiment.py \
            --method lora \
            --task mcq \
            --config "$CONFIG" \
            --epochs "$EPOCHS" \
            --seed "$SEED" \
            --output_dir "${OUTPUT_DIR}/${exp_name}" \
            --generate_submission \
            --self_consistency \
            --sc_samples "$samples" \
            --lora_r 16 \
            $DEBUG_FLAG
        
        echo "<<< Completed: $exp_name"
    done
fi

# =============================================================================
# Collect Results
# =============================================================================
echo ""
echo "=============================================="
echo "Collecting Results"
echo "=============================================="

# Create results summary
python -c "
import os
import json
import pandas as pd
from pathlib import Path

results = []
output_dir = '${OUTPUT_DIR}'

for exp_dir in Path(output_dir).iterdir():
    if not exp_dir.is_dir():
        continue
    for task_dir in exp_dir.iterdir():
        if not task_dir.is_dir():
            continue
        info_path = task_dir / 'experiment_info.json'
        if info_path.exists():
            with open(info_path) as f:
                info = json.load(f)
            results.append({
                'experiment': exp_dir.name,
                'task': task_dir.name,
                **info
            })

if results:
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, 'all_results.csv'), index=False)
    print('Results saved to', os.path.join(output_dir, 'all_results.csv'))
    print(df.to_string())
else:
    print('No results found')
"

# =============================================================================
# Create Final Submission
# =============================================================================
echo ""
echo "=============================================="
echo "Creating Final Submission"
echo "=============================================="

# Find best MCQ and SAQ submissions (use LoRA by default)
MCQ_CKPT="${OUTPUT_DIR}/lora_mcq/mcq"
SAQ_CKPT="${OUTPUT_DIR}/lora_saq/saq"

if [ -d "$MCQ_CKPT" ] && [ -d "$SAQ_CKPT" ]; then
    python scripts/generate_submission.py \
        --mcq_checkpoint "$MCQ_CKPT" \
        --saq_checkpoint "$SAQ_CKPT" \
        --task both \
        --output_dir "./submissions" \
        $DEBUG_FLAG
else
    echo "⚠️  Checkpoints not found. Using latest submissions."
fi

echo ""
echo "=============================================="
echo "All Experiments Complete!"
echo "=============================================="
echo "Results: ${OUTPUT_DIR}"
echo "Submissions: ./submissions/"
echo "=============================================="

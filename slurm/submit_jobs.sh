#!/bin/bash
# =============================================================================
# CulturalBench - Submit Jobs to SLURM Cluster
# =============================================================================
#
# Usage:
#   ./slurm/submit_jobs.sh                    # Submit all experiments
#   ./slurm/submit_jobs.sh --methods-only     # Only method comparison
#   ./slurm/submit_jobs.sh --lora-only        # Only LoRA experiments
#   ./slurm/submit_jobs.sh --dry-run          # Show commands without submitting
#
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Create logs directory
mkdir -p logs

# Parse arguments
DRY_RUN=false
RUN_METHODS=true
RUN_LORA_ABLATION=true
RUN_SC_ABLATION=true
LORA_ONLY=false

for arg in "$@"; do
    case $arg in
        --dry-run)
            DRY_RUN=true
            ;;
        --methods-only)
            RUN_LORA_ABLATION=false
            RUN_SC_ABLATION=false
            ;;
        --lora-only)
            LORA_ONLY=true
            RUN_METHODS=false
            RUN_LORA_ABLATION=false
            RUN_SC_ABLATION=false
            ;;
        --help)
            echo "Usage: $0 [--dry-run] [--methods-only] [--lora-only]"
            exit 0
            ;;
    esac
done

submit_job() {
    local vars=$1
    local name=$2
    
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] sbatch --export=$vars --job-name=$name slurm/train_template.slurm"
    else
        echo "Submitting: $name"
        sbatch --export="$vars" --job-name="$name" slurm/train_template.slurm
    fi
}

echo "=============================================="
echo "CulturalBench SLURM Job Submission"
echo "=============================================="
echo "Project: $PROJECT_DIR"
echo "Dry Run: $DRY_RUN"
echo "=============================================="

# =============================================================================
# LoRA Only (quick submission)
# =============================================================================
if [ "$LORA_ONLY" = true ]; then
    echo ""
    echo "--- LoRA Experiments ---"
    submit_job "METHOD=lora,TASK=mcq,EPOCHS=3,LORA_R=16" "cb_lora_mcq"
    submit_job "METHOD=lora,TASK=saq,EPOCHS=3,LORA_R=16" "cb_lora_saq"
    echo ""
    echo "Submitted 2 jobs"
    exit 0
fi

# =============================================================================
# Part 1: Method Comparison
# =============================================================================
if [ "$RUN_METHODS" = true ]; then
    echo ""
    echo "--- Part 1: Method Comparison ---"
    
    # LoRA
    submit_job "METHOD=lora,TASK=mcq,EPOCHS=3,LORA_R=16" "cb_lora_mcq"
    submit_job "METHOD=lora,TASK=saq,EPOCHS=3,LORA_R=16" "cb_lora_saq"
    
    # Prompt Tuning
    submit_job "METHOD=prompt_tuning,TASK=mcq,EPOCHS=5,NUM_VT=20" "cb_prompt_mcq"
    submit_job "METHOD=prompt_tuning,TASK=saq,EPOCHS=5,NUM_VT=20" "cb_prompt_saq"
    
    # Prefix Tuning
    submit_job "METHOD=prefix_tuning,TASK=mcq,EPOCHS=5,NUM_VT=30" "cb_prefix_mcq"
    submit_job "METHOD=prefix_tuning,TASK=saq,EPOCHS=5,NUM_VT=30" "cb_prefix_saq"
    
    # (IA)³
    submit_job "METHOD=ia3,TASK=mcq,EPOCHS=5" "cb_ia3_mcq"
    submit_job "METHOD=ia3,TASK=saq,EPOCHS=5" "cb_ia3_saq"
fi

# =============================================================================
# Part 2: LoRA Rank Ablation
# =============================================================================
if [ "$RUN_LORA_ABLATION" = true ]; then
    echo ""
    echo "--- Part 2: LoRA Rank Ablation ---"
    
    for rank in 4 8 16 32 64; do
        submit_job "METHOD=lora,TASK=mcq,EPOCHS=3,LORA_R=$rank" "cb_lora_r${rank}_mcq"
    done
fi

# =============================================================================
# Part 3: Self-Consistency Ablation
# =============================================================================
if [ "$RUN_SC_ABLATION" = true ]; then
    echo ""
    echo "--- Part 3: Self-Consistency Ablation ---"
    
    # Greedy baseline
    submit_job "METHOD=lora,TASK=mcq,EPOCHS=3,LORA_R=16,USE_SC=0" "cb_lora_greedy_mcq"
    
    # Self-consistency variants
    for samples in 3 5 7; do
        submit_job "METHOD=lora,TASK=mcq,EPOCHS=3,LORA_R=16,USE_SC=1,SC_SAMPLES=$samples" "cb_lora_sc${samples}_mcq"
    done
fi

echo ""
echo "=============================================="
echo "Job submission complete!"
echo "Check status: squeue -u \$USER"
echo "=============================================="

#!/bin/bash
#SBATCH --job-name=cb_experiment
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
# CulturalBench - Parameterized Training Script
# =============================================================================
#
# Usage:
#   sbatch --export=METHOD=lora,TASK=mcq slurm/train_template.slurm
#   sbatch --export=METHOD=prompt_tuning,TASK=saq,EPOCHS=5 slurm/train_template.slurm
#   sbatch --export=METHOD=lora,TASK=mcq,USE_SC=1,SC_SAMPLES=5 slurm/train_template.slurm
#
# Environment Variables:
#   METHOD       - Training method (lora, prompt_tuning, prefix_tuning, ia3)
#   TASK         - Task (mcq, saq, both)
#   EPOCHS       - Number of epochs (default: 3)
#   BATCH_SIZE   - Batch size (default: 4)
#   LR           - Learning rate (default: method-specific)
#   LORA_R       - LoRA rank (default: 16)
#   NUM_VT       - Number of virtual tokens (default: 20)
#   SEED         - Random seed (default: 42)
#   USE_SC       - Use self-consistency (0 or 1, default: 0)
#   SC_SAMPLES   - Self-consistency samples (default: 5)
#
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

# Activate environment (uncomment your setup)
# source venv/bin/activate
# conda activate culturalbench

# Environment variables
export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

# Set defaults
METHOD=${METHOD:-lora}
TASK=${TASK:-mcq}
EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-4}
SEED=${SEED:-42}
USE_SC=${USE_SC:-0}
SC_SAMPLES=${SC_SAMPLES:-5}
SC_TEMP=${SC_TEMP:-0.7}
LORA_R=${LORA_R:-16}
NUM_VT=${NUM_VT:-20}

# Set default LR based on method
if [ -z "$LR" ]; then
    case $METHOD in
        lora)           LR="2e-4" ;;
        prompt_tuning)  LR="3e-2" ;;
        prefix_tuning)  LR="1e-2" ;;
        ia3)            LR="1e-3" ;;
        *)              LR="2e-4" ;;
    esac
fi

echo "Configuration:"
echo "  Method: $METHOD"
echo "  Task: $TASK"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR"
echo "  Seed: $SEED"
echo "  Self-Consistency: $USE_SC"
echo "=========================================="

# Build command
CMD="python scripts/run_experiment.py \
    --method $METHOD \
    --task $TASK \
    --config configs/experiment_config.yaml \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --seed $SEED \
    --generate_submission"

# Add method-specific args
if [ "$METHOD" = "lora" ]; then
    CMD="$CMD --lora_r $LORA_R"
elif [ "$METHOD" = "prompt_tuning" ] || [ "$METHOD" = "prefix_tuning" ]; then
    CMD="$CMD --num_virtual_tokens $NUM_VT"
fi

# Add self-consistency if enabled
if [ "$USE_SC" = "1" ]; then
    CMD="$CMD --self_consistency --sc_samples $SC_SAMPLES --sc_temperature $SC_TEMP"
fi

echo "Running: $CMD"
echo "=========================================="

# Execute
eval $CMD

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

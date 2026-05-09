#!/bin/bash
#SBATCH --job-name=cb_prefix_saq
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
# CulturalBench - Prefix Tuning on SAQ Task
# =============================================================================

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

cd $SLURM_SUBMIT_DIR
mkdir -p logs

module --force purge
module load Anaconda3/2024.06-1
module load CUDA/12.1.1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate culturalbench

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

echo "Starting Prefix Tuning SAQ training..."

python scripts/run_experiment.py \
    --method prefix_tuning \
    --task saq \
    --config configs/experiment_config.yaml \
    --num_virtual_tokens 30 \
    --seed 42 \
    --generate_submission

echo "=========================================="
echo "End Time: $(date)"
echo "=========================================="

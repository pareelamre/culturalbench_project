#!/bin/bash
#SBATCH --job-name=cb_generate_sub
#SBATCH --account=p_scads_lv_llm
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

cd $SLURM_SUBMIT_DIR
mkdir -p logs submissions

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load python/3.10 2>/dev/null || true
  module load cuda/12.1 2>/dev/null || true
fi

# source venv/bin/activate

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$SLURM_SUBMIT_DIR

# HuggingFace token
if [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat $HOME/.cache/huggingface/token)
fi

# Find checkpoints
MCQ_CKPT=${MCQ_CKPT:-$(ls -d checkpoints/lora_mcq_42_20260119_001531/mcq 2>/dev/null | head -1)}
SAQ_CKPT=${SAQ_CKPT:-$(ls -d checkpoints/lora_saq_42_20260119_001531/saq 2>/dev/null | head -1)}

echo "MCQ: $MCQ_CKPT"
echo "SAQ: $SAQ_CKPT"

OUTPUT_DIR=${OUTPUT_DIR:-./submissions/lora/r_64}
NUM_BEAMS=${NUM_BEAMS:-1}

python scripts/generate_submission.py \
    --mcq_checkpoint $MCQ_CKPT \
    --saq_checkpoint $SAQ_CKPT \
    --task both \
    --output_dir "$OUTPUT_DIR" \
    --num_beams "$NUM_BEAMS"

echo "Done! Files in $OUTPUT_DIR/"
ls -la "$OUTPUT_DIR"/

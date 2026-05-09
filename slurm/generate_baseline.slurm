#!/bin/bash
#SBATCH --job-name=cb_baseline
#SBATCH --partition=capella
#SBATCH --account=p_scads_lv_llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

cd $SLURM_SUBMIT_DIR
mkdir -p logs submissions/baseline

module purge
module load cuda/12.1 || true
module load python/3.10 || true

# Prefer conda env if available, otherwise use project venv.
if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck disable=SC1090
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate culturalbench || true
fi

if [ -f "$SLURM_SUBMIT_DIR/venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$SLURM_SUBMIT_DIR/venv/bin/activate"
fi

export HF_HOME=$SLURM_SUBMIT_DIR/cache/huggingface
export CUDA_VISIBLE_DEVICES=0

# HuggingFace token
if [ -f "$HOME/.huggingface/token" ]; then
    export HF_TOKEN=$(cat $HOME/.huggingface/token)
elif [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat $HOME/.cache/huggingface/token)
fi

TASK=${TASK:-both}

echo "Running base model (zero-shot) for task: $TASK"

# Ensure markupsafe is available.
python - <<'PY'
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("markupsafe") else 1)
PY
if [ $? -ne 0 ]; then
    if [ -n "$VIRTUAL_ENV" ] || [ -n "$CONDA_PREFIX" ]; then
        python -m pip install markupsafe
    else
        python -m pip install --user markupsafe
    fi
fi

python scripts/generate_baseline.py \
    --task $TASK \
    --output_dir ./submissions/baseline \
    --load_in_4bit

echo "Done! Results in submissions/baseline/"

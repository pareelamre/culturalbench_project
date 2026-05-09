#!/bin/bash
# =============================================================================
# CulturalBench - Cluster Environment Setup
# =============================================================================
#
# Run this ONCE before submitting jobs to set up the environment.
#
# Usage:
#   ./slurm/setup_env.sh
#
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=============================================="
echo "CulturalBench Environment Setup"
echo "=============================================="
echo "Project Directory: $PROJECT_DIR"
echo "=============================================="

# Create directories
echo "Creating directories..."
mkdir -p logs
mkdir -p cache/huggingface
mkdir -p checkpoints
mkdir -p submissions
mkdir -p outputs

# Load modules
echo "Loading modules..."
module purge
module load python/3.10
module load cuda/12.1

# Option 1: Create virtual environment
echo ""
echo "Setting up Python environment..."

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Install flash-attn (optional, for faster training)
# pip install flash-attn --no-build-isolation

echo ""
echo "=============================================="
echo "HuggingFace Login"
echo "=============================================="
echo "You need to login to HuggingFace to access Llama-3."
echo "Get your token from: https://huggingface.co/settings/tokens"
echo ""
read -p "Do you want to login now? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    huggingface-cli login
fi

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Submit jobs: ./slurm/submit_jobs.sh --dry-run  # Preview"
echo "  3. Submit jobs: ./slurm/submit_jobs.sh            # Run"
echo ""
echo "Or submit individual experiments:"
echo "  sbatch slurm/train_lora_mcq.slurm"
echo "  sbatch --export=METHOD=lora,TASK=mcq slurm/train_template.slurm"
echo ""

#!/bin/bash
# ============================================
# CulturalBench Environment Setup Script
# ============================================

set -e

echo "Setting up CulturalBench environment..."

# Create conda environment
echo "Creating conda environment..."
conda create -n culturalbench python=3.10 -y
conda activate culturalbench

# Install PyTorch (adjust for your CUDA version)
echo "Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Login to Hugging Face
echo ""
echo "============================================"
echo "IMPORTANT: You need to request access to Llama3"
echo "1. Go to: https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct"
echo "2. Accept Meta's license agreement"
echo "3. Run: huggingface-cli login"
echo "============================================"

# Create necessary directories
mkdir -p data outputs checkpoints logs cache

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Copy your data to the data/ directory"
echo "  2. Run: huggingface-cli login"
echo "  3. Run baseline: python scripts/baseline.py --task mcq --mode few-shot"
echo "  4. Train: python scripts/train.py --task mcq"

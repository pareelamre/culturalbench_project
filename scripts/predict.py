#!/usr/bin/env python3
"""
Generate predictions for test data.

Usage:
    python scripts/predict.py --task mcq --checkpoint checkpoints/mcq_42/final
    python scripts/predict.py --task saq --checkpoint checkpoints/saq_42/final
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import yaml
import torch
import pandas as pd
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, load_saq_data
from src.models.llama_model import load_model, load_tokenizer
from src.inference.predictor import generate_predictions
from src.inference.postprocess import format_mcq_submission, format_saq_submission


def parse_args():
    parser = argparse.ArgumentParser(description="Generate predictions")
    parser.add_argument("--task", type=str, required=True, choices=["mcq", "saq"])
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--test_data", type=str, default=None, help="Path to test data")
    parser.add_argument("--output", type=str, default=None, help="Output path")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logging()
    
    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    set_seed(42)
    
    # Determine test data path
    if args.test_data:
        test_path = args.test_data
    elif args.task == "mcq":
        test_path = config.get("data", {}).get("test_mcq_path", "data/test_dataset_mcq.csv")
    else:
        test_path = config.get("data", {}).get("test_saq_path", "data/test_dataset_saq.csv")
    
    logger.info(f"Loading test data from: {test_path}")
    
    # Load test data
    if args.task == "mcq":
        test_df = load_mcq_data(test_path)
    else:
        test_df = load_saq_data(test_path)
    
    logger.info(f"Loaded {len(test_df)} test samples")
    
    # Load model and tokenizer
    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    logger.info(f"Loading base model: {model_name}")
    
    tokenizer = load_tokenizer(model_name)
    base_model = load_model(
        model_name=model_name,
        load_in_4bit=config.get("model", {}).get("load_in_4bit", True),
    )
    
    # Load LoRA weights
    logger.info(f"Loading LoRA weights from: {args.checkpoint}")
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()
    
    # Generate predictions
    logger.info("Generating predictions...")
    mcq_answer_format = (
        config.get("data", {})
        .get("mcq", {})
        .get("answer_format", "json")
    )
    predictions_df = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        test_df=test_df,
        task=args.task,
        batch_size=args.batch_size,
        mcq_answer_format=mcq_answer_format,
    )
    
    # Determine output path
    output_path = args.output or f"outputs/{args.task}_predictions.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Format and save submission
    if args.task == "mcq":
        format_mcq_submission(predictions_df, output_path)
    else:
        format_saq_submission(predictions_df, output_path)
    
    logger.info(f"Predictions saved to: {output_path}")
    
    # Print sample predictions
    logger.info("\nSample predictions:")
    print(predictions_df.head(10).to_string())


if __name__ == "__main__":
    main()

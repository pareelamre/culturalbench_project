#!/usr/bin/env python3
"""
Main training script for CulturalBench.

Usage:
    python scripts/train.py --task mcq --config configs/config.yaml
    python scripts/train.py --task saq --config configs/config.yaml
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import yaml
import torch
import pandas as pd
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging, count_parameters, get_gpu_memory_info
from src.data.preprocessing import load_mcq_data, load_saq_data
from src.data.dataset import MCQDataset, SAQDataset, create_data_collator
from src.models.llama_model import load_model, load_tokenizer
from src.models.lora_config import apply_lora, get_lora_config
from src.training.trainer import get_training_args, train_with_validation


def parse_args():
    parser = argparse.ArgumentParser(description="Train CulturalBench model")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["mcq", "saq"],
        help="Task to train on (mcq or saq)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (overrides config)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=None,
        help="LoRA rank (overrides config)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode (small subset of data)",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup logging
    logger = setup_logging(log_level="DEBUG" if args.debug else "INFO")
    logger.info(f"Starting training for task: {args.task}")
    
    # Set seed
    seed = args.seed or config.get("training", {}).get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")
    
    # Log GPU info
    gpu_info = get_gpu_memory_info()
    if gpu_info["available"]:
        logger.info(f"GPU: {gpu_info['device_name']}")
        logger.info(f"GPU Memory: {gpu_info['max_memory_gb']:.1f} GB")
    else:
        logger.warning("No GPU available! Training will be slow.")
    
    # Determine output directory
    output_dir = args.output_dir or os.path.join(
        config.get("paths", {}).get("checkpoint_dir", "./checkpoints"),
        f"{args.task}_{seed}"
    )
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    
    # Load data
    logger.info("Loading data...")
    if args.task == "mcq":
        data_path = config.get("data", {}).get("train_mcq_path", "data/train_dataset_mcq.csv")
        df = load_mcq_data(data_path)
        logger.info(f"Loaded {len(df)} MCQ samples")
    else:
        data_path = config.get("data", {}).get("train_saq_path", "data/train_dataset_saq.csv")
        df = load_saq_data(data_path)
        logger.info(f"Loaded {len(df)} SAQ samples")
    
    # Debug mode: use small subset
    if args.debug:
        df = df.head(50)
        logger.info(f"Debug mode: using {len(df)} samples")
    
    # Split data
    val_split = config.get("data", {}).get("validation_split", 0.1)
    train_df, val_df = train_test_split(df, test_size=val_split, random_state=seed)
    logger.info(f"Train: {len(train_df)}, Validation: {len(val_df)}")
    
    # Load tokenizer
    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = load_tokenizer(model_name)
    
    # Load model
    logger.info(f"Loading model: {model_name}")
    model = load_model(
        model_name=model_name,
        load_in_4bit=config.get("model", {}).get("load_in_4bit", True),
        torch_dtype=config.get("model", {}).get("torch_dtype", "bfloat16"),
    )
    
    # Apply LoRA
    lora_config = config.get("lora", {})
    lora_r = args.lora_r or lora_config.get("r", 16)
    logger.info(f"Applying LoRA with rank={lora_r}")
    
    model = apply_lora(
        model,
        r=lora_r,
        lora_alpha=lora_config.get("lora_alpha", 32),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        target_modules=lora_config.get("target_modules"),
    )
    
    # Log parameter counts
    param_info = count_parameters(model)
    logger.info(f"Trainable params: {param_info['trainable_params']:,} ({param_info['trainable_percent']:.2f}%)")
    
    # Create datasets
    max_length = config.get("data", {}).get("max_seq_length", 512)
    
    if args.task == "mcq":
        mcq_answer_format = (
            config.get("data", {})
            .get("mcq", {})
            .get("answer_format", "json")
        )
        train_dataset = MCQDataset(
            train_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            answer_format=mcq_answer_format,
        )
        val_dataset = MCQDataset(
            val_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            answer_format=mcq_answer_format,
        )
    else:
        train_dataset = SAQDataset(train_df, tokenizer, max_length=max_length, is_training=True)
        val_dataset = SAQDataset(val_df, tokenizer, max_length=max_length, is_training=True)
    
    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset: {len(val_dataset)} samples")
    
    # Get training arguments
    train_config = config.get("training", {})
    training_args = get_training_args(
        output_dir=output_dir,
        num_train_epochs=args.epochs or train_config.get("num_train_epochs", 3),
        per_device_train_batch_size=args.batch_size or train_config.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=train_config.get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=train_config.get("gradient_accumulation_steps", 4),
        learning_rate=args.learning_rate or train_config.get("learning_rate", 2e-4),
        warmup_ratio=train_config.get("warmup_ratio", 0.1),
        lr_scheduler_type=train_config.get("lr_scheduler_type", "cosine"),
        weight_decay=train_config.get("weight_decay", 0.01),
        bf16=train_config.get("bf16", True),
        logging_steps=train_config.get("logging_steps", 10),
        save_strategy=train_config.get("save_strategy", "epoch"),
        evaluation_strategy=train_config.get("evaluation_strategy", "epoch"),
        save_total_limit=train_config.get("save_total_limit", 3),
        load_best_model_at_end=train_config.get("load_best_model_at_end", True),
        seed=seed,
        report_to="none",  # Set to "wandb" to enable W&B logging
    )
    
    # Create data collator
    data_collator = create_data_collator(tokenizer, task=args.task)
    
    # Train
    logger.info("Starting training...")
    model, trainer = train_with_validation(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        training_args=training_args,
        task=args.task,
        data_collator=data_collator,
    )
    
    # Save final model
    final_output_dir = os.path.join(output_dir, "final")
    model.save_pretrained(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    logger.info(f"Final model saved to: {final_output_dir}")
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

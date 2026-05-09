#!/usr/bin/env python3
"""
Train LoRA or full-finetune models on RAG-augmented CulturalBench datasets.

Usage:
  python scripts/train_rag.py --task mcq --config configs/rag_lora_config.yaml
  python scripts/train_rag.py --task saq --config configs/rag_lora_config.yaml
  python scripts/train_rag.py --task both --config configs/rag_lora_config.yaml
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

import yaml
import torch
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging, get_gpu_memory_info
from src.data.preprocessing import load_mcq_data, load_saq_data
from src.data.dataset import MCQDataset, SAQDataset, create_data_collator
from src.models.llama_model import load_model, load_tokenizer
from src.models.lora_config import apply_lora
from src.training.trainer import get_training_args, train_with_validation


def parse_args():
    parser = argparse.ArgumentParser(description="Train on RAG datasets")
    parser.add_argument(
        "--method",
        type=str,
        default="lora",
        choices=["lora", "full_finetune"],
        help="Training method to use",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="both",
        choices=["mcq", "saq", "both"],
        help="Task to train on",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rag_lora_config.yaml",
        help="Path to config file",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _get_method_config(config: dict, method: str) -> dict:
    if method == "full_finetune":
        return config.get("full_finetune", {})
    return config.get("lora", {})


def train_task(task: str, args, config: dict, base_output_dir: str, tokenizer):
    logger = setup_logging(log_level="DEBUG" if args.debug else "INFO")

    data_cfg = config.get("data", {})
    train_path = data_cfg.get(
        "train_mcq_path" if task == "mcq" else "train_saq_path"
    )
    if not train_path:
        raise ValueError(f"Missing train path for task: {task}")

    logger.info("Loading data from %s", train_path)
    if task == "mcq":
        df = load_mcq_data(train_path)
    else:
        df = load_saq_data(train_path)

    if args.debug:
        df = df.head(50)
        logger.info("Debug mode: using %d samples", len(df))

    val_split = data_cfg.get("validation_split", 0.1)
    train_df, val_df = train_test_split(df, test_size=val_split, random_state=args.seed)
    logger.info("Train: %d, Validation: %d", len(train_df), len(val_df))

    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    logger.info("Loading model: %s", model_name)

    use_quant = args.method != "full_finetune"
    model = load_model(
        model_name=model_name,
        load_in_4bit=use_quant and model_cfg.get("load_in_4bit", True),
        torch_dtype=model_cfg.get("torch_dtype", "bfloat16"),
    )

    method_cfg = _get_method_config(config, args.method)
    if args.method == "lora":
        lora_cfg = config.get("lora", {})
        lora_r = args.lora_r or lora_cfg.get("r", 16)
        model = apply_lora(
            model,
            r=lora_r,
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            target_modules=lora_cfg.get("target_modules"),
        )

    max_length = data_cfg.get("max_seq_length", 512)
    if task == "mcq":
        answer_format = data_cfg.get("mcq", {}).get("answer_format", "json")
        train_dataset = MCQDataset(
            train_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            answer_format=answer_format,
        )
        val_dataset = MCQDataset(
            val_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            answer_format=answer_format,
        )
    else:
        use_english = data_cfg.get("saq", {}).get("use_english_question", True)
        train_dataset = SAQDataset(
            train_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            use_english_question=use_english,
        )
        val_dataset = SAQDataset(
            val_df,
            tokenizer,
            max_length=max_length,
            is_training=True,
            use_english_question=use_english,
        )

    train_cfg = config.get("training", {})
    task_output_dir = os.path.join(base_output_dir, task)
    os.makedirs(task_output_dir, exist_ok=True)

    training_args = get_training_args(
        output_dir=task_output_dir,
        num_train_epochs=args.epochs or method_cfg.get("num_train_epochs", train_cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=args.batch_size or method_cfg.get(
            "per_device_train_batch_size",
            train_cfg.get("per_device_train_batch_size", 4),
        ),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=method_cfg.get(
            "gradient_accumulation_steps",
            train_cfg.get("gradient_accumulation_steps", 4),
        ),
        learning_rate=args.learning_rate or method_cfg.get(
            "learning_rate",
            train_cfg.get("learning_rate", 2e-4),
        ),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        bf16=train_cfg.get("bf16", True),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        evaluation_strategy=train_cfg.get("evaluation_strategy", "epoch"),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
        seed=args.seed,
        optim="adamw_torch" if args.method == "full_finetune" else train_cfg.get("optim", "paged_adamw_8bit"),
        report_to=train_cfg.get("report_to", "none"),
    )

    data_collator = create_data_collator(tokenizer, task=task)

    logger.info("Starting training for %s...", task.upper())
    model, _ = train_with_validation(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        training_args=training_args,
        task=task,
        data_collator=data_collator,
    )

    final_dir = os.path.join(task_output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info("Saved final model to %s", final_dir)

    del model
    torch.cuda.empty_cache()


def main():
    args = parse_args()
    config = load_config(args.config)

    logger = setup_logging(log_level="DEBUG" if args.debug else "INFO")
    set_seed(args.seed)

    gpu_info = get_gpu_memory_info()
    if gpu_info.get("available"):
        logger.info("GPU: %s", gpu_info.get("device_name"))
        logger.info("GPU Memory: %.1f GB", gpu_info.get("max_memory_gb", 0.0))
    else:
        logger.warning("No GPU available!")

    model_cfg = config.get("model", {})
    model_name = model_cfg.get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = load_tokenizer(model_name)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = config.get("paths", {}).get("checkpoint_dir", "./checkpoints")
    base_output_dir = args.output_dir or os.path.join(
        checkpoint_dir, f"{args.method}_rag_{args.seed}_{timestamp}"
    )
    os.makedirs(base_output_dir, exist_ok=True)
    logger.info("Output directory: %s", base_output_dir)

    tasks = ["mcq", "saq"] if args.task == "both" else [args.task]
    for task in tasks:
        train_task(task, args, config, base_output_dir, tokenizer)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()

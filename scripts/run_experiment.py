#!/usr/bin/env python3
"""
CulturalBench Research Experiment Runner

Supports multiple training methods and inference configurations:
- Full Fine-Tuning
- LoRA
- Prompt Tuning  
- Prefix Tuning
- (IA)³
- Self-Consistency Decoding

Usage:
    python scripts/run_experiment.py --method lora --task mcq --self_consistency
    python scripts/run_experiment.py --method prompt_tuning --task saq
    python scripts/run_experiment.py --method full_finetune --task mcq --epochs 1
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import yaml
import torch
import pandas as pd
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging, get_gpu_memory_info
from src.data.preprocessing import load_mcq_data, load_saq_data
from src.data.dataset import MCQDataset, SAQDataset, create_data_collator
from src.models.llama_model import load_model, load_tokenizer
from src.models.peft_methods import (
    TrainingMethod,
    apply_peft_method,
    count_parameters,
)
from src.training.trainer import get_training_args, train_with_validation
from src.inference.self_consistency import run_inference

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run CulturalBench Experiment")
    
    # Core arguments
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["full_finetune", "lora", "prompt_tuning", "prefix_tuning", "ia3"],
        help="Training method to use",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["mcq", "saq", "both"],
        help="Task to train on",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to config file",
    )
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--num_virtual_tokens", type=int, default=None)
    
    # Inference arguments
    parser.add_argument(
        "--self_consistency",
        action="store_true",
        help="Use self-consistency decoding",
    )
    parser.add_argument("--sc_samples", type=int, default=5)
    parser.add_argument("--sc_temperature", type=float, default=0.7)
    
    # Misc arguments
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--generate_submission", action="store_true")
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_method_config(config: dict, method: str) -> dict:
    """Extract method-specific configuration."""
    method_map = {
        "full_finetune": "full_finetune",
        "lora": "lora",
        "prompt_tuning": "prompt_tuning",
        "prefix_tuning": "prefix_tuning",
        "ia3": "ia3",
    }
    return config.get(method_map[method], {})


def setup_experiment(args, config: dict) -> Dict[str, Any]:
    """
    Setup experiment parameters.
    
    Returns experiment context dictionary.
    """
    method_config = get_method_config(config, args.method)
    training_config = config.get("training", {})
    
    # Build experiment name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{args.method}_{args.task}_{args.seed}_{timestamp}"
    if args.self_consistency:
        exp_name += "_sc"
    
    # Determine output directory
    output_dir = args.output_dir or os.path.join(
        config.get("paths", {}).get("checkpoint_dir", "./checkpoints"),
        exp_name
    )
    
    # Get training hyperparameters (CLI overrides config)
    epochs = args.epochs or method_config.get(
        "num_train_epochs", 
        training_config.get("num_train_epochs", 3)
    )
    batch_size = args.batch_size or method_config.get(
        "per_device_train_batch_size",
        training_config.get("per_device_train_batch_size", 4)
    )
    learning_rate = args.learning_rate or method_config.get(
        "learning_rate",
        training_config.get("learning_rate", 2e-4)
    )
    gradient_accumulation_steps = method_config.get(
        "gradient_accumulation_steps",
        training_config.get("gradient_accumulation_steps", 4)
    )
    
    # Method-specific parameters
    lora_r = args.lora_r or method_config.get("r", 16)
    num_virtual_tokens = args.num_virtual_tokens or method_config.get("num_virtual_tokens", 20)
    
    return {
        "exp_name": exp_name,
        "output_dir": output_dir,
        "method": args.method,
        "task": args.task,
        "seed": args.seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "lora_r": lora_r,
        "num_virtual_tokens": num_virtual_tokens,
        "self_consistency": args.self_consistency,
        "sc_samples": args.sc_samples,
        "sc_temperature": args.sc_temperature,
        "method_config": method_config,
        "training_config": training_config,
        "debug": args.debug,
    }


def train_model(
    model,
    tokenizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    task: str,
    exp_ctx: Dict[str, Any],
    config: dict,
) -> Any:
    """Train model and return trainer."""
    
    # Create datasets
    max_length = config.get("data", {}).get("max_seq_length", 512)
    
    if task == "mcq":
        train_dataset = MCQDataset(train_df, tokenizer, max_length=max_length, is_training=True)
        val_dataset = MCQDataset(val_df, tokenizer, max_length=max_length, is_training=True)
    else:
        train_dataset = SAQDataset(train_df, tokenizer, max_length=max_length, is_training=True)
        val_dataset = SAQDataset(val_df, tokenizer, max_length=max_length, is_training=True)
    
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Get training arguments
    training_config = exp_ctx["training_config"]
    
    # Optimizer selection based on method
    optim = "paged_adamw_8bit"
    if exp_ctx["method"] == "full_finetune":
        optim = "adamw_torch"
    
    # Disable load_best_model_at_end for prompt/prefix tuning (causes shape mismatch bug)
    load_best = training_config.get("load_best_model_at_end", True)
    if exp_ctx["method"] in ["prompt_tuning", "prefix_tuning"]:
        load_best = False
        logger.info(f"Disabled load_best_model_at_end for {exp_ctx['method']} (known compatibility issue)")
    
    method_config = exp_ctx["method_config"]
    warmup_ratio = method_config.get(
        "warmup_ratio",
        training_config.get("warmup_ratio", 0.1),
    )
    weight_decay = method_config.get(
        "weight_decay",
        training_config.get("weight_decay", 0.01),
    )

    training_args = get_training_args(
        output_dir=exp_ctx["output_dir"],
        num_train_epochs=exp_ctx["epochs"],
        per_device_train_batch_size=exp_ctx["batch_size"],
        per_device_eval_batch_size=training_config.get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=exp_ctx["gradient_accumulation_steps"],
        learning_rate=exp_ctx["learning_rate"],
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=training_config.get("lr_scheduler_type", "cosine"),
        weight_decay=weight_decay,
        bf16=training_config.get("bf16", True),
        logging_steps=training_config.get("logging_steps", 10),
        save_strategy=training_config.get("save_strategy", "epoch"),
        evaluation_strategy=training_config.get("evaluation_strategy", "epoch"),
        save_total_limit=training_config.get("save_total_limit", 2),
        load_best_model_at_end=load_best,
        seed=exp_ctx["seed"],
        optim=optim,
        report_to="none",
    )
    
    # Create data collator
    data_collator = create_data_collator(tokenizer, task=task)
    
    # Train
    logger.info("Starting training...")
    model, trainer = train_with_validation(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        training_args=training_args,
        task=task,
        data_collator=data_collator,
    )
    
    return model, trainer


def run_prediction(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    task: str,
    exp_ctx: Dict[str, Any],
    config: dict,
) -> Dict[str, Any]:
    """Run prediction on test set."""
    from torch.utils.data import DataLoader
    
    max_length = config.get("data", {}).get("max_seq_length", 512)
    
    # Create test dataset
    if task == "mcq":
        test_dataset = MCQDataset(test_df, tokenizer, max_length=max_length, is_training=False)
    else:
        test_dataset = SAQDataset(test_df, tokenizer, max_length=max_length, is_training=False)
    
    # Create dataloader
    dataloader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task=task),
    )
    
    # Run inference
    inference_config = config.get("inference", {})
    
    results = run_inference(
        model=model,
        tokenizer=tokenizer,
        dataloader=dataloader,
        task=task,
        use_self_consistency=exp_ctx["self_consistency"],
        sc_num_samples=exp_ctx["sc_samples"],
        sc_temperature=exp_ctx["sc_temperature"],
        max_new_tokens=inference_config.get("max_new_tokens", 64),
    )
    
    return results


def generate_submission(
    predictions: Dict[str, Any],
    test_df: pd.DataFrame,
    task: str,
    output_path: str,
):
    """Generate submission file in required format."""
    
    if task == "mcq":
        # MCQ format: MCQID, A, B, C, D (boolean)
        rows = []
        for i, pred in enumerate(predictions["predictions"]):
            mcq_id = test_df.iloc[i]["MCQID"]
            answer = pred["answer"].upper() if pred["answer"] else ""
            
            rows.append({
                "MCQID": mcq_id,
                "A": answer == "A",
                "B": answer == "B",
                "C": answer == "C",
                "D": answer == "D",
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_path, sep="\t", index=False)
        
    else:
        # SAQ format: ID, answer
        rows = []
        for i, pred in enumerate(predictions["predictions"]):
            sample_id = test_df.iloc[i]["ID"]
            answer = pred["answer"] if pred["answer"] else ""
            
            rows.append({
                "ID": sample_id,
                "answer": answer,
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_path, sep="\t", index=False)
    
    logger.info(f"Saved submission to {output_path}")


def save_experiment_results(
    exp_ctx: Dict[str, Any],
    predictions: Dict[str, Any],
    adapter_info,
    output_dir: str,
):
    """Save experiment metadata and results."""
    
    # Save experiment config
    exp_metadata = {
        "exp_name": exp_ctx["exp_name"],
        "method": exp_ctx["method"],
        "task": exp_ctx["task"],
        "seed": exp_ctx["seed"],
        "epochs": exp_ctx["epochs"],
        "batch_size": exp_ctx["batch_size"],
        "learning_rate": exp_ctx["learning_rate"],
        "self_consistency": exp_ctx["self_consistency"],
        "trainable_params": adapter_info.trainable_params,
        "total_params": adapter_info.total_params,
        "trainable_percent": adapter_info.trainable_percent,
        "num_predictions": predictions["num_samples"],
    }
    
    with open(os.path.join(output_dir, "experiment_info.json"), "w") as f:
        json.dump(exp_metadata, f, indent=2)
    
    # Save predictions
    pred_path = os.path.join(output_dir, "predictions.json")
    with open(pred_path, "w") as f:
        # Convert predictions to serializable format
        serializable_preds = []
        for p in predictions["predictions"]:
            sp = {k: v for k, v in p.items() if k != "votes"}
            if "votes" in p:
                sp["votes"] = dict(p["votes"]) if p["votes"] else {}
            serializable_preds.append(sp)
        json.dump(serializable_preds, f, indent=2)
    
    logger.info(f"Saved experiment results to {output_dir}")


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup logging
    logger = setup_logging(log_level="DEBUG" if args.debug else "INFO")
    
    # Set seed
    set_seed(args.seed)
    
    # Setup experiment
    exp_ctx = setup_experiment(args, config)
    
    logger.info("=" * 60)
    logger.info("CulturalBench Research Experiment")
    logger.info("=" * 60)
    logger.info(f"Method: {exp_ctx['method']}")
    logger.info(f"Task: {exp_ctx['task']}")
    logger.info(f"Self-Consistency: {exp_ctx['self_consistency']}")
    logger.info(f"Output: {exp_ctx['output_dir']}")
    logger.info("=" * 60)
    
    # Create output directory
    os.makedirs(exp_ctx["output_dir"], exist_ok=True)
    
    # Log GPU info
    gpu_info = get_gpu_memory_info()
    if gpu_info["available"]:
        logger.info(f"GPU: {gpu_info['device_name']}")
        logger.info(f"GPU Memory: {gpu_info['max_memory_gb']:.1f} GB")
    else:
        logger.warning("No GPU available!")
    
    # Load tokenizer
    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = load_tokenizer(model_name)
    
    # Process each task
    tasks = ["mcq", "saq"] if args.task == "both" else [args.task]
    
    for task in tasks:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing task: {task.upper()}")
        logger.info(f"{'='*60}")
        
        # Load data
        data_config = config.get("data", {})
        if task == "mcq":
            train_path = data_config.get("train_mcq_path", "data/train_dataset_mcq.csv")
            test_path = data_config.get("test_mcq_path", "data/test_dataset_mcq.csv")
            train_df = load_mcq_data(train_path)
            test_df = load_mcq_data(test_path)
        else:
            train_path = data_config.get("train_saq_path", "data/train_dataset_saq.csv")
            test_path = data_config.get("test_saq_path", "data/test_dataset_saq.csv")
            train_df = load_saq_data(train_path)
            test_df = load_saq_data(test_path)
        
        logger.info(f"Train: {len(train_df)}, Test: {len(test_df)}")
        
        # Debug mode
        if args.debug:
            train_df = train_df.head(50)
            test_df = test_df.head(20)
            logger.info(f"Debug mode: Train {len(train_df)}, Test {len(test_df)}")
        
        # Split train/val
        val_split = data_config.get("validation_split", 0.1)
        train_df, val_df = train_test_split(
            train_df, test_size=val_split, random_state=args.seed
        )
        
        # Load model
        logger.info(f"Loading model: {model_name}")
        
        # Determine quantization based on method
        use_quantization = exp_ctx["method"] != "full_finetune"
        
        model = load_model(
            model_name=model_name,
            load_in_4bit=use_quantization,
            torch_dtype=config.get("model", {}).get("torch_dtype", "bfloat16"),
        )
        
        # Apply PEFT method
        if not args.skip_training:
            logger.info(f"Applying {exp_ctx['method']}...")
            
            method_enum = TrainingMethod(exp_ctx["method"])
            method_config = exp_ctx["method_config"].copy()
            
            # Add method-specific overrides
            if exp_ctx["method"] == "lora":
                method_config["r"] = exp_ctx["lora_r"]
            elif exp_ctx["method"] in ["prompt_tuning", "prefix_tuning"]:
                method_config["num_virtual_tokens"] = exp_ctx["num_virtual_tokens"]
            
            model = apply_peft_method(
                model=model,
                method=method_enum,
                config=method_config,
                tokenizer_name_or_path=model_name,
            )
        
        # Load checkpoint if specified
        if args.checkpoint:
            from peft import PeftModel
            logger.info(f"Loading checkpoint: {args.checkpoint}")
            model = PeftModel.from_pretrained(model, args.checkpoint)
        
        # Get adapter info
        adapter_info = count_parameters(model)
        logger.info(f"Trainable: {adapter_info.trainable_params:,} ({adapter_info.trainable_percent:.2f}%)")
        
        # Training
        if not args.skip_training:
            model, trainer = train_model(
                model=model,
                tokenizer=tokenizer,
                train_df=train_df,
                val_df=val_df,
                task=task,
                exp_ctx=exp_ctx,
                config=config,
            )
            
            # Save model
            task_output_dir = os.path.join(exp_ctx["output_dir"], task)
            os.makedirs(task_output_dir, exist_ok=True)
            model.save_pretrained(task_output_dir)
            tokenizer.save_pretrained(task_output_dir)
            logger.info(f"Model saved to {task_output_dir}")
        
        # Prediction
        logger.info("Running predictions...")
        predictions = run_prediction(
            model=model,
            tokenizer=tokenizer,
            test_df=test_df,
            task=task,
            exp_ctx=exp_ctx,
            config=config,
        )
        
        # Save results
        task_output_dir = os.path.join(exp_ctx["output_dir"], task)
        os.makedirs(task_output_dir, exist_ok=True)
        save_experiment_results(exp_ctx, predictions, adapter_info, task_output_dir)
        
        # Generate submission
        if args.generate_submission:
            submission_dir = config.get("paths", {}).get("submission_dir", "./submissions")
            os.makedirs(submission_dir, exist_ok=True)
            
            submission_name = f"{task}_prediction.tsv"
            submission_path = os.path.join(submission_dir, submission_name)
            
            generate_submission(
                predictions=predictions,
                test_df=test_df,
                task=task,
                output_path=submission_path,
            )
        
        # Cleanup model to free memory
        del model
        torch.cuda.empty_cache()
    
    logger.info("\n" + "=" * 60)
    logger.info("Experiment complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

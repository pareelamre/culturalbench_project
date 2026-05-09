#!/usr/bin/env python3
"""
Generate Submission Files for CulturalBench

Creates properly formatted .tsv files for MCQ and SAQ tasks,
and packages them into a zip archive for submission.

Usage:
    python scripts/generate_submission.py --checkpoint ./checkpoints/lora_mcq_42 --task mcq
    python scripts/generate_submission.py --checkpoint ./checkpoints/experiment --task both
    python scripts/generate_submission.py --mcq_checkpoint ./ckpt/mcq --saq_checkpoint ./ckpt/saq
"""

import os
import sys
import json
import argparse
import logging
import zipfile
from pathlib import Path
from typing import Dict, Any, Optional

import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, load_saq_data, parse_mcq_response, parse_saq_response
from src.data.dataset import MCQDataset, SAQDataset, create_data_collator
from src.models.llama_model import load_model, load_tokenizer
from src.inference.self_consistency import InferenceEngine

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Submission Files")
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint (for both tasks)",
    )
    parser.add_argument(
        "--mcq_checkpoint",
        type=str,
        default=None,
        help="Path to MCQ-specific checkpoint",
    )
    parser.add_argument(
        "--saq_checkpoint",
        type=str,
        default=None,
        help="Path to SAQ-specific checkpoint",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="both",
        choices=["mcq", "saq", "both"],
        help="Task(s) to generate submissions for",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./submissions",
        help="Output directory for submissions",
    )
    parser.add_argument("--self_consistency", action="store_true")
    parser.add_argument("--sc_samples", type=int, default=5)
    parser.add_argument("--sc_temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=1, help="Beam size for decoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_zip", action="store_true", help="Don't create zip file")
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def detect_peft_type(checkpoint_path: str) -> str:
    """Detect PEFT method from checkpoint."""
    import json
    config_path = os.path.join(checkpoint_path, "adapter_config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
        return config.get("peft_type", "unknown").lower()
    return "unknown"


def load_checkpoint_model(
    checkpoint_path: str,
    model_name: str,
    load_in_4bit: bool = True,
):
    """Load model from checkpoint."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    
    # Detect PEFT type
    peft_type = detect_peft_type(checkpoint_path)
    logger.info(f"Detected PEFT type: {peft_type}")
    
    if peft_type == "unknown":
        logger.info(
            "No adapter_config.json found; assuming full finetune checkpoint."
        )
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        model.eval()
        return model

    # IA3 has dtype issues with 4-bit quantization - use float16 instead
    if peft_type == "ia3":
        logger.info("IA3 detected: loading without 4-bit quantization to avoid dtype mismatch")
        base_model = load_model(
            model_name=model_name,
            load_in_4bit=False,
            load_in_8bit=False,
            torch_dtype="float16",
        )
    else:
        base_model = load_model(
            model_name=model_name,
            load_in_4bit=load_in_4bit,
        )

    # Load PEFT adapter
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()

    return model

def generate_mcq_predictions(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    config: dict,
    use_self_consistency: bool = False,
    sc_samples: int = 5,
    sc_temperature: float = 0.0,
    batch_size: int = 8,
    num_beams: int = 1,
) -> pd.DataFrame:
    """Generate MCQ predictions."""
    
    max_length = config.get("data", {}).get("max_seq_length", 512)
    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)
    
    # Create dataset and dataloader
    test_dataset = MCQDataset(test_df, tokenizer, max_length=max_length, is_training=False)
    dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="mcq"),
    )
    
    # Setup inference engine
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=use_self_consistency,
        sc_num_samples=sc_samples,
        sc_temperature=sc_temperature,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    
    # Generate predictions
    results = engine.predict_batch(
        dataloader=dataloader,
        parse_fn=parse_mcq_response,
        id_key="mcq_id",
    )
    
    # Format for submission
    rows = []
    for i, pred in enumerate(results):
        mcq_id = test_df.iloc[i]["MCQID"]
        answer = pred["answer"].upper() if pred["answer"] else ""
        
        rows.append({
            "MCQID": mcq_id,
            "A": str(answer == "A"),
            "B": str(answer == "B"),
            "C": str(answer == "C"),
            "D": str(answer == "D"),
        })
    
    return pd.DataFrame(rows)


def generate_saq_predictions(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    config: dict,
    use_self_consistency: bool = False,
    sc_samples: int = 5,
    sc_temperature: float = 0.7,
    batch_size: int = 8,
    num_beams: int = 1,
) -> pd.DataFrame:
    """Generate SAQ predictions."""
    
    max_length = config.get("data", {}).get("max_seq_length", 512)
    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)
    
    # Create dataset and dataloader
    test_dataset = SAQDataset(test_df, tokenizer, max_length=max_length, is_training=False)
    dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="saq"),
    )
    
    # Setup inference engine
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=use_self_consistency,
        sc_num_samples=sc_samples,
        sc_temperature=sc_temperature,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
    )
    
    # Generate predictions
    results = engine.predict_batch(
        dataloader=dataloader,
        parse_fn=parse_saq_response,
        id_key="id",
    )
    
    # Format for submission
    rows = []
    for i, pred in enumerate(results):
        sample_id = test_df.iloc[i]["ID"]
        answer = pred["answer"] if pred["answer"] else ""
        
        rows.append({
            "ID": sample_id,
            "answer": answer,
        })
    
    return pd.DataFrame(rows)


def save_submission(
    df: pd.DataFrame,
    output_path: str,
    task: str,
):
    """Save submission file in TSV format."""
    df.to_csv(output_path, sep="\t", index=False)
    logger.info(f"Saved {task.upper()} submission: {output_path} ({len(df)} rows)")


def create_submission_zip(
    mcq_path: Optional[str],
    saq_path: Optional[str],
    output_dir: str,
) -> str:
    """Create submission zip file."""
    
    zip_path = os.path.join(output_dir, "submission.zip")
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if mcq_path and os.path.exists(mcq_path):
            zf.write(mcq_path, "mcq_prediction.tsv")
            logger.info(f"Added {mcq_path} to zip")
        
        if saq_path and os.path.exists(saq_path):
            zf.write(saq_path, "saq_prediction.tsv")
            logger.info(f"Added {saq_path} to zip")
    
    logger.info(f"Created submission archive: {zip_path}")
    return zip_path


def main():
    args = parse_args()
    
    # Setup
    setup_logging()
    set_seed(args.seed)
    config = load_config(args.config)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("CulturalBench Submission Generator")
    logger.info("=" * 60)
    
    # Load tokenizer
    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    tokenizer = load_tokenizer(model_name)
    
    # Determine tasks
    tasks = ["mcq", "saq"] if args.task == "both" else [args.task]
    
    mcq_path = None
    saq_path = None
    
    for task in tasks:
        logger.info(f"\n--- Processing {task.upper()} ---")
        
        # Determine checkpoint
        if task == "mcq":
            checkpoint = args.mcq_checkpoint or args.checkpoint
            if checkpoint and os.path.isdir(checkpoint):
                # Check if task-specific subdir exists
                task_checkpoint = os.path.join(checkpoint, "mcq")
                if os.path.exists(task_checkpoint):
                    checkpoint = task_checkpoint
        else:
            checkpoint = args.saq_checkpoint or args.checkpoint
            if checkpoint and os.path.isdir(checkpoint):
                task_checkpoint = os.path.join(checkpoint, "saq")
                if os.path.exists(task_checkpoint):
                    checkpoint = task_checkpoint
        
        if not checkpoint:
            logger.warning(f"No checkpoint specified for {task}, skipping")
            continue
        
        # Load model
        model = load_checkpoint_model(checkpoint, model_name)
        
        # Load test data
        data_config = config.get("data", {})
        if task == "mcq":
            test_path = data_config.get("test_mcq_path", "data/test_dataset_mcq.csv")
            test_df = load_mcq_data(test_path)
        else:
            test_path = data_config.get("test_saq_path", "data/test_dataset_saq.csv")
            test_df = load_saq_data(test_path)
        
        logger.info(f"Loaded {len(test_df)} test samples")
        
        # Generate predictions
        if task == "mcq":
            pred_df = generate_mcq_predictions(
                model=model,
                tokenizer=tokenizer,
                test_df=test_df,
                config=config,
                use_self_consistency=args.self_consistency,
                sc_samples=args.sc_samples,
                sc_temperature=args.sc_temperature,
                batch_size=args.batch_size,
                num_beams=args.num_beams,
            )
            mcq_path = os.path.join(args.output_dir, "mcq_prediction.tsv")
            save_submission(pred_df, mcq_path, task)
        else:
            pred_df = generate_saq_predictions(
                model=model,
                tokenizer=tokenizer,
                test_df=test_df,
                config=config,
                use_self_consistency=args.self_consistency,
                sc_samples=args.sc_samples,
                sc_temperature=args.sc_temperature,
                batch_size=args.batch_size,
                num_beams=args.num_beams,
            )
            saq_path = os.path.join(args.output_dir, "saq_prediction.tsv")
            save_submission(pred_df, saq_path, task)
        
        # Cleanup
        del model
        torch.cuda.empty_cache()
    
    # Create zip
    if not args.no_zip and (mcq_path or saq_path):
        create_submission_zip(mcq_path, saq_path, args.output_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("Submission generation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Re-run MCQ inference for specific row indices and patch an existing submission file.

Usage:
  python scripts/rerun_mcq_rows.py \
    --checkpoint checkpoints/lora_rag_42_*/mcq \
    --output_tsv submissions/lora_rag_precompute/mcq_prediction.tsv \
    --rows 34,169,200,218,246,288,309,405 \
    --config configs/rag_lora_config.yaml
"""

import argparse
import os
from typing import List

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from peft import PeftModel

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, parse_mcq_response
from src.data.dataset import MCQDataset, create_data_collator
from src.models.llama_model import load_model, load_tokenizer
from src.inference.self_consistency import InferenceEngine


def parse_args():
    parser = argparse.ArgumentParser(description="Re-run MCQ inference for specific rows")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (mcq)")
    parser.add_argument("--output_tsv", type=str, required=True, help="Existing MCQ submission TSV to patch")
    parser.add_argument("--rows", type=str, required=True, help="Comma-separated row indices")
    parser.add_argument("--config", type=str, default="configs/rag_lora_config.yaml")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_model(checkpoint: str, model_name: str):
    adapter_config = os.path.join(checkpoint, "adapter_config.json")
    if os.path.exists(adapter_config):
        base_model = load_model(model_name=model_name, load_in_4bit=True)
        model = PeftModel.from_pretrained(base_model, checkpoint)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    model.eval()
    return model


def main():
    args = parse_args()
    logger = setup_logging()
    set_seed(args.seed)

    # Parse row indices
    row_indices = [int(x.strip()) for x in args.rows.split(",") if x.strip()]
    if not row_indices:
        raise ValueError("No row indices provided.")

    # Load config
    import yaml
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    data_cfg = config.get("data", {})
    test_path = data_cfg.get("test_mcq_path", "data/test_dataset_mcq.csv")

    logger.info("Loading test data: %s", test_path)
    test_df = load_mcq_data(test_path)

    # Subset rows in the given order
    subset_df = test_df.iloc[row_indices].copy()

    # Load tokenizer + model
    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    tokenizer = load_tokenizer(model_name)
    model = _load_model(args.checkpoint, model_name)

    # Create dataset/dataloader
    max_length = data_cfg.get("max_seq_length", 512)
    dataset = MCQDataset(subset_df, tokenizer, max_length=max_length, is_training=False)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="mcq"),
    )

    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=False,
        max_new_tokens=max_new_tokens,
    )

    logger.info("Running inference for %d rows", len(subset_df))
    results = engine.predict_batch(dataloader=dataloader, parse_fn=parse_mcq_response, id_key="mcq_id")

    answers: List[str] = []
    for r in results:
        ans = (r.get("answer") or "").strip().upper()
        if ans not in ["A", "B", "C", "D"]:
            logger.warning("Invalid MCQ parse '%s'; defaulting to 'A'", ans)
            ans = "A"
        answers.append(ans)

    # Patch output TSV
    out_df = pd.read_csv(args.output_tsv, sep="\\t")
    if len(out_df) != len(test_df):
        logger.warning("Output TSV length (%d) != test set length (%d)", len(out_df), len(test_df))

    for idx, ans in zip(row_indices, answers):
        out_df.loc[idx, "A"] = (ans == "A")
        out_df.loc[idx, "B"] = (ans == "B")
        out_df.loc[idx, "C"] = (ans == "C")
        out_df.loc[idx, "D"] = (ans == "D")

    out_df.to_csv(args.output_tsv, sep="\\t", index=False)
    logger.info("Patched output TSV: %s", args.output_tsv)

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

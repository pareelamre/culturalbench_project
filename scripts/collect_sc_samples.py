#!/usr/bin/env python3
"""
Collect self-consistency (SC) samples for MCQ items.

This script runs SC decoding for a small subset of MCQ examples and
records raw outputs + parsed choices, stopping at the first SC failure
(majority vote != gold) by default.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import yaml
import torch
from peft import PeftModel

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, create_mcq_prompt, parse_mcq_response
from src.models.llama_model import load_model, load_tokenizer
from src.inference.self_consistency import SelfConsistencyDecoder


def parse_args():
    parser = argparse.ArgumentParser(description="Collect SC samples for MCQ")
    parser.add_argument("--checkpoint", type=str, required=True, help="LoRA checkpoint path")
    parser.add_argument("--data", type=str, default="data/train_dataset_mcq.csv", help="MCQ CSV with gold labels")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--output", type=str, default="outputs/sc_samples_lora_mcq.jsonl")
    parser.add_argument("--max_items", type=int, default=50)
    parser.add_argument("--sc_samples", type=int, default=5)
    parser.add_argument("--sc_temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop_on_failure", action="store_true", help="Stop after first SC failure")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logging()
    set_seed(args.seed)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    load_in_4bit = config.get("model", {}).get("load_in_4bit", True)

    # Load tokenizer and model
    logger.info("Loading tokenizer and base model...")
    tokenizer = load_tokenizer(model_name)
    base_model = load_model(model_name=model_name, load_in_4bit=load_in_4bit)

    logger.info(f"Loading LoRA adapter: {args.checkpoint}")
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()

    # Load data (must contain answer_idx)
    df = load_mcq_data(args.data)
    df = df.head(args.max_items)

    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)
    top_p = config.get("inference", {}).get("top_p", 0.95)
    top_k = config.get("inference", {}).get("top_k", 50)

    sc = SelfConsistencyDecoder(
        model=model,
        tokenizer=tokenizer,
        num_samples=args.sc_samples,
        temperature=args.sc_temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Scanning up to {len(df)} items for SC samples...")

    failures_found = 0
    with output_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            mcqid = str(row["MCQID"])
            gold = str(row.get("answer_idx", "")).strip().upper()
            question = row["prompt"]
            choices = row.get("choices", "")

            prompt = create_mcq_prompt(
                question,
                answer_format=config.get("data", {}).get("mcq", {}).get("answer_format", "json"),
            )

            inputs = tokenizer(
                prompt, return_tensors="pt", padding=True, truncation=True, max_length=512
            )

            input_ids = inputs["input_ids"].to(model.device)
            attention_mask = inputs["attention_mask"].to(model.device)

            raw_samples = sc.generate_samples(input_ids, attention_mask)
            parsed_samples = [parse_mcq_response(s) for s in raw_samples]
            valid = [p for p in parsed_samples if p]
            majority = Counter(valid).most_common(1)[0][0] if valid else ""

            record = {
                "mcqid": mcqid,
                "gold": gold,
                "majority": majority,
                "parsed_samples": parsed_samples,
                "raw_samples": raw_samples,
                "prompt": question,
                "choices": choices,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if gold and majority and majority != gold:
                failures_found += 1
                logger.info(f"SC failure found: {mcqid} (gold={gold}, majority={majority})")
                if args.stop_on_failure:
                    break

    logger.info(f"Done. Failures found: {failures_found}")
    logger.info(f"Saved SC samples to: {output_path}")


if __name__ == "__main__":
    main()

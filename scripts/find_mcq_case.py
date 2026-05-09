#!/usr/bin/env python3
"""
Find a single MCQ error case on the train set matching criteria.
"""

import argparse
import json
import re
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader
from peft import PeftModel

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, parse_mcq_response
from src.data.dataset import MCQDataset, create_data_collator
from src.inference.self_consistency import InferenceEngine
from src.models.llama_model import load_model, load_tokenizer


def parse_json_like(val: str):
    import json
    import ast
    try:
        return json.loads(val)
    except Exception:
        try:
            return ast.literal_eval(val)
        except Exception:
            return {}


def detect_country_confusion_mcq(row, pred_letter: str) -> bool:
    choice_countries = row.get("choice_countries", "")
    if not isinstance(choice_countries, str) or not choice_countries.strip():
        return False
    parsed = parse_json_like(choice_countries)
    if not isinstance(parsed, dict):
        return False
    pred_country = parsed.get(pred_letter, "")
    if not pred_country:
        return False
    gold_country = row.get("country", "")
    target_countries = {"China", "US", "UK", "Iran"}
    return (
        bool(gold_country)
        and pred_country in target_countries
        and pred_country != gold_country
    )


def main():
    parser = argparse.ArgumentParser(description="Find MCQ error case")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/lora_mcq_42_20260119_001531/mcq")
    parser.add_argument("--country", type=str, default="US")
    parser.add_argument("--error_type", type=str, default="missing_cultural_fact")
    parser.add_argument("--output", type=str, default="outputs/mcq_case_us_missing.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = setup_logging()
    set_seed(args.seed)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    load_in_4bit = config.get("model", {}).get("load_in_4bit", True)
    max_length = config.get("data", {}).get("max_seq_length", 512)
    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)

    tokenizer = load_tokenizer(model_name)
    base_model = load_model(model_name=model_name, load_in_4bit=load_in_4bit)
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.eval()

    mcq_df = load_mcq_data(config.get("data", {}).get("train_mcq_path", "data/train_dataset_mcq.csv"))
    mcq_dataset = MCQDataset(
        mcq_df,
        tokenizer,
        max_length=max_length,
        is_training=False,
        answer_format=config.get("data", {}).get("mcq", {}).get("answer_format", "json"),
    )
    mcq_loader = DataLoader(
        mcq_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="mcq"),
    )

    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=False,
        max_new_tokens=max_new_tokens,
    )

    logger.info(f"Searching for {args.error_type} case in country={args.country}...")
    for i, batch in enumerate(mcq_loader):
        results = engine.predict_batch([batch], parse_fn=parse_mcq_response, id_key="mcq_id", show_progress=False)
        for j, result in enumerate(results):
            row_idx = i * args.batch_size + j
            row = mcq_df.iloc[row_idx]
            if row.get("country") != args.country:
                continue
            gold = str(row["answer_idx"]).strip().upper()
            pred = (result.get("answer") or "").strip().upper()
            raw_output = result.get("raw_output", "")
            if pred == gold:
                continue
            # classify
            if args.error_type == "country_confusion":
                if not detect_country_confusion_mcq(row, pred):
                    continue
            elif args.error_type == "missing_cultural_fact":
                if detect_country_confusion_mcq(row, pred):
                    continue
            # save
            case = {
                "task": "MCQ",
                "error_type": args.error_type,
                "country": row.get("country"),
                "id": row.get("MCQID"),
                "question": row.get("prompt"),
                "choices": row.get("choices"),
                "model_output": raw_output,
                "parsed_output": pred,
                "gold": gold,
            }
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(case, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved case to: {output_path}")
            return

    logger.info("No matching case found.")


if __name__ == "__main__":
    main()

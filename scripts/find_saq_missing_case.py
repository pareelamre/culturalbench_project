#!/usr/bin/env python3
"""
Find a single SAQ missing-cultural-fact error case on the train set.
Stops after the first such case is found.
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
from src.data.preprocessing import load_saq_data, parse_saq_response
from src.data.dataset import SAQDataset, create_data_collator
from src.inference.self_consistency import InferenceEngine
from src.models.llama_model import load_model, load_tokenizer


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\\s]", "", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def main():
    parser = argparse.ArgumentParser(description="Find SAQ missing-cultural-fact case")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/lora_saq_42_20260119_001531/saq")
    parser.add_argument("--output", type=str, default="outputs/saq_missing_case.json")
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

    saq_df = load_saq_data(config.get("data", {}).get("train_saq_path", "data/train_dataset_saq.csv"))
    saq_dataset = SAQDataset(
        saq_df,
        tokenizer,
        max_length=max_length,
        max_answer_length=config.get("data", {}).get("saq", {}).get("max_answer_length", 64),
        is_training=False,
        use_english_question=config.get("data", {}).get("saq", {}).get("use_english_question", True),
    )
    saq_loader = DataLoader(
        saq_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="saq"),
    )

    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=False,
        max_new_tokens=max_new_tokens,
    )

    logger.info("Searching for a missing-cultural-fact SAQ error case...")
    for i, batch in enumerate(saq_loader):
        results = engine.predict_batch([batch], parse_fn=parse_saq_response, id_key="id", show_progress=False)
        for j, result in enumerate(results):
            row_idx = i * args.batch_size + j
            row = saq_df.iloc[row_idx]
            primary = str(row.get("primary_answer", "")).strip()
            all_answers = row.get("all_answers", []) or []
            primary_norm = normalize_text(primary)
            all_norm = {normalize_text(a) for a in all_answers if isinstance(a, str)}

            pred_raw = result.get("raw_output", "")
            pred_parsed = result.get("answer", "")
            pred_norm = normalize_text(pred_parsed)

            if pred_norm == primary_norm:
                continue
            if pred_norm in all_norm:
                continue  # ambiguity, not missing cultural fact
            case = {
                "task": "SAQ",
                "error_type": "missing_cultural_fact",
                "country": row.get("country"),
                "id": row.get("ID"),
                "question": row.get("en_question"),
                "model_output": pred_raw,
                "parsed_output": pred_parsed,
                "gold": primary,
            }
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(case, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved case to: {output_path}")
            return

    logger.info("No missing-cultural-fact case found.")


if __name__ == "__main__":
    main()

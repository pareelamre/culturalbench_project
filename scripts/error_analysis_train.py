#!/usr/bin/env python3
"""
Run structured error analysis on the train datasets (MCQ + SAQ).

Produces:
  - outputs/error_analysis_train_summary.json
  - outputs/error_analysis_train_cases.jsonl
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader

from peft import PeftModel

from src.utils import set_seed, setup_logging
from src.data.preprocessing import load_mcq_data, load_saq_data, parse_mcq_response, parse_saq_response
from src.data.dataset import MCQDataset, SAQDataset, create_data_collator
from src.inference.self_consistency import InferenceEngine
from src.models.llama_model import load_model, load_tokenizer


ERROR_TYPES = [
    "format_or_parsing",
    "country_confusion",
    "temporal_drift",
    "ambiguity",
    "missing_cultural_fact",
]


TEMPORAL_PAT = re.compile(
    r"\b(current|currently|now|today|recent|modern|nowadays|these days|"
    r"recently|as of|since|year|century|in \\d{4}|\\d{4})\\b",
    re.IGNORECASE,
)


COUNTRY_TERMS = {
    "US": ["us", "u.s.", "usa", "america", "american", "united states"],
    "UK": ["uk", "u.k.", "britain", "british", "england", "english", "scotland", "wales", "united kingdom"],
    "China": ["china", "chinese", "prc", "peoples republic of china", "people's republic of china"],
    "Iran": ["iran", "iranian", "persian"],
    "CN": ["china", "chinese", "prc", "peoples republic of china", "people's republic of china"],
    "GB": ["uk", "u.k.", "britain", "british", "england", "english", "scotland", "wales", "united kingdom"],
    "IR": ["iran", "iranian", "persian"],
}

COUNTRY_CANON = {
    "CN": "China",
    "China": "China",
    "GB": "UK",
    "UK": "UK",
    "IR": "Iran",
    "Iran": "Iran",
    "US": "US",
}


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\\s]", "", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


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
    # Only treat as country confusion when the predicted choice maps to another
    # target country in the benchmark (not any arbitrary distractor).
    target_countries = {"China", "US", "UK", "Iran"}
    return (
        bool(gold_country)
        and pred_country in target_countries
        and pred_country != gold_country
    )


def detect_country_confusion_saq(country_code: str, pred_text: str) -> bool:
    pred_norm = normalize_text(pred_text)
    if not pred_norm:
        return False
    canon = COUNTRY_CANON.get(country_code, country_code)
    allowed_terms = set(COUNTRY_TERMS.get(canon, [])) | set(COUNTRY_TERMS.get(country_code, []))
    # If prediction mentions any other country term, flag confusion
    for code, terms in COUNTRY_TERMS.items():
        if not terms:
            continue
        if code == country_code or code == canon:
            continue
        for t in terms:
            if t in allowed_terms:
                continue
            if re.search(rf"\\b{re.escape(t)}\\b", pred_norm):
                return True
    return False


def classify_mcq_error(row, pred_letter: str) -> str:
    if not pred_letter or pred_letter not in ["A", "B", "C", "D"]:
        return "format_or_parsing"
    prompt = row.get("prompt", "")
    if TEMPORAL_PAT.search(prompt or ""):
        return "temporal_drift"
    if detect_country_confusion_mcq(row, pred_letter):
        return "country_confusion"
    return "missing_cultural_fact"


def classify_saq_error(row, pred_raw: str, pred_norm: str, primary_norm: str, all_norm: set) -> str:
    if not pred_norm:
        return "format_or_parsing"
    # Penalize overly verbose / list-style answers (formatting mismatch)
    if pred_raw and ("," in pred_raw or ";" in pred_raw or len(pred_norm.split()) > 6):
        return "format_or_parsing"
    if pred_norm in all_norm and pred_norm != primary_norm:
        return "ambiguity"
    question = row.get("en_question", "") or row.get("question", "")
    if TEMPORAL_PAT.search(question or ""):
        return "temporal_drift"
    if detect_country_confusion_saq(row.get("country", ""), pred_raw):
        return "country_confusion"
    return "missing_cultural_fact"


def pick_case(cases_by_type, used_countries, err_type, case, max_cases=1):
    if len(cases_by_type[err_type]) >= max_cases:
        return
    country = case.get("country")
    if country and country in used_countries:
        return
    cases_by_type[err_type].append(case)
    if country:
        used_countries.add(country)


def main():
    parser = argparse.ArgumentParser(description="Train-set error analysis for MCQ/SAQ")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--mcq_checkpoint", type=str, default="checkpoints/lora_mcq_42_20260119_001531/mcq")
    parser.add_argument("--saq_checkpoint", type=str, default="checkpoints/lora_saq_42_20260119_001531/saq")
    parser.add_argument("--output", type=str, default="outputs/error_analysis_train_summary.json")
    parser.add_argument("--cases_output", type=str, default="outputs/error_analysis_train_cases.jsonl")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return_args = parser.parse_args()

    logger = setup_logging()
    set_seed(return_args.seed)

    with open(return_args.config, "r") as f:
        config = yaml.safe_load(f)

    model_name = config.get("model", {}).get("name", "meta-llama/Meta-Llama-3-8B-Instruct")
    load_in_4bit = config.get("model", {}).get("load_in_4bit", True)
    max_length = config.get("data", {}).get("max_seq_length", 512)
    max_new_tokens = config.get("inference", {}).get("max_new_tokens", 64)

    output_path = Path(return_args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cases_path = Path(return_args.cases_output)
    cases_path.parent.mkdir(parents=True, exist_ok=True)

    def load_checkpoint_model(checkpoint_path: str):
        """Load either full finetune or PEFT adapter from a checkpoint path."""
        from transformers import AutoModelForCausalLM

        config_path = Path(checkpoint_path) / "adapter_config.json"
        if config_path.exists():
            base = load_model(model_name=model_name, load_in_4bit=load_in_4bit)
            model = PeftModel.from_pretrained(base, checkpoint_path)
            model.eval()
            return model

        # Full finetune checkpoint
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        model.eval()
        return model

    # --- MCQ ---
    logger.info("Loading tokenizer and MCQ model...")
    tokenizer = load_tokenizer(model_name)
    mcq_model = load_checkpoint_model(return_args.mcq_checkpoint)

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
        batch_size=return_args.batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="mcq"),
    )
    mcq_engine = InferenceEngine(
        model=mcq_model,
        tokenizer=tokenizer,
        use_self_consistency=False,
        max_new_tokens=max_new_tokens,
    )
    mcq_results = mcq_engine.predict_batch(mcq_loader, parse_fn=parse_mcq_response, id_key="mcq_id", show_progress=True)

    mcq_counts = Counter()
    mcq_total_errors = 0
    cases_by_type = defaultdict(list)
    used_countries = set()

    for i, result in enumerate(mcq_results):
        row = mcq_df.iloc[i]
        gold = str(row["answer_idx"]).strip().upper()
        pred = (result.get("answer") or "").strip().upper()
        raw_output = result.get("raw_output", "")
        if pred == gold:
            continue
        mcq_total_errors += 1
        err_type = classify_mcq_error(row, pred)
        mcq_counts[err_type] += 1

        case = {
            "task": "MCQ",
            "error_type": err_type,
            "country": row.get("country"),
            "id": row.get("MCQID"),
            "question": row.get("prompt"),
            "choices": row.get("choices"),
            "model_output": raw_output,
            "parsed_output": pred,
            "gold": gold,
        }
        pick_case(cases_by_type, used_countries, err_type, case, max_cases=1)

    # Cleanup MCQ model to free memory
    del mcq_model
    torch.cuda.empty_cache()

    # --- SAQ ---
    logger.info("Loading SAQ model...")
    saq_model = load_checkpoint_model(return_args.saq_checkpoint)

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
        batch_size=return_args.batch_size,
        shuffle=False,
        collate_fn=create_data_collator(tokenizer, task="saq"),
    )
    saq_engine = InferenceEngine(
        model=saq_model,
        tokenizer=tokenizer,
        use_self_consistency=False,
        max_new_tokens=max_new_tokens,
    )
    saq_results = saq_engine.predict_batch(saq_loader, parse_fn=parse_saq_response, id_key="id", show_progress=True)

    saq_counts = Counter()
    saq_total_errors = 0

    for i, result in enumerate(saq_results):
        row = saq_df.iloc[i]
        primary = str(row.get("primary_answer", "")).strip()
        all_answers = row.get("all_answers", []) or []
        primary_norm = normalize_text(primary)
        all_norm = {normalize_text(a) for a in all_answers if isinstance(a, str)}

        pred_raw = result.get("raw_output", "")
        pred_parsed = result.get("answer", "")
        pred_norm = normalize_text(pred_parsed)

        if pred_norm == primary_norm:
            continue
        saq_total_errors += 1
        err_type = classify_saq_error(row, pred_raw, pred_norm, primary_norm, all_norm)
        saq_counts[err_type] += 1

        case = {
            "task": "SAQ",
            "error_type": err_type,
            "country": row.get("country"),
            "id": row.get("ID"),
            "question": row.get("en_question"),
            "model_output": pred_raw,
            "parsed_output": pred_parsed,
            "gold": primary,
        }
        pick_case(cases_by_type, used_countries, err_type, case, max_cases=1)

    # Prepare summary
    summary = {
        "mcq": {
            "total": len(mcq_df),
            "errors": mcq_total_errors,
            "counts": {k: mcq_counts.get(k, 0) for k in ERROR_TYPES},
        },
        "saq": {
            "total": len(saq_df),
            "errors": saq_total_errors,
            "counts": {k: saq_counts.get(k, 0) for k in ERROR_TYPES},
            "note": "SAQ correctness uses primary_answer; answers matching other annotations are counted as ambiguity errors.",
        },
        "error_types": ERROR_TYPES,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with cases_path.open("w", encoding="utf-8") as f:
        for err_type in ERROR_TYPES:
            for case in cases_by_type.get(err_type, []):
                f.write(json.dumps(case, ensure_ascii=False) + "\n")

    logger.info(f"Saved summary to: {output_path}")
    logger.info(f"Saved cases to: {cases_path}")


if __name__ == "__main__":
    main()

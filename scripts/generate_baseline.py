#!/usr/bin/env python3
"""
Generate predictions using base Llama-3 model (zero-shot baseline).

Usage:
    python scripts/generate_baseline.py --task both --output_dir ./submissions/baseline
"""

import os
import sys
import argparse
import ast
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import load_mcq_data, load_saq_data
from src.models.llama_model import load_model, load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def format_llama3_prompt(system_content: str, user_content: str) -> str:
    """Format prompt for Llama-3-Instruct."""
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_content}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def create_mcq_prompt(question: str, options: dict) -> str:
    """Create MCQ prompt."""
    ordered = [f"{k}. {options[k]}" for k in ["A", "B", "C", "D"] if k in options]
    options_text = "\n".join(ordered)
    return f"""Answer the following multiple choice question about cultural knowledge.

Question: {question}

{options_text}

Reply with ONLY the letter (A, B, C, or D)."""


def create_saq_prompt(question: str) -> str:
    """Create SAQ prompt."""
    return f"""Answer the following question about cultural knowledge.

Question: {question}

Provide a brief, accurate answer (1-3 words if possible)."""


def parse_mcq_response(response: str) -> str:
    """Parse MCQ response."""
    import re
    response = response.strip()
    if not response:
        return "A"

    try:
        json_match = re.search(r'\{[^}]*"answer_choice"[^}]*\}', response)
        if json_match:
            parsed = json.loads(json_match.group())
            answer = str(parsed.get("answer_choice", "")).strip().upper()
            if answer in ["A", "B", "C", "D"]:
                return answer
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass

    patterns = [
        r'"answer_choice"\s*:\s*"([A-D])"',            # JSON format
        r'\b([A-D])\b(?:\s*\.|$)',                      # Standalone letter
        r'\(([A-D])\)',                                 # Letter in parentheses
        r'(?:answer|choice)(?:\s*:)?\s*([A-D])\b',       # "Answer: A"
        r'^([A-D])$',                                   # Just the letter
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return "A"


def _parse_choices(value) -> dict:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
    return parsed if isinstance(parsed, dict) else {}


def _get_mcq_prompt_and_system(row) -> tuple:
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        user_prompt = prompt.strip()
        system_prompt = (
            "You are a cultural knowledge expert. "
            'Respond ONLY with JSON: {"answer_choice": "X"} where X is A, B, C, or D.'
        )
        return user_prompt, system_prompt, user_prompt

    question = row.get("question", row.get("en_question", ""))
    options = {}
    choices = row.get("choices_dict")
    if isinstance(choices, dict) and choices:
        options = {k: str(v) for k, v in choices.items()}
    else:
        options = _parse_choices(row.get("choices"))
        if not options:
            options = {k: str(row.get(k, "")) for k in ["A", "B", "C", "D"] if k in row}

    user_prompt = create_mcq_prompt(question, options)
    system_prompt = "You are a cultural knowledge expert. Answer with ONLY the letter (A, B, C, or D)."
    return user_prompt, system_prompt, question


def parse_saq_response(response: str) -> str:
    """Parse SAQ response."""
    response = response.strip()
    # Take first line, remove quotes
    first_line = response.split("\n")[0].strip()
    first_line = first_line.strip('"\'')
    # Limit length
    if len(first_line) > 100:
        first_line = first_line[:100]
    return first_line if first_line else response[:50]


def generate_predictions(model, tokenizer, test_df, task, max_new_tokens=64):
    """Generate predictions."""
    device = next(model.parameters()).device
    
    # CRITICAL: Disable KV cache
    model.config.use_cache = False
    if hasattr(model, 'base_model'):
        model.base_model.config.use_cache = False
    
    results = []
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=f"Base {task.upper()}"):
        if task == "mcq":
            item_id = row.get("MCQID", f"mcq_{idx}")
            user_prompt, system_prompt, question = _get_mcq_prompt_and_system(row)
            gen_tokens = 10
        else:
            question = row.get("en_question", row.get("question", ""))
            item_id = row.get("ID", f"saq_{idx}")
            user_prompt = create_saq_prompt(question)
            system_prompt = "You are a cultural knowledge expert. Provide brief, accurate answers."
            gen_tokens = max_new_tokens
        
        formatted = format_llama3_prompt(system_prompt, user_prompt)
        
        # Fresh tokenization each time
        inputs = tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=False,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=gen_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=False,  # CRITICAL: Disable cache during generation
            )
        
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[0, input_len:]
        response = tokenizer.decode(generated, skip_special_tokens=True)
        
        if task == "mcq":
            parsed = parse_mcq_response(response)
        else:
            parsed = parse_saq_response(response)
        
        if idx < 5:
            logger.info(f"Q: {question[:50]}... | Raw: '{response}' | Parsed: {parsed}")
        
        results.append({"id": item_id, "response": response, "parsed": parsed})
        
        # Clear cache periodically
        if idx % 50 == 0:
            torch.cuda.empty_cache()
    
    return pd.DataFrame(results)

def format_mcq_submission(results_df):
    """Format MCQ for submission."""
    rows = []
    for _, row in results_df.iterrows():
        answer = row["parsed"]
        rows.append({
            "MCQID": row["id"],
            "A": "True" if answer == "A" else "False",
            "B": "True" if answer == "B" else "False",
            "C": "True" if answer == "C" else "False",
            "D": "True" if answer == "D" else "False",
        })
    return pd.DataFrame(rows)


def format_saq_submission(results_df):
    """Format SAQ for submission."""
    return pd.DataFrame({"ID": results_df["id"], "answer": results_df["parsed"]})


def main():
    parser = argparse.ArgumentParser(description="Base model predictions (zero-shot)")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--task", type=str, choices=["mcq", "saq", "both"], default="both")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./submissions/baseline")
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load base model
    logger.info(f"Loading base model: {args.model_name}")
    model = load_model(args.model_name, load_in_4bit=args.load_in_4bit)
    model.eval()
    tokenizer = load_tokenizer(args.model_name)
    
    # MCQ
    if args.task in ["mcq", "both"]:
        mcq_test_df = load_mcq_data(os.path.join(args.data_dir, "test_dataset_mcq.csv"))
        logger.info(f"Running base model on {len(mcq_test_df)} MCQ samples")
        
        mcq_results = generate_predictions(model, tokenizer, mcq_test_df, "mcq")
        mcq_submission = format_mcq_submission(mcq_results)
        mcq_output = os.path.join(args.output_dir, "mcq_prediction.tsv")
        mcq_submission.to_csv(mcq_output, sep="\t", index=False)
        logger.info(f"Saved MCQ to {mcq_output}")
    
    # SAQ
    if args.task in ["saq", "both"]:
        saq_test_df = load_saq_data(os.path.join(args.data_dir, "test_dataset_saq.csv"))
        logger.info(f"Running base model on {len(saq_test_df)} SAQ samples")
        
        saq_results = generate_predictions(model, tokenizer, saq_test_df, "saq")
        saq_submission = format_saq_submission(saq_results)
        saq_output = os.path.join(args.output_dir, "saq_prediction.tsv")
        saq_submission.to_csv(saq_output, sep="\t", index=False)
        logger.info(f"Saved SAQ to {saq_output}")
    
    # Zip
    if args.task == "both":
        import zipfile
        zip_path = os.path.join(args.output_dir, "submission.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(os.path.join(args.output_dir, "mcq_prediction.tsv"), "mcq_prediction.tsv")
            zf.write(os.path.join(args.output_dir, "saq_prediction.tsv"), "saq_prediction.tsv")
        logger.info(f"Created {zip_path}")


if __name__ == "__main__":
    main()

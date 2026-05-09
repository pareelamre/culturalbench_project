#!/usr/bin/env python3
"""
Precompute RAG context for CulturalBench datasets.

Usage:
  python scripts/precompute_rag_context.py \
    --task mcq \
    --input data/train_dataset_mcq.csv \
    --output data/train_dataset_mcq_rag.csv \
    --faiss_index rag_data/faiss_e5.index \
    --wikivoyage rag_data/wikivoyage_passages.json \
    --top_k 5 \
    --max_context 1500
"""

import argparse
import logging
import os
import sys
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.run_rag_inference import WikivoyageRAG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _select_query(row: pd.Series, task: str) -> str:
    if task == "mcq":
        prompt = row.get("prompt", "")
        question = row.get("question", "")
        if isinstance(question, str) and question.strip():
            query = question
        else:
            query = _extract_mcq_question_from_prompt(prompt)
    else:
        query = row.get("en_question", "")
        if not isinstance(query, str) or not query.strip():
            query = row.get("question", "")
    return str(query) if query is not None else ""


def _extract_mcq_question_from_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        return ""
    text = prompt.strip()
    if not text:
        return ""
    # Prefer everything before the standard instruction or choices block.
    match = re.match(r"^(.*?)(?:\\s*Without any explanation|\\n\\nA\\.|\\nA\\.)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: first line
    return text.splitlines()[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute RAG context for training data")
    parser.add_argument("--task", type=str, required=True, choices=["mcq", "saq"])
    parser.add_argument("--input", type=str, required=True, help="Input CSV path")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path")
    parser.add_argument("--faiss_index", type=str, required=True, help="Path to faiss_e5.index")
    parser.add_argument("--wikivoyage", type=str, required=True, help="Path to wikivoyage passages JSON")
    parser.add_argument("--top_k", type=int, default=5, help="Number of passages to retrieve")
    parser.add_argument("--max_context", type=int, default=1500, help="Max context characters")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing rag_context column if present",
    )
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.input)

    if "rag_context" in df.columns and not args.overwrite:
        raise ValueError("rag_context column already exists. Use --overwrite to replace it.")

    # Load RAG
    rag = WikivoyageRAG(
        faiss_index_path=args.faiss_index,
        passages_path=args.wikivoyage,
    )
    rag.load()

    # Compute contexts
    contexts = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"RAG {args.task.upper()}"):
        query = _select_query(row, args.task)
        context = rag.get_context(query, top_k=args.top_k, max_chars=args.max_context)
        contexts.append(context)

    df["rag_context"] = contexts

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info("Saved dataset with rag_context to %s", args.output)


if __name__ == "__main__":
    main()

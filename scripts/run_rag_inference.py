#!/usr/bin/env python3
"""
RAG Integration for CulturalBench using Wikivoyage + FAISS.

This integrates your existing E5/FAISS index with the fine-tuned Llama model.

Usage:
    python scripts/run_rag_inference.py \
        --mcq_checkpoint ./checkpoints/full_finetune_mcq_*/mcq \
        --saq_checkpoint ./checkpoints/full_finetune_saq_*/saq \
        --faiss_index ./rag_data/faiss_e5.index \
        --wikivoyage ./rag_data/wikivoyage_passages.json \
        --top_k 5
"""

import os
import sys
import json
import ast
import argparse
import logging
import re
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import load_mcq_data, load_saq_data
from src.models.llama_model import load_model, load_tokenizer
from src.data.preprocessing import (
    parse_mcq_response,
    parse_saq_response,
    create_mcq_prompt,
    create_saq_prompt,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class WikivoyageRAG:
    """
    RAG system using your existing Wikivoyage FAISS index.
    """
    
    def __init__(
        self,
        faiss_index_path: str,
        passages_path: str,
        embedding_model: str = "intfloat/e5-base-v2",
    ):
        """
        Initialize RAG with existing index.
        
        Args:
            faiss_index_path: Path to faiss_e5.index
            passages_path: Path to wikivoyage passages JSON
            embedding_model: Must match the model used to build index
        """
        self.faiss_index_path = faiss_index_path
        self.passages_path = passages_path
        self.embedding_model_name = embedding_model
        
        self.index = None
        self.passages = None
        self.model = None
        
    def load(self):
        """Load FAISS index, passages, and embedding model."""
        import faiss
        from sentence_transformers import SentenceTransformer
        
        # Load FAISS index
        logger.info(f"Loading FAISS index from {self.faiss_index_path}")
        self.index = faiss.read_index(self.faiss_index_path)
        logger.info(f"Loaded index with {self.index.ntotal} vectors")
        
        # Load passages
        logger.info(f"Loading passages from {self.passages_path}")
        with open(self.passages_path, "r", encoding="utf-8") as f:
            self.passages = json.load(f)
        logger.info(f"Loaded {len(self.passages)} passages")
        
        # Load embedding model (E5)
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.model = SentenceTransformer(self.embedding_model_name)
        
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant passages.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of passages with scores
        """
        # E5 requires "query: " prefix
        query_text = f"query: {query}"
        
        # Encode query
        q_vec = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")
        
        # Search
        distances, indices = self.index.search(q_vec, top_k)
        
        # Gather results
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx >= 0 and idx < len(self.passages):
                passage = self.passages[idx]
                results.append({
                    "id": passage.get("id", idx),
                    "title": passage.get("title", "Unknown"),
                    "text": passage.get("passage", passage.get("text", "")),
                    "score": float(score),
                })
        
        return results
    
    def get_context(self, query: str, top_k: int = 5, max_chars: int = 2000) -> str:
        """
        Get formatted context string for RAG.
        
        Args:
            query: Search query
            top_k: Number of passages to retrieve
            max_chars: Maximum context length
            
        Returns:
            Formatted context string
        """
        results = self.search(query, top_k=top_k)
        
        context_parts = []
        total_chars = 0
        
        for r in results:
            text = r["text"]
            title = r["title"]
            
            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 100:
                    text = text[:remaining] + "..."
                else:
                    break
            
            context_parts.append(f"[{title}]: {text}")
            total_chars += len(text)
        
        return "\n\n".join(context_parts)


def format_llama3_prompt(system_content: str, user_content: str) -> str:
    """Manually format prompt for Llama-3-Instruct (no Jinja2 needed)."""
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_content}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_content}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def create_rag_prompt_mcq(
    question: str,
    options: Dict[str, str],
    context: str,
) -> str:
    """Create RAG-augmented MCQ prompt."""
    options_text = "\n".join([f"{k}. {v}" for k, v in options.items()])
    
    return f"""Use the following cultural knowledge to help answer the question.

Context:
{context}

Question: {question}

{options_text}

What is the correct answer? Reply with ONLY the letter (A, B, C, or D)."""


def create_rag_prompt_mcq_from_prompt(prompt: str, context: str) -> str:
    """Create RAG-augmented MCQ prompt when dataset already includes choices."""
    return f"""Use the following cultural knowledge to help answer the question.

Context:
{context}

{prompt}"""


def _parse_choices(value) -> Dict[str, str]:
    if isinstance(value, dict):
        return {k: str(v) for k, v in value.items()}
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
    return {k: str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}


def _extract_mcq_question_from_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        return ""
    text = prompt.strip()
    if not text:
        return ""
    match = re.match(r"^(.*?)(?:\\s*Without any explanation|\\n\\nA\\.|\\nA\\.)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.splitlines()[0].strip()


def create_rag_prompt_saq(question: str, context: str) -> str:
    """Create RAG-augmented SAQ prompt."""
    return f"""Use the following travel and cultural knowledge to help answer the question.

Context:
{context}

Question: {question}

Provide a brief, accurate answer (1-3 words if possible)."""


def parse_mcq_response_rag(response: str) -> str:
    """Parse MCQ response - more robust version."""
    response = response.strip().upper()
    
    # Direct single letter
    if response in ["A", "B", "C", "D"]:
        return response
    
    # First character is the answer
    if response and response[0] in ["A", "B", "C", "D"]:
        return response[0]
    
    # Pattern: "The answer is X" or "Answer: X"
    match = re.search(r"(?:answer|correct|choice)[\s:is]*([A-D])", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # Pattern: standalone letter with punctuation "A." "B)" etc.
    match = re.search(r"\b([A-D])[.\):\s]", response)
    if match:
        return match.group(1).upper()
    
    # JSON pattern {"answer_choice": "A"}
    match = re.search(r'"answer_choice"[\s:]*"([A-D])"', response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # Last resort: find any A, B, C, D in response
    for letter in ["A", "B", "C", "D"]:
        if letter in response.upper():
            return letter
    
    # Default (but log warning)
    logger.warning(f"Could not parse MCQ response: {response[:100]}")
    return "A"


def run_rag_inference(
    model,
    tokenizer,
    rag: WikivoyageRAG,
    test_df: pd.DataFrame,
    task: str,
    top_k: int = 5,
    max_context_chars: int = 1500,
    max_new_tokens: int = 64,
    mcq_answer_format: str = "json",
) -> pd.DataFrame:
    """Run inference with RAG augmentation."""
    
    device = next(model.parameters()).device
    results = []
    
    # Disable caching for the model
    model.config.use_cache = False
    if hasattr(model, 'base_model'):
        model.base_model.config.use_cache = False

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=f"RAG {task.upper()}"):
        # Get question/prompt
        if task == "mcq":
            prompt = row.get("prompt", "")
            question = row.get("question", row.get("en_question", ""))
            options = {}
            choices_dict = row.get("choices_dict")
            if isinstance(choices_dict, dict) and choices_dict:
                options = {k: str(v) for k, v in choices_dict.items()}
            else:
                options = _parse_choices(row.get("choices"))
                if not options:
                    options = {
                        "A": str(row.get("A", "")),
                        "B": str(row.get("B", "")),
                        "C": str(row.get("C", "")),
                        "D": str(row.get("D", "")),
                    }
            item_id = row.get("MCQID", f"mcq_{idx}")
            if isinstance(question, str) and question.strip():
                query_text = question
            else:
                query_text = _extract_mcq_question_from_prompt(prompt)
        else:
            question = row.get("en_question", row.get("question", ""))
            item_id = row.get("ID", f"saq_{idx}")
            query_text = question if isinstance(question, str) else ""
        
        # Retrieve context - use less context for MCQ
        context_chars = 1500 if task == "mcq" else max_context_chars
        context = rag.get_context(query_text, top_k=top_k, max_chars=context_chars)
        
        # Create augmented prompt (aligned with training prompts)
        if task == "mcq":
            formatted = create_mcq_prompt(
                prompt.strip() if isinstance(prompt, str) else str(question),
                context=context,
                answer_format=mcq_answer_format,
            )
        else:
            formatted = create_saq_prompt(
                question,
                context=context,
            )
        
        # Tokenize
        inputs = tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding = False,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate - shorter for MCQ
        gen_tokens = 20 if task == "mcq" else max_new_tokens
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=gen_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=False,
            )
        
        # Decode
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[0, input_len:]
        response = tokenizer.decode(generated, skip_special_tokens=True)
        
        # Parse response
        if task == "mcq":
            parsed = parse_mcq_response(response)
        else:
            parsed = parse_saq_response(response)
        
        # Debug: print first 10 responses
        if idx < 10:
            debug_q = question if isinstance(question, str) and question.strip() else prompt
            debug_q = debug_q if isinstance(debug_q, str) else ""
            logger.info(f"Q: {debug_q[:50]}... | Raw: '{response}' | Parsed: {parsed}")
        
        results.append({
            "id": item_id,
            "response": response,
            "parsed": parsed,
        })
    
    return pd.DataFrame(results)


def format_mcq_submission(results_df: pd.DataFrame) -> pd.DataFrame:
    """Format MCQ results for submission."""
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


def format_saq_submission(results_df: pd.DataFrame) -> pd.DataFrame:
    """Format SAQ results for submission."""
    return pd.DataFrame({
        "ID": results_df["id"],
        "answer": results_df["parsed"],
    })


def load_checkpoint_model(checkpoint_path: str, model_name: str):
    """Load model - handles both PEFT adapters and full fine-tuned models."""
    from transformers import AutoModelForCausalLM
    
    adapter_config_path = os.path.join(checkpoint_path, "adapter_config.json")
    
    # Check if this is a PEFT adapter or full fine-tuned model
    if os.path.exists(adapter_config_path):
        # PEFT adapter (LoRA, IA3, etc.)
        logger.info(f"Loading PEFT adapter from {checkpoint_path}")
        from peft import PeftModel
        base_model = load_model(model_name, load_in_4bit=True)
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
    else:
        # Full fine-tuned model
        logger.info(f"Loading full fine-tuned model from {checkpoint_path}")
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="RAG inference for CulturalBench")
    
    # Model - separate checkpoints for MCQ and SAQ
    parser.add_argument("--mcq_checkpoint", type=str, required=True, help="MCQ model checkpoint path")
    parser.add_argument("--saq_checkpoint", type=str, required=True, help="SAQ model checkpoint path")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    
    # RAG
    parser.add_argument("--faiss_index", type=str, required=True, help="Path to faiss_e5.index")
    parser.add_argument("--wikivoyage", type=str, required=True, help="Path to wikivoyage passages JSON")
    parser.add_argument("--top_k", type=int, default=5, help="Number of passages to retrieve")
    parser.add_argument("--max_context", type=int, default=1500, help="Max context characters")
    parser.add_argument(
        "--mcq_answer_format",
        type=str,
        choices=["json", "letter"],
        default="json",
        help="MCQ answer format to match training prompts",
    )
    
    # Task
    parser.add_argument("--task", type=str, choices=["mcq", "saq", "both"], default="both")
    
    # Data
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./submissions")
    
    args = parser.parse_args()
    
    # Load RAG
    logger.info("Loading RAG system...")
    rag = WikivoyageRAG(
        faiss_index_path=args.faiss_index,
        passages_path=args.wikivoyage,
    )
    rag.load()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    tokenizer = load_tokenizer(args.model_name)
    
    # ===================== MCQ =====================
    if args.task in ["mcq", "both"]:
        if not args.mcq_checkpoint:
            raise ValueError("--mcq_checkpoint required for MCQ task")
        
        mcq_model = load_checkpoint_model(args.mcq_checkpoint, args.model_name)
        mcq_model.config.use_cache = False
        
        mcq_test_df = load_mcq_data(os.path.join(args.data_dir, "test_dataset_mcq.csv"))
        logger.info(f"Running RAG inference on {len(mcq_test_df)} MCQ samples")
        
        mcq_results_df = run_rag_inference(
            model=mcq_model,
            tokenizer=tokenizer,
            rag=rag,
            test_df=mcq_test_df,
            task="mcq",
            top_k=args.top_k,
            max_context_chars=args.max_context,
            mcq_answer_format=args.mcq_answer_format,
        )
        
        mcq_submission_df = format_mcq_submission(mcq_results_df)
        mcq_output_file = os.path.join(args.output_dir, "mcq_prediction.tsv")
        mcq_submission_df.to_csv(mcq_output_file, sep="\t", index=False)
        logger.info(f"Saved MCQ predictions to {mcq_output_file}")
        
        del mcq_model
        torch.cuda.empty_cache()
    
    # ===================== SAQ =====================
    if args.task in ["saq", "both"]:
        if not args.saq_checkpoint:
            raise ValueError("--saq_checkpoint required for SAQ task")
        
        saq_model = load_checkpoint_model(args.saq_checkpoint, args.model_name)
        saq_model.config.use_cache = False
        
        saq_test_df = load_saq_data(os.path.join(args.data_dir, "test_dataset_saq.csv"))
        logger.info(f"Running RAG inference on {len(saq_test_df)} SAQ samples")
        
        saq_results_df = run_rag_inference(
            model=saq_model,
            tokenizer=tokenizer,
            rag=rag,
            test_df=saq_test_df,
            task="saq",
            top_k=args.top_k,
            max_context_chars=args.max_context,
        )
        
        saq_submission_df = format_saq_submission(saq_results_df)
        saq_output_file = os.path.join(args.output_dir, "saq_prediction.tsv")
        saq_submission_df.to_csv(saq_output_file, sep="\t", index=False)
        logger.info(f"Saved SAQ predictions to {saq_output_file}")
    
    # Create zip if both tasks
    if args.task == "both":
        import zipfile
        zip_path = os.path.join(args.output_dir, "submission.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(os.path.join(args.output_dir, "mcq_prediction.tsv"), "mcq_prediction.tsv")
            zf.write(os.path.join(args.output_dir, "saq_prediction.tsv"), "saq_prediction.tsv")
        logger.info(f"Created submission zip: {zip_path}")


if __name__ == "__main__":
    main()

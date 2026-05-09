"""Prediction and inference utilities."""

import logging
from typing import List, Dict, Any, Optional
from collections import Counter

import torch
import pandas as pd
from tqdm import tqdm

from ..data.preprocessing import (
    create_mcq_prompt,
    create_saq_prompt,
    parse_mcq_response,
    parse_saq_response,
)

logger = logging.getLogger(__name__)


class Predictor:
    """Prediction class for CulturalBench tasks."""
    
    def __init__(
        self,
        model,
        tokenizer,
        task: str = "mcq",
        generation_config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.task = task
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.generation_config = generation_config or {
            "max_new_tokens": 32 if task == "mcq" else 64,
            "do_sample": False,
            "temperature": 0.1,
        }
        self.generation_config["pad_token_id"] = tokenizer.pad_token_id
        self.generation_config["eos_token_id"] = tokenizer.eos_token_id
        
        self.model.eval()
    
    def predict_single(self, prompt: str) -> str:
        """Generate prediction for a single prompt."""
        inputs = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **self.generation_config)
        
        input_len = inputs["input_ids"].shape[1]
        decoded = self.tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True)
        
        return parse_mcq_response(decoded) if self.task == "mcq" else parse_saq_response(decoded)
    
    def predict_batch(self, prompts: List[str], batch_size: int = 8) -> List[str]:
        """Generate predictions for a batch of prompts."""
        predictions = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc=f"Predicting"):
            batch = prompts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **self.generation_config)
            
            input_len = inputs["input_ids"].shape[1]
            for output in outputs:
                decoded = self.tokenizer.decode(output[input_len:], skip_special_tokens=True)
                pred = parse_mcq_response(decoded) if self.task == "mcq" else parse_saq_response(decoded)
                predictions.append(pred)
        
        return predictions
    
    def predict_with_self_consistency(self, prompt: str, n: int = 5, temp: float = 0.7) -> str:
        """Use self-consistency (majority voting)."""
        config = self.generation_config.copy()
        config["do_sample"] = True
        config["temperature"] = temp
        
        preds = []
        for _ in range(n):
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **config)
            decoded = self.tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            pred = parse_mcq_response(decoded) if self.task == "mcq" else parse_saq_response(decoded)
            preds.append(pred)
        
        return Counter(preds).most_common(1)[0][0]


def generate_predictions(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    task: str = "mcq",
    batch_size: int = 8,
    few_shot_examples: Optional[List[Dict]] = None,
    mcq_answer_format: str = "json",
) -> pd.DataFrame:
    """Generate predictions for test data."""
    predictor = Predictor(model=model, tokenizer=tokenizer, task=task)
    
    # Create prompts
    prompts = []
    if task == "mcq":
        for _, row in test_df.iterrows():
            prompts.append(
                create_mcq_prompt(
                    row["prompt"],
                    few_shot_examples=few_shot_examples,
                    answer_format=mcq_answer_format,
                )
            )
    else:
        for _, row in test_df.iterrows():
            prompts.append(create_saq_prompt(row["en_question"], few_shot_examples=few_shot_examples))
    
    # Generate predictions
    predictions = predictor.predict_batch(prompts, batch_size=batch_size)
    
    # Create output DataFrame
    if task == "mcq":
        result_df = pd.DataFrame({
            "MCQID": test_df["MCQID"],
            "prediction": predictions,
        })
    else:
        result_df = pd.DataFrame({
            "ID": test_df["ID"],
            "prediction": predictions,
        })
    
    return result_df

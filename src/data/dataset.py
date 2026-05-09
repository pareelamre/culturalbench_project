"""PyTorch Dataset classes for CulturalBench."""

from typing import Optional, Callable

import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import (
    load_mcq_data,
    load_saq_data,
    create_mcq_prompt,
    create_saq_prompt,
)


class CulturalBenchDataset(Dataset):
    """Base dataset class for CulturalBench tasks."""
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        is_training: bool = True,
    ):
        """
        Initialize dataset.
        
        Args:
            data: DataFrame with task data
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            is_training: Whether this is training data
        """
        self.data = data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_training = is_training
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> dict:
        raise NotImplementedError("Subclasses must implement __getitem__")


class MCQDataset(CulturalBenchDataset):
    """Dataset for Multiple Choice Questions."""
    
    ANSWER_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}
    REVERSE_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        is_training: bool = True,
        few_shot_examples: Optional[list] = None,
        answer_format: str = "json",
    ):
        """
        Initialize MCQ dataset.
        
        Args:
            data: DataFrame with MCQ data
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            is_training: Whether this is training data
            few_shot_examples: Optional few-shot examples to include
            answer_format: "json" or "letter" output format
        """
        super().__init__(data, tokenizer, max_length, is_training)
        self.few_shot_examples = few_shot_examples
        self.answer_format = (answer_format or "json").strip().lower()
    
    def __getitem__(self, idx: int) -> dict:
        row = self.data.iloc[idx]
        
        # Create prompt
        context = row.get("rag_context")
        if not isinstance(context, str) or not context.strip():
            context = None
        prompt = create_mcq_prompt(
            question=row["prompt"],
            few_shot_examples=self.few_shot_examples,
            context=context,
            answer_format=self.answer_format,
        )
        
        # Tokenize input
        encoded = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "mcq_id": row["MCQID"],
            "id": row["ID"],
            "country": row["country"],
        }
        
        # Add labels for training
        if self.is_training and "answer_idx" in row:
            answer = row["answer_idx"]
            
            # Create target response
            if self.answer_format == "letter":
                target_response = str(answer)
            else:
                target_response = f'{{"answer_choice": "{answer}"}}'
            
            # Tokenize full sequence (prompt + response)
            full_text = prompt + target_response
            full_encoded = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            # Create labels (mask prompt tokens with -100)
            labels = full_encoded["input_ids"].squeeze(0).clone()
            prompt_len = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            labels[:prompt_len] = -100  # Ignore prompt in loss
            
            item["input_ids"] = full_encoded["input_ids"].squeeze(0)
            item["attention_mask"] = full_encoded["attention_mask"].squeeze(0)
            item["labels"] = labels
            item["answer"] = answer
        
        return item


class SAQDataset(CulturalBenchDataset):
    """Dataset for Short Answer Questions."""
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        max_answer_length: int = 64,
        is_training: bool = True,
        use_english_question: bool = True,
        few_shot_examples: Optional[list] = None,
    ):
        """
        Initialize SAQ dataset.
        
        Args:
            data: DataFrame with SAQ data
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            max_answer_length: Maximum answer length
            is_training: Whether this is training data
            use_english_question: Whether to use English question version
            few_shot_examples: Optional few-shot examples to include
        """
        super().__init__(data, tokenizer, max_length, is_training)
        self.max_answer_length = max_answer_length
        self.use_english_question = use_english_question
        self.few_shot_examples = few_shot_examples
    
    def __getitem__(self, idx: int) -> dict:
        row = self.data.iloc[idx]
        
        # Get question text
        question = row["en_question"] if self.use_english_question else row["question"]
        
        # Create prompt
        context = row.get("rag_context")
        if not isinstance(context, str) or not context.strip():
            context = None
        prompt = create_saq_prompt(
            question=question,
            country=row.get("country"),
            few_shot_examples=self.few_shot_examples,
            context=context,
        )
        
        # Tokenize input
        encoded = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "id": row["ID"],
            "country": row["country"],
            "question": question,
        }
        
        # Add labels for training
        if self.is_training and "primary_answer" in row:
            answer = str(row["primary_answer"])
            
            # Create full sequence (prompt + response)
            full_text = prompt + answer
            full_encoded = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            # Create labels (mask prompt tokens with -100)
            labels = full_encoded["input_ids"].squeeze(0).clone()
            prompt_len = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            labels[:prompt_len] = -100  # Ignore prompt in loss
            
            item["input_ids"] = full_encoded["input_ids"].squeeze(0)
            item["attention_mask"] = full_encoded["attention_mask"].squeeze(0)
            item["labels"] = labels
            item["answer"] = answer
            
            # Store all valid answers for evaluation
            if "all_answers" in row:
                item["all_answers"] = row["all_answers"]
        
        return item


def create_data_collator(tokenizer, task: str = "mcq"):
    """
    Create a data collator for batching.
    
    Args:
        tokenizer: HuggingFace tokenizer
        task: Task type ('mcq' or 'saq')
        
    Returns:
        Collator function
    """
    def collate_fn(batch):
        # Separate tensor fields from metadata
        tensor_keys = ["input_ids", "attention_mask", "labels"]
        metadata_keys = ["mcq_id", "id", "country", "answer", "question", "all_answers"]
        
        collated = {}
        
        # Stack tensor fields
        for key in tensor_keys:
            if key in batch[0]:
                collated[key] = torch.stack([item[key] for item in batch])
        
        # Collect metadata as lists
        for key in metadata_keys:
            if key in batch[0]:
                collated[key] = [item[key] for item in batch]
        
        return collated
    
    return collate_fn

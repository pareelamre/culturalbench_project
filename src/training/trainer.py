"""Training utilities and custom trainer."""

import os
import logging
from typing import Optional, Dict, Any, Callable

import torch
from torch.utils.data import DataLoader
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


def get_training_args(
    output_dir: str = "./checkpoints",
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.1,
    lr_scheduler_type: str = "cosine",
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    logging_steps: int = 10,
    save_strategy: str = "epoch",
    evaluation_strategy: str = "epoch",
    save_total_limit: int = 3,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "eval_loss",
    greater_is_better: bool = False,
    bf16: bool = True,
    fp16: bool = False,
    optim: str = "paged_adamw_8bit",
    report_to: str = "none",
    dataloader_num_workers: int = 4,
    remove_unused_columns: bool = False,
    seed: int = 42,
    **kwargs,
) -> TrainingArguments:
    """
    Create training arguments with sensible defaults for LoRA fine-tuning.
    
    Args:
        output_dir: Directory for checkpoints
        num_train_epochs: Number of training epochs
        per_device_train_batch_size: Batch size per device for training
        per_device_eval_batch_size: Batch size per device for evaluation
        gradient_accumulation_steps: Gradient accumulation steps
        learning_rate: Learning rate
        warmup_ratio: Warmup ratio
        lr_scheduler_type: Learning rate scheduler type
        weight_decay: Weight decay
        max_grad_norm: Maximum gradient norm for clipping
        logging_steps: Logging frequency
        save_strategy: Save strategy ('epoch', 'steps', 'no')
        evaluation_strategy: Evaluation strategy
        save_total_limit: Maximum checkpoints to keep
        load_best_model_at_end: Whether to load best model at end
        metric_for_best_model: Metric for selecting best model
        greater_is_better: Whether higher metric is better
        bf16: Use bfloat16 precision
        fp16: Use float16 precision
        optim: Optimizer name
        report_to: Reporting destination
        dataloader_num_workers: Number of dataloader workers
        remove_unused_columns: Whether to remove unused columns
        seed: Random seed
        **kwargs: Additional arguments
        
    Returns:
        TrainingArguments object
    """
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        logging_steps=logging_steps,
        save_strategy=save_strategy,
        evaluation_strategy=evaluation_strategy,
        save_total_limit=save_total_limit,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
        bf16=bf16,
        fp16=fp16,
        optim=optim,
        report_to=report_to,
        dataloader_num_workers=dataloader_num_workers,
        remove_unused_columns=remove_unused_columns,
        seed=seed,
        **kwargs,
    )


class CulturalBenchTrainer(Trainer):
    """Custom trainer for CulturalBench with generation-based evaluation."""
    
    def __init__(
        self,
        *args,
        task: str = "mcq",
        compute_metrics_fn: Optional[Callable] = None,
        generation_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """
        Initialize trainer.
        
        Args:
            *args: Positional arguments for Trainer
            task: Task type ('mcq' or 'saq')
            compute_metrics_fn: Optional custom metrics function
            generation_config: Optional generation configuration
            **kwargs: Keyword arguments for Trainer
        """
        super().__init__(*args, **kwargs)
        self.task = task
        self.custom_compute_metrics_fn = compute_metrics_fn
        self.generation_config = generation_config or {
            "max_new_tokens": 32,
            "do_sample": False,
            "temperature": 0.1,
        }
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the training loss.
        
        Args:
            model: The model
            inputs: Input batch
            return_outputs: Whether to return outputs
            num_items_in_batch: Number of items in batch (unused)
            
        Returns:
            Loss (and optionally outputs)
        """
        # Forward pass
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs.get("labels"),
        )
        
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss


def train_with_validation(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    training_args: TrainingArguments,
    task: str = "mcq",
    data_collator=None,
):
    """
    Train model with validation.
    
    Args:
        model: Model to train
        tokenizer: Tokenizer
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        training_args: Training arguments
        task: Task type
        data_collator: Optional data collator
        
    Returns:
        Trained model and trainer
    """
    # Create data collator if not provided
    if data_collator is None:
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,  # Causal LM, not masked LM
        )
    
    # Create trainer
    trainer = CulturalBenchTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        task=task,
    )
    
    # Train
    logger.info("Starting training...")
    train_result = trainer.train()
    
    # Log results
    logger.info(f"Training complete!")
    logger.info(f"Training loss: {train_result.training_loss:.4f}")
    
    # Save final model
    trainer.save_model()
    logger.info(f"Model saved to {training_args.output_dir}")
    
    return model, trainer


def evaluate_model(
    model,
    tokenizer,
    eval_dataset,
    task: str = "mcq",
    batch_size: int = 8,
    generation_config: Optional[Dict[str, Any]] = None,
):
    """
    Evaluate model by generating predictions.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        eval_dataset: Evaluation dataset
        task: Task type
        batch_size: Batch size for evaluation
        generation_config: Generation configuration
        
    Returns:
        Dictionary with predictions and metrics
    """
    from ..data.preprocessing import parse_mcq_response, parse_saq_response
    from .metrics import compute_mcq_metrics, compute_saq_metrics
    
    model.eval()
    
    if generation_config is None:
        generation_config = {
            "max_new_tokens": 32 if task == "mcq" else 64,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
    else:
        generation_config["pad_token_id"] = tokenizer.pad_token_id
        generation_config["eos_token_id"] = tokenizer.eos_token_id
    
    # Create dataloader
    dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    
    all_predictions = []
    all_references = []
    all_ids = []
    all_countries = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move to device
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            
            # Generate
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_config,
            )
            
            # Decode outputs (only new tokens)
            input_len = input_ids.shape[1]
            generated = outputs[:, input_len:]
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            
            # Parse responses
            if task == "mcq":
                predictions = [parse_mcq_response(d) for d in decoded]
                references = batch.get("answer", [""] * len(decoded))
            else:
                predictions = [parse_saq_response(d) for d in decoded]
                references = batch.get("all_answers", [[] for _ in decoded])
            
            all_predictions.extend(predictions)
            all_references.extend(references)
            
            if "id" in batch:
                all_ids.extend(batch["id"])
            elif "mcq_id" in batch:
                all_ids.extend(batch["mcq_id"])
            
            if "country" in batch:
                all_countries.extend(batch["country"])
    
    # Compute metrics
    if task == "mcq":
        metrics = compute_mcq_metrics(
            predictions=all_predictions,
            references=all_references,
            ids=all_ids if all_ids else None,
            countries=all_countries if all_countries else None,
        )
    else:
        metrics = compute_saq_metrics(
            predictions=all_predictions,
            references=all_references,
            ids=all_ids if all_ids else None,
            countries=all_countries if all_countries else None,
        )
    
    return {
        "predictions": all_predictions,
        "references": all_references,
        "ids": all_ids,
        "countries": all_countries,
        "metrics": metrics,
    }

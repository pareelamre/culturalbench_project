"""
Full Fine-Tuning Implementation.

Standard fine-tuning where all model parameters are trainable.
"""

import logging
from typing import Dict, Any, Optional

import torch

from .base import BasePEFTMethod, TrainingMethod

logger = logging.getLogger(__name__)


class FullFineTuneMethod(BasePEFTMethod):
    """
    Full Fine-Tuning: All Parameters Trainable.
    
    Traditional fine-tuning approach where all model weights
    are updated during training. Requires significant memory.
    """
    
    method_type = TrainingMethod.FULL_FINETUNE
    
    def __init__(
        self,
        freeze_embeddings: bool = False,
        gradient_checkpointing: bool = True,
    ):
        """
        Initialize Full Fine-Tuning configuration.
        
        Args:
            freeze_embeddings: Whether to freeze embedding layers
            gradient_checkpointing: Use gradient checkpointing to save memory
        """
        self.freeze_embeddings = freeze_embeddings
        self.gradient_checkpointing = gradient_checkpointing
    
    def get_config(self, **kwargs) -> Dict[str, Any]:
        """Return configuration (no PEFT config for full fine-tune)."""
        return {
            "freeze_embeddings": kwargs.get("freeze_embeddings", self.freeze_embeddings),
            "gradient_checkpointing": kwargs.get("gradient_checkpointing", self.gradient_checkpointing),
        }
    
    def apply(self, model, **kwargs):
        """
        Prepare model for full fine-tuning.
        
        Args:
            model: Base model
            **kwargs: Override config parameters
            
        Returns:
            Model ready for full fine-tuning
        """
        config = self.get_config(**kwargs)
        
        # Enable gradient checkpointing
        if config["gradient_checkpointing"]:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            logger.info("Enabled gradient checkpointing")
        
        # Optionally freeze embeddings
        if config["freeze_embeddings"]:
            for param in model.get_input_embeddings().parameters():
                param.requires_grad = False
            logger.info("Froze embedding layer")
        
        # Ensure all other parameters are trainable
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        
        logger.info(f"Full Fine-Tuning: {trainable:,} / {total:,} params trainable")
        
        return model
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default training hyperparameters for full fine-tuning."""
        return {
            "learning_rate": 1e-5,  # Lower LR for stability
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "num_train_epochs": 3,
            "per_device_train_batch_size": 1,  # Small batch due to memory
            "gradient_accumulation_steps": 16,
        }


def apply_full_finetune(
    model,
    freeze_embeddings: bool = False,
    gradient_checkpointing: bool = True,
):
    """
    Convenience function to prepare model for full fine-tuning.
    
    Args:
        model: Base model
        freeze_embeddings: Whether to freeze embeddings
        gradient_checkpointing: Use gradient checkpointing
        
    Returns:
        Model ready for full fine-tuning
    """
    method = FullFineTuneMethod(
        freeze_embeddings=freeze_embeddings,
        gradient_checkpointing=gradient_checkpointing,
    )
    return method.apply(model)

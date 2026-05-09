"""
Prefix Tuning Implementation.

Reference: https://arxiv.org/abs/2101.00190
"""

import logging
from typing import Dict, Any

from peft import (
    PrefixTuningConfig,
    TaskType,
    get_peft_model,
    PeftModel,
)

from .base import BasePEFTMethod, TrainingMethod

logger = logging.getLogger(__name__)


class PrefixTuningMethod(BasePEFTMethod):
    """
    Prefix Tuning: Optimizing Continuous Prompts for Generation.
    
    Prepends trainable prefix vectors to keys and values in each
    attention layer, keeping the base model frozen.
    """
    
    method_type = TrainingMethod.PREFIX_TUNING
    
    def __init__(
        self,
        num_virtual_tokens: int = 30,
        encoder_hidden_size: int = 512,
        prefix_projection: bool = True,
    ):
        """
        Initialize Prefix Tuning configuration.
        
        Args:
            num_virtual_tokens: Number of prefix tokens (typical: 20-50)
            encoder_hidden_size: Hidden size of the prefix encoder MLP
            prefix_projection: Whether to use a projection layer
        """
        self.num_virtual_tokens = num_virtual_tokens
        self.encoder_hidden_size = encoder_hidden_size
        self.prefix_projection = prefix_projection
    
    def get_config(self, **kwargs) -> PrefixTuningConfig:
        """Create Prefix Tuning configuration."""
        return PrefixTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=kwargs.get("num_virtual_tokens", self.num_virtual_tokens),
            encoder_hidden_size=kwargs.get("encoder_hidden_size", self.encoder_hidden_size),
            prefix_projection=kwargs.get("prefix_projection", self.prefix_projection),
        )
    
    def apply(self, model, **kwargs) -> PeftModel:
        """
        Apply Prefix Tuning to model.
        
        Args:
            model: Base model
            **kwargs: Override config parameters
            
        Returns:
            Model with Prefix Tuning applied
        """
        config = self.get_config(**kwargs)
        model = get_peft_model(model, config)
        
        num_tokens = kwargs.get("num_virtual_tokens", self.num_virtual_tokens)
        logger.info(f"Applied Prefix Tuning: {num_tokens} virtual tokens")
        model.print_trainable_parameters()
        
        return model
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default training hyperparameters for Prefix Tuning."""
        return {
            "learning_rate": 1e-2,
            "weight_decay": 0.0,
            "warmup_ratio": 0.0,
            "num_train_epochs": 5,
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 2,
        }


def apply_prefix_tuning(
    model,
    num_virtual_tokens: int = 30,
    encoder_hidden_size: int = 512,
    prefix_projection: bool = True,
) -> PeftModel:
    """
    Convenience function to apply Prefix Tuning.
    
    Args:
        model: Base model
        num_virtual_tokens: Number of prefix tokens
        encoder_hidden_size: Hidden size of prefix encoder
        prefix_projection: Use projection layer
        
    Returns:
        Model with Prefix Tuning applied
    """
    method = PrefixTuningMethod(
        num_virtual_tokens=num_virtual_tokens,
        encoder_hidden_size=encoder_hidden_size,
        prefix_projection=prefix_projection,
    )
    return method.apply(model)


def get_prefix_tuning_config(
    num_virtual_tokens: int = 30,
    encoder_hidden_size: int = 512,
    prefix_projection: bool = True,
) -> PrefixTuningConfig:
    """
    Convenience function to get Prefix Tuning config.
    
    Returns:
        PrefixTuningConfig object
    """
    method = PrefixTuningMethod(
        num_virtual_tokens=num_virtual_tokens,
        encoder_hidden_size=encoder_hidden_size,
        prefix_projection=prefix_projection,
    )
    return method.get_config()

"""
(IA)³ Implementation - Infused Adapter by Inhibiting and Amplifying Inner Activations.

Reference: https://arxiv.org/abs/2205.05638
"""

import logging
from typing import Optional, List, Dict, Any

from peft import (
    IA3Config,
    TaskType,
    get_peft_model,
    PeftModel,
)

from .base import BasePEFTMethod, TrainingMethod

logger = logging.getLogger(__name__)


# Default target modules for Llama architecture
LLAMA_IA3_TARGET_MODULES = ["k_proj", "v_proj", "down_proj"]
LLAMA_IA3_FEEDFORWARD_MODULES = ["down_proj"]


class IA3Method(BasePEFTMethod):
    """
    (IA)³: Few-Shot Parameter-Efficient Fine-Tuning.
    
    Learns rescaling vectors that multiply key, value, and 
    feedforward activations. Extremely parameter efficient.
    """
    
    method_type = TrainingMethod.IA3
    
    def __init__(
        self,
        target_modules: Optional[List[str]] = None,
        feedforward_modules: Optional[List[str]] = None,
    ):
        """
        Initialize (IA)³ configuration.
        
        Args:
            target_modules: Modules to apply IA3 to (attention)
            feedforward_modules: Feedforward modules to rescale
        """
        self.target_modules = target_modules or LLAMA_IA3_TARGET_MODULES
        self.feedforward_modules = feedforward_modules or LLAMA_IA3_FEEDFORWARD_MODULES
    
    def get_config(self, **kwargs) -> IA3Config:
        """Create (IA)³ configuration."""
        return IA3Config(
            task_type=TaskType.CAUSAL_LM,
            target_modules=kwargs.get("target_modules", self.target_modules),
            feedforward_modules=kwargs.get("feedforward_modules", self.feedforward_modules),
        )
    
    def apply(self, model, **kwargs) -> PeftModel:
        """
        Apply (IA)³ to model.
        
        Args:
            model: Base model
            **kwargs: Override config parameters
            
        Returns:
            Model with (IA)³ applied
        """
        config = self.get_config(**kwargs)
        model = get_peft_model(model, config)
        
        logger.info("Applied (IA)³")
        model.print_trainable_parameters()
        
        return model
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default training hyperparameters for (IA)³."""
        return {
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "warmup_ratio": 0.1,
            "num_train_epochs": 5,
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 2,
        }


def apply_ia3(
    model,
    target_modules: Optional[List[str]] = None,
    feedforward_modules: Optional[List[str]] = None,
) -> PeftModel:
    """
    Convenience function to apply (IA)³.
    
    Args:
        model: Base model
        target_modules: Target modules
        feedforward_modules: Feedforward modules
        
    Returns:
        Model with (IA)³ applied
    """
    method = IA3Method(
        target_modules=target_modules,
        feedforward_modules=feedforward_modules,
    )
    return method.apply(model)


def get_ia3_config(
    target_modules: Optional[List[str]] = None,
    feedforward_modules: Optional[List[str]] = None,
) -> IA3Config:
    """
    Convenience function to get (IA)³ config.
    
    Returns:
        IA3Config object
    """
    method = IA3Method(
        target_modules=target_modules,
        feedforward_modules=feedforward_modules,
    )
    return method.get_config()

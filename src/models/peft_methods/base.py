"""
Base classes and utilities for PEFT methods.
"""

import logging
from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

import torch
from peft import PeftModel, PeftConfig

logger = logging.getLogger(__name__)


class TrainingMethod(Enum):
    """Supported training methods."""
    FULL_FINETUNE = "full_finetune"
    LORA = "lora"
    PROMPT_TUNING = "prompt_tuning"
    PREFIX_TUNING = "prefix_tuning"
    IA3 = "ia3"


@dataclass
class AdapterInfo:
    """Information about applied adapter."""
    method: TrainingMethod
    trainable_params: int
    total_params: int
    trainable_percent: float
    config: Dict[str, Any]
    
    def __str__(self) -> str:
        return (
            f"{self.method.value}: "
            f"{self.trainable_params:,} trainable params "
            f"({self.trainable_percent:.2f}%)"
        )


class BasePEFTMethod(ABC):
    """Abstract base class for PEFT methods."""
    
    method_type: TrainingMethod = None
    
    @abstractmethod
    def get_config(self, **kwargs) -> PeftConfig:
        """Create PEFT configuration."""
        pass
    
    @abstractmethod
    def apply(self, model, **kwargs) -> PeftModel:
        """Apply PEFT method to model."""
        pass
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default hyperparameters for this method."""
        return {}


def count_parameters(model: torch.nn.Module) -> AdapterInfo:
    """
    Count trainable and total parameters.
    
    Args:
        model: Model to analyze
        
    Returns:
        AdapterInfo with parameter counts
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / total_params if total_params > 0 else 0
    
    # Determine method from PEFT config
    method = TrainingMethod.FULL_FINETUNE
    config = {}
    
    if hasattr(model, 'peft_config'):
        from peft import LoraConfig, PromptTuningConfig, PrefixTuningConfig, IA3Config
        
        peft_config = model.peft_config.get('default', None)
        if peft_config is None and model.peft_config:
            peft_config = list(model.peft_config.values())[0]
        
        if peft_config:
            if isinstance(peft_config, LoraConfig):
                method = TrainingMethod.LORA
                config = {"r": peft_config.r, "alpha": peft_config.lora_alpha}
            elif isinstance(peft_config, PromptTuningConfig):
                method = TrainingMethod.PROMPT_TUNING
                config = {"num_virtual_tokens": peft_config.num_virtual_tokens}
            elif isinstance(peft_config, PrefixTuningConfig):
                method = TrainingMethod.PREFIX_TUNING
                config = {"num_virtual_tokens": peft_config.num_virtual_tokens}
            elif isinstance(peft_config, IA3Config):
                method = TrainingMethod.IA3
                config = {"target_modules": list(peft_config.target_modules)}
    
    return AdapterInfo(
        method=method,
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_percent=trainable_percent,
        config=config,
    )


def load_peft_model(base_model, adapter_path: str) -> PeftModel:
    """
    Load a PEFT model from saved adapter.
    
    Args:
        base_model: Base model
        adapter_path: Path to saved adapter
        
    Returns:
        PEFT model with loaded adapter
    """
    model = PeftModel.from_pretrained(base_model, adapter_path)
    logger.info(f"Loaded PEFT adapter from {adapter_path}")
    return model


def merge_and_unload(model: PeftModel):
    """
    Merge adapter weights into base model and unload PEFT.
    
    Args:
        model: PEFT model
        
    Returns:
        Merged model without PEFT wrapper
    """
    merged_model = model.merge_and_unload()
    logger.info("Merged adapter weights into base model")
    return merged_model

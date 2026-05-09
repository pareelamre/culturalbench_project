"""
Prompt Tuning Implementation.

Reference: https://arxiv.org/abs/2104.08691
"""

import logging
from typing import Optional, Dict, Any

from peft import (
    PromptTuningConfig,
    PromptTuningInit,
    TaskType,
    get_peft_model,
    PeftModel,
)

from .base import BasePEFTMethod, TrainingMethod

logger = logging.getLogger(__name__)


class PromptTuningMethod(BasePEFTMethod):
    """
    Prompt Tuning: Learning Soft Prompts.
    
    Prepends trainable "soft prompt" tokens to the input,
    keeping the entire base model frozen.
    """
    
    method_type = TrainingMethod.PROMPT_TUNING
    
    def __init__(
        self,
        num_virtual_tokens: int = 20,
        prompt_tuning_init: str = "TEXT",
        prompt_tuning_init_text: Optional[str] = None,
        tokenizer_name_or_path: Optional[str] = None,
    ):
        """
        Initialize Prompt Tuning configuration.
        
        Args:
            num_virtual_tokens: Number of soft prompt tokens (typical: 10-50)
            prompt_tuning_init: Initialization method ('RANDOM' or 'TEXT')
            prompt_tuning_init_text: Text for TEXT initialization
            tokenizer_name_or_path: Tokenizer for TEXT initialization
        """
        self.num_virtual_tokens = num_virtual_tokens
        self.prompt_tuning_init = prompt_tuning_init
        self.prompt_tuning_init_text = prompt_tuning_init_text or \
            "Answer the following cultural knowledge question:"
        self.tokenizer_name_or_path = tokenizer_name_or_path
    
    def get_config(self, **kwargs) -> PromptTuningConfig:
        """Create Prompt Tuning configuration."""
        init_method = kwargs.get("prompt_tuning_init", self.prompt_tuning_init)
        init_enum = (
            PromptTuningInit.TEXT if init_method == "TEXT"
            else PromptTuningInit.RANDOM
        )
        
        config_kwargs = {
            "task_type": TaskType.CAUSAL_LM,
            "num_virtual_tokens": kwargs.get("num_virtual_tokens", self.num_virtual_tokens),
            "prompt_tuning_init": init_enum,
        }
        
        # Add text initialization if using TEXT mode
        if init_enum == PromptTuningInit.TEXT:
            init_text = kwargs.get("prompt_tuning_init_text", self.prompt_tuning_init_text)
            tokenizer = kwargs.get("tokenizer_name_or_path", self.tokenizer_name_or_path)
            
            if init_text:
                config_kwargs["prompt_tuning_init_text"] = init_text
            if tokenizer:
                config_kwargs["tokenizer_name_or_path"] = tokenizer
        
        return PromptTuningConfig(**config_kwargs)
    
    def apply(self, model, **kwargs) -> PeftModel:
        """
        Apply Prompt Tuning to model.
        
        Args:
            model: Base model
            **kwargs: Override config parameters
            
        Returns:
            Model with Prompt Tuning applied
        """
        config = self.get_config(**kwargs)
        model = get_peft_model(model, config)
        
        num_tokens = kwargs.get("num_virtual_tokens", self.num_virtual_tokens)
        logger.info(f"Applied Prompt Tuning: {num_tokens} virtual tokens")
        model.print_trainable_parameters()
        
        return model
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default training hyperparameters for Prompt Tuning."""
        return {
            "learning_rate": 3e-2,  # Higher LR for prompt tuning
            "weight_decay": 0.0,
            "warmup_ratio": 0.0,
            "num_train_epochs": 5,
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 2,
        }


def apply_prompt_tuning(
    model,
    num_virtual_tokens: int = 20,
    prompt_tuning_init: str = "TEXT",
    prompt_tuning_init_text: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
) -> PeftModel:
    """
    Convenience function to apply Prompt Tuning.
    
    Args:
        model: Base model
        num_virtual_tokens: Number of soft prompt tokens
        prompt_tuning_init: Initialization method
        prompt_tuning_init_text: Text for initialization
        tokenizer_name_or_path: Tokenizer path
        
    Returns:
        Model with Prompt Tuning applied
    """
    method = PromptTuningMethod(
        num_virtual_tokens=num_virtual_tokens,
        prompt_tuning_init=prompt_tuning_init,
        prompt_tuning_init_text=prompt_tuning_init_text,
        tokenizer_name_or_path=tokenizer_name_or_path,
    )
    return method.apply(model)


def get_prompt_tuning_config(
    num_virtual_tokens: int = 20,
    prompt_tuning_init: str = "TEXT",
    prompt_tuning_init_text: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
) -> PromptTuningConfig:
    """
    Convenience function to get Prompt Tuning config.
    
    Returns:
        PromptTuningConfig object
    """
    method = PromptTuningMethod(
        num_virtual_tokens=num_virtual_tokens,
        prompt_tuning_init=prompt_tuning_init,
        prompt_tuning_init_text=prompt_tuning_init_text,
        tokenizer_name_or_path=tokenizer_name_or_path,
    )
    return method.get_config()

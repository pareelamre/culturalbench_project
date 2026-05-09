"""
PEFT Methods Package - Unified Interface for Parameter-Efficient Fine-Tuning.

Supported methods:
- LoRA (Low-Rank Adaptation)
- Prompt Tuning
- Prefix Tuning
- (IA)³
- Full Fine-Tuning

Usage:
    from src.models.peft_methods import apply_peft_method, TrainingMethod
    
    model = apply_peft_method(
        model=base_model,
        method=TrainingMethod.LORA,
        config={"r": 16, "lora_alpha": 32},
    )
"""

from typing import Dict, Any, Optional

from .base import (
    TrainingMethod,
    AdapterInfo,
    BasePEFTMethod,
    count_parameters,
    load_peft_model,
    merge_and_unload,
)

from .lora import (
    LoRAMethod,
    apply_lora,
    get_lora_config,
)

from .prompt_tuning import (
    PromptTuningMethod,
    apply_prompt_tuning,
    get_prompt_tuning_config,
)

from .prefix_tuning import (
    PrefixTuningMethod,
    apply_prefix_tuning,
    get_prefix_tuning_config,
)

from .ia3 import (
    IA3Method,
    apply_ia3,
    get_ia3_config,
)

from .full_finetune import (
    FullFineTuneMethod,
    apply_full_finetune,
)


# Method registry
PEFT_METHODS = {
    TrainingMethod.LORA: LoRAMethod,
    TrainingMethod.PROMPT_TUNING: PromptTuningMethod,
    TrainingMethod.PREFIX_TUNING: PrefixTuningMethod,
    TrainingMethod.IA3: IA3Method,
    TrainingMethod.FULL_FINETUNE: FullFineTuneMethod,
}


def get_method_class(method: TrainingMethod) -> type:
    """Get the class for a training method."""
    if method not in PEFT_METHODS:
        raise ValueError(f"Unknown training method: {method}")
    return PEFT_METHODS[method]


def apply_peft_method(
    model,
    method: TrainingMethod,
    config: Optional[Dict[str, Any]] = None,
    tokenizer_name_or_path: Optional[str] = None,
):
    """
    Apply specified PEFT method to model.
    
    This is the main factory function for applying any PEFT method.
    
    Args:
        model: Base model
        method: Training method enum
        config: Configuration dict for the method
        tokenizer_name_or_path: Tokenizer path (for prompt tuning)
        
    Returns:
        Model with PEFT method applied
        
    Example:
        # Apply LoRA
        model = apply_peft_method(
            model=base_model,
            method=TrainingMethod.LORA,
            config={"r": 16, "lora_alpha": 32},
        )
        
        # Apply Prompt Tuning
        model = apply_peft_method(
            model=base_model,
            method=TrainingMethod.PROMPT_TUNING,
            config={"num_virtual_tokens": 20},
            tokenizer_name_or_path="meta-llama/...",
        )
    """
    config = config or {}
    method_class = get_method_class(method)
    
    # Handle tokenizer for prompt tuning
    if method == TrainingMethod.PROMPT_TUNING and tokenizer_name_or_path:
        config["tokenizer_name_or_path"] = tokenizer_name_or_path
    
    # Create method instance with config
    method_instance = method_class(**{
        k: v for k, v in config.items() 
        if k in method_class.__init__.__code__.co_varnames
    })
    
    # Apply method
    return method_instance.apply(model, **config)


def get_default_hyperparams(method: TrainingMethod) -> Dict[str, Any]:
    """
    Get default training hyperparameters for a method.
    
    Args:
        method: Training method enum
        
    Returns:
        Dictionary of default hyperparameters
    """
    method_class = get_method_class(method)
    return method_class.get_default_hyperparams()


__all__ = [
    # Enums and base
    "TrainingMethod",
    "AdapterInfo",
    "BasePEFTMethod",
    
    # Factory function
    "apply_peft_method",
    "get_default_hyperparams",
    "get_method_class",
    
    # Utilities
    "count_parameters",
    "load_peft_model",
    "merge_and_unload",
    
    # Individual methods
    "LoRAMethod",
    "apply_lora",
    "get_lora_config",
    
    "PromptTuningMethod", 
    "apply_prompt_tuning",
    "get_prompt_tuning_config",
    
    "PrefixTuningMethod",
    "apply_prefix_tuning",
    "get_prefix_tuning_config",
    
    "IA3Method",
    "apply_ia3",
    "get_ia3_config",
    
    "FullFineTuneMethod",
    "apply_full_finetune",
]

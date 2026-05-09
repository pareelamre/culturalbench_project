"""Model loading and configuration modules."""

from .llama_model import load_model, load_tokenizer, get_model_config, get_generation_config

# Import from new modular peft_methods package
from .peft_methods import (
    # Enums and types
    TrainingMethod,
    AdapterInfo,
    
    # Factory function (main entry point)
    apply_peft_method,
    get_default_hyperparams,
    
    # Utilities
    count_parameters,
    load_peft_model,
    merge_and_unload,
    
    # Individual method functions
    apply_lora,
    get_lora_config,
    apply_prompt_tuning,
    get_prompt_tuning_config,
    apply_prefix_tuning,
    get_prefix_tuning_config,
    apply_ia3,
    get_ia3_config,
    apply_full_finetune,
)

__all__ = [
    # Model loading
    "load_model",
    "load_tokenizer", 
    "get_model_config",
    "get_generation_config",
    
    # PEFT types
    "TrainingMethod",
    "AdapterInfo",
    
    # Factory function
    "apply_peft_method",
    "get_default_hyperparams",
    
    # Utilities
    "count_parameters",
    "load_peft_model",
    "merge_and_unload",
    
    # Individual methods
    "apply_lora",
    "get_lora_config",
    "apply_prompt_tuning",
    "get_prompt_tuning_config",
    "apply_prefix_tuning",
    "get_prefix_tuning_config",
    "apply_ia3",
    "get_ia3_config",
    "apply_full_finetune",
]

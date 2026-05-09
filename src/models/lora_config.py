"""LoRA (Low-Rank Adaptation) configuration and utilities."""

import logging
from typing import List, Optional

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

logger = logging.getLogger(__name__)


# Default target modules for Llama3
LLAMA_TARGET_MODULES = [
    "q_proj",
    "k_proj", 
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def get_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
) -> LoraConfig:
    """
    Create LoRA configuration.
    
    Args:
        r: LoRA rank (lower = fewer parameters, higher = more capacity)
        lora_alpha: LoRA alpha (scaling factor, typically 2*r)
        lora_dropout: Dropout probability for LoRA layers
        target_modules: List of module names to apply LoRA to
        bias: Bias handling ('none', 'all', or 'lora_only')
        task_type: Task type for PEFT
        
    Returns:
        LoraConfig object
    """
    if target_modules is None:
        target_modules = LLAMA_TARGET_MODULES
    
    # Map task type string to enum
    task_type_map = {
        "CAUSAL_LM": TaskType.CAUSAL_LM,
        "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
        "SEQ_CLS": TaskType.SEQ_CLS,
        "TOKEN_CLS": TaskType.TOKEN_CLS,
    }
    
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias=bias,
        task_type=task_type_map.get(task_type, TaskType.CAUSAL_LM),
    )
    
    logger.info(f"Created LoRA config: r={r}, alpha={lora_alpha}, dropout={lora_dropout}")
    logger.info(f"Target modules: {target_modules}")
    
    return config


def apply_lora(
    model,
    lora_config: Optional[LoraConfig] = None,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    """
    Apply LoRA adapters to a model.
    
    Args:
        model: Base model to apply LoRA to
        lora_config: Optional pre-configured LoraConfig
        r: LoRA rank (used if lora_config is None)
        lora_alpha: LoRA alpha (used if lora_config is None)
        lora_dropout: LoRA dropout (used if lora_config is None)
        target_modules: Target modules (used if lora_config is None)
        
    Returns:
        Model with LoRA adapters
    """
    # Prepare model for k-bit training (handles quantized models)
    model = prepare_model_for_kbit_training(model)
    
    # Create config if not provided
    if lora_config is None:
        lora_config = get_lora_config(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Log parameter statistics
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / total_params
    
    logger.info(f"LoRA applied successfully!")
    logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_percent:.2f}%)")
    logger.info(f"Total parameters: {total_params:,}")
    
    # Print trainable parameters summary
    model.print_trainable_parameters()
    
    return model


def save_lora_weights(model, output_dir: str):
    """
    Save only the LoRA adapter weights.
    
    Args:
        model: PEFT model with LoRA adapters
        output_dir: Directory to save weights
    """
    model.save_pretrained(output_dir)
    logger.info(f"LoRA weights saved to: {output_dir}")


def load_lora_weights(model, lora_weights_path: str):
    """
    Load LoRA adapter weights into a model.
    
    Args:
        model: Base model
        lora_weights_path: Path to saved LoRA weights
        
    Returns:
        Model with loaded LoRA adapters
    """
    from peft import PeftModel
    
    model = PeftModel.from_pretrained(model, lora_weights_path)
    logger.info(f"LoRA weights loaded from: {lora_weights_path}")
    
    return model


def merge_lora_weights(model):
    """
    Merge LoRA weights into the base model.
    
    This is useful for inference without PEFT overhead.
    
    Args:
        model: PEFT model with LoRA adapters
        
    Returns:
        Merged model
    """
    model = model.merge_and_unload()
    logger.info("LoRA weights merged into base model")
    
    return model


# Recommended configurations for different scenarios
LORA_CONFIGS = {
    "efficient": {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "description": "Memory efficient, good for limited GPU",
    },
    "balanced": {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "description": "Good balance of efficiency and performance",
    },
    "high_capacity": {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "description": "Higher capacity, requires more memory",
    },
    "ablation_r4": {
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "description": "For ablation study - minimal rank",
    },
    "ablation_r64": {
        "r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.1,
        "description": "For ablation study - high rank",
    },
}


def get_preset_config(preset: str) -> LoraConfig:
    """
    Get a preset LoRA configuration.
    
    Args:
        preset: Name of preset ('efficient', 'balanced', 'high_capacity', etc.)
        
    Returns:
        LoraConfig object
    """
    if preset not in LORA_CONFIGS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(LORA_CONFIGS.keys())}")
    
    config_dict = LORA_CONFIGS[preset]
    logger.info(f"Using preset '{preset}': {config_dict['description']}")
    
    return get_lora_config(
        r=config_dict["r"],
        lora_alpha=config_dict["lora_alpha"],
        lora_dropout=config_dict["lora_dropout"],
    )

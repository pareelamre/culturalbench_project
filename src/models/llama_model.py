"""Llama3 model loading and configuration."""

import logging
from typing import Optional, Dict, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


def get_model_config(
    load_in_4bit: bool = True,
    load_in_8bit: bool = False,
    torch_dtype: str = "bfloat16",
) -> Dict[str, Any]:
    """
    Get model loading configuration.
    
    Args:
        load_in_4bit: Whether to use 4-bit quantization
        load_in_8bit: Whether to use 8-bit quantization
        torch_dtype: Torch dtype string
        
    Returns:
        Configuration dictionary
    """
    config = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    
    # Set dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    config["torch_dtype"] = dtype_map.get(torch_dtype, torch.bfloat16)
    
    # Configure quantization
    if load_in_4bit:
        config["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=config["torch_dtype"],
            bnb_4bit_use_double_quant=True,
        )
    elif load_in_8bit:
        config["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    
    return config


def load_tokenizer(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    cache_dir: Optional[str] = None,
) -> AutoTokenizer:
    """
    Load and configure tokenizer.
    
    Args:
        model_name: HuggingFace model name
        cache_dir: Optional cache directory
        
    Returns:
        Configured tokenizer
    """
    logger.info(f"Loading tokenizer: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    
    # Set padding token if not set (Llama doesn't have one by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Set padding side for batch generation
    tokenizer.padding_side = "left"  # Required for batch generation
    
    logger.info(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    
    return tokenizer


def load_model(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    load_in_4bit: bool = True,
    load_in_8bit: bool = False,
    torch_dtype: str = "bfloat16",
    cache_dir: Optional[str] = None,
    device_map: str = "auto",
) -> AutoModelForCausalLM:
    """
    Load Llama3 model with optional quantization.
    
    Args:
        model_name: HuggingFace model name
        load_in_4bit: Whether to use 4-bit quantization
        load_in_8bit: Whether to use 8-bit quantization
        torch_dtype: Torch dtype string
        cache_dir: Optional cache directory
        device_map: Device mapping strategy
        
    Returns:
        Loaded model
    """
    logger.info(f"Loading model: {model_name}")
    logger.info(f"4-bit: {load_in_4bit}, 8-bit: {load_in_8bit}, dtype: {torch_dtype}")
    
    # Get configuration
    config = get_model_config(load_in_4bit, load_in_8bit, torch_dtype)
    config["device_map"] = device_map
    
    if cache_dir:
        config["cache_dir"] = cache_dir
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **config,
    )
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model loaded. Total parameters: {total_params:,}")
    
    return model


def prepare_model_for_training(model, use_gradient_checkpointing: bool = True):
    """
    Prepare model for training with LoRA.
    
    Args:
        model: The loaded model
        use_gradient_checkpointing: Whether to use gradient checkpointing
        
    Returns:
        Prepared model
    """
    # Enable gradient checkpointing for memory efficiency
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # Required when using gradient checkpointing
    
    # Ensure model is in training mode
    model.train()
    
    return model


def get_generation_config(
    max_new_tokens: int = 64,
    temperature: float = 0.1,
    top_p: float = 0.9,
    top_k: int = 50,
    do_sample: bool = False,
    num_beams: int = 1,
) -> Dict[str, Any]:
    """
    Get generation configuration for inference.
    
    Args:
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        do_sample: Whether to use sampling
        num_beams: Number of beams for beam search
        
    Returns:
        Generation configuration dictionary
    """
    return {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "do_sample": do_sample,
        "num_beams": num_beams,
        "pad_token_id": None,  # Will be set from tokenizer
        "eos_token_id": None,  # Will be set from tokenizer
    }

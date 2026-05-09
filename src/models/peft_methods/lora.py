"""
LoRA (Low-Rank Adaptation) Implementation.

Reference: https://arxiv.org/abs/2106.09685
"""

import logging
from typing import Optional, List, Dict, Any

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

from .base import BasePEFTMethod, TrainingMethod

logger = logging.getLogger(__name__)


# Default target modules for Llama architecture
LLAMA_TARGET_MODULES = [
    "q_proj",
    "k_proj", 
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class LoRAMethod(BasePEFTMethod):
    """
    LoRA: Low-Rank Adaptation of Large Language Models.
    
    Injects trainable low-rank matrices into transformer layers,
    enabling efficient fine-tuning with minimal parameter overhead.
    """
    
    method_type = TrainingMethod.LORA
    
    def __init__(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        modules_to_save: Optional[List[str]] = None,
        bias: str = "none",
        use_rslora: bool = False,
        use_dora: bool = False,
    ):
        """
        Initialize LoRA configuration.
        
        Args:
            r: LoRA rank (typical values: 4, 8, 16, 32, 64)
            lora_alpha: Scaling factor (typically 2*r)
            lora_dropout: Dropout probability for LoRA layers
            target_modules: Which modules to apply LoRA to
            modules_to_save: Additional modules to train fully
            bias: Bias training mode ('none', 'all', 'lora_only')
            use_rslora: Use rank-stabilized LoRA (PEFT >= 0.6.0)
            use_dora: Use weight-decomposed LoRA (PEFT >= 0.9.0)
        """
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or LLAMA_TARGET_MODULES
        self.modules_to_save = modules_to_save
        self.bias = bias
        self.use_rslora = use_rslora
        self.use_dora = use_dora
    
    def get_config(self, **kwargs) -> LoraConfig:
        """Create LoRA configuration."""
        config_kwargs = {
            "r": kwargs.get("r", self.r),
            "lora_alpha": kwargs.get("lora_alpha", self.lora_alpha),
            "lora_dropout": kwargs.get("lora_dropout", self.lora_dropout),
            "target_modules": kwargs.get("target_modules", self.target_modules),
            "bias": kwargs.get("bias", self.bias),
            "task_type": TaskType.CAUSAL_LM,
        }
        
        modules_to_save = kwargs.get("modules_to_save", self.modules_to_save)
        if modules_to_save:
            config_kwargs["modules_to_save"] = modules_to_save
        
        # RSLoRA (rank-stabilized)
        if kwargs.get("use_rslora", self.use_rslora):
            config_kwargs["use_rslora"] = True
        
        # DoRA (weight-decomposed)
        if kwargs.get("use_dora", self.use_dora):
            config_kwargs["use_dora"] = True
        
        return LoraConfig(**config_kwargs)
    
    def apply(
        self,
        model,
        prepare_for_kbit: bool = True,
        **kwargs,
    ) -> PeftModel:
        """
        Apply LoRA to model.
        
        Args:
            model: Base model
            prepare_for_kbit: Prepare for quantized training
            **kwargs: Override config parameters
            
        Returns:
            Model with LoRA applied
        """
        if prepare_for_kbit:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
            )
        
        config = self.get_config(**kwargs)
        model = get_peft_model(model, config)
        
        r = kwargs.get("r", self.r)
        alpha = kwargs.get("lora_alpha", self.lora_alpha)
        logger.info(f"Applied LoRA: rank={r}, alpha={alpha}")
        model.print_trainable_parameters()
        
        return model
    
    @classmethod
    def get_default_hyperparams(cls) -> Dict[str, Any]:
        """Return default training hyperparameters for LoRA."""
        return {
            "learning_rate": 2e-4,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
        }


def apply_lora(
    model,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    modules_to_save: Optional[List[str]] = None,
    bias: str = "none",
    use_rslora: bool = False,
    use_dora: bool = False,
    prepare_for_kbit: bool = True,
) -> PeftModel:
    """
    Convenience function to apply LoRA.
    
    Args:
        model: Base model
        r: LoRA rank
        lora_alpha: Scaling factor
        lora_dropout: Dropout probability
        target_modules: Target modules
        modules_to_save: Additional modules to train
        bias: Bias training mode
        use_rslora: Use rank-stabilized LoRA
        use_dora: Use weight-decomposed LoRA
        prepare_for_kbit: Prepare for k-bit training
        
    Returns:
        Model with LoRA applied
    """
    method = LoRAMethod(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        bias=bias,
        use_rslora=use_rslora,
        use_dora=use_dora,
    )
    return method.apply(model, prepare_for_kbit=prepare_for_kbit)


def get_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    bias: str = "none",
) -> LoraConfig:
    """
    Convenience function to get LoRA config.
    
    Returns:
        LoraConfig object
    """
    method = LoRAMethod(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias=bias,
    )
    return method.get_config()

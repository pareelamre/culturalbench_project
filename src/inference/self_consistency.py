"""
Self-Consistency Inference for improved prediction reliability.

Implements majority voting over multiple sampled outputs.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from collections import Counter

import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


class SelfConsistencyDecoder:
    """
    Self-consistency decoding with majority voting.
    
    For each input, generates multiple outputs with temperature sampling
    and returns the most common answer (majority vote).
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        num_samples: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 50,
        max_new_tokens: int = 64,
    ):
        """
        Initialize self-consistency decoder.
        
        Args:
            model: Language model
            tokenizer: Tokenizer
            num_samples: Number of samples per input
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            max_new_tokens: Maximum new tokens to generate
        """
        self.model = model
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        
        # Set up generation config
        self.generation_config = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "do_sample": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
    
    def generate_samples(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> List[str]:
        """
        Generate multiple samples for a single input.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            
        Returns:
            List of decoded outputs
        """
        samples = []
        
        for _ in range(self.num_samples):
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **self.generation_config,
                )
            
            # Decode only new tokens
            input_len = input_ids.shape[1]
            generated = outputs[:, input_len:]
            decoded = self.tokenizer.decode(generated[0], skip_special_tokens=True)
            samples.append(decoded)
        
        return samples
    
    def majority_vote(
        self,
        samples: List[str],
        parse_fn: callable,
    ) -> Tuple[str, float, Dict[str, int]]:
        """
        Perform majority voting on parsed samples.
        
        Args:
            samples: List of raw model outputs
            parse_fn: Function to parse raw output into answer
            
        Returns:
            Tuple of (majority answer, confidence, vote counts)
        """
        # Parse all samples
        parsed = [parse_fn(s) for s in samples]
        
        # Filter out empty/invalid parses
        valid_parsed = [p for p in parsed if p]
        
        if not valid_parsed:
            return "", 0.0, {}
        
        # Count votes
        vote_counts = Counter(valid_parsed)
        majority_answer = vote_counts.most_common(1)[0][0]
        confidence = vote_counts[majority_answer] / len(valid_parsed)
        
        return majority_answer, confidence, dict(vote_counts)
    
    def decode_batch(
        self,
        batch: Dict[str, torch.Tensor],
        parse_fn: callable,
    ) -> List[Dict[str, Any]]:
        """
        Decode a batch with self-consistency.
        
        Args:
            batch: Batch dictionary with input_ids and attention_mask
            parse_fn: Function to parse raw output
            
        Returns:
            List of result dictionaries
        """
        results = []
        batch_size = batch["input_ids"].shape[0]
        
        for i in range(batch_size):
            input_ids = batch["input_ids"][i:i+1].to(self.model.device)
            attention_mask = batch["attention_mask"][i:i+1].to(self.model.device)
            
            # Generate samples
            samples = self.generate_samples(input_ids, attention_mask)
            
            # Majority vote
            answer, confidence, votes = self.majority_vote(samples, parse_fn)
            
            results.append({
                "answer": answer,
                "confidence": confidence,
                "votes": votes,
                "all_samples": samples,
            })
        
        return results


def greedy_decode(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int = 64,
    num_beams: int = 1,
) -> str:
    """
    Standard greedy decoding.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        input_ids: Input token IDs
        attention_mask: Attention mask
        max_new_tokens: Maximum new tokens
        
    Returns:
        Decoded output string
    """
    # Check if this is a PEFT model with prefix/prompt tuning
    use_manual_generation = False
    if hasattr(model, 'peft_config'):
        peft_config = model.peft_config.get('default', None)
        if peft_config is None and model.peft_config:
            peft_config = list(model.peft_config.values())[0]
        
        if peft_config is not None:
            peft_type = getattr(peft_config, 'peft_type', None)
            if peft_type is not None:
                peft_type_str = str(peft_type).lower()
                if 'prefix' in peft_type_str or 'prompt' in peft_type_str:
                    use_manual_generation = True
    
    # Also check for stored peft type
    if hasattr(model, '_peft_type_str'):
        if model._peft_type_str in ['prefix_tuning', 'prompt_tuning']:
            use_manual_generation = True
    
    # Use manual generation for prefix/prompt tuning to avoid CUDA errors
    if use_manual_generation:
        return _manual_greedy_decode(model, tokenizer, input_ids, attention_mask, max_new_tokens)
    
    # Standard generation for other methods
    generation_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": max(1, int(num_beams)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config,
        )
    
    input_len = input_ids.shape[1]
    generated = outputs[:, input_len:]
    decoded = tokenizer.decode(generated[0], skip_special_tokens=True)
    
    return decoded


def _manual_greedy_decode(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int = 64,
) -> str:
    """
    Manual greedy decoding for prefix/prompt tuning.
    Avoids PEFT bugs in generate() method.
    """
    model.eval()
    
    # Ensure batch size is 1
    if input_ids.shape[0] != 1:
        input_ids = input_ids[:1]
        attention_mask = attention_mask[:1]
    
    cur_len = input_ids.shape[1]
    generated_ids = input_ids.clone()
    current_attention = attention_mask.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            try:
                outputs = model(
                    input_ids=generated_ids,
                    attention_mask=current_attention,
                    use_cache=False,
                )
                
                # Get logits for the last token
                next_token_logits = outputs.logits[:, -1, :]
                
                # Greedy selection
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append to generated sequence
                generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
                current_attention = torch.cat([
                    current_attention, 
                    torch.ones((1, 1), device=current_attention.device, dtype=current_attention.dtype)
                ], dim=-1)
                
                # Check for EOS
                if next_token_id.item() == tokenizer.eos_token_id:
                    break
            except Exception as e:
                logger.warning(f"Generation error: {e}")
                break
    
    # Decode only the new tokens
    new_tokens = generated_ids[:, cur_len:]
    decoded = tokenizer.decode(new_tokens[0], skip_special_tokens=True)
    
    return decoded

class InferenceEngine:
    """
    Unified inference engine supporting both greedy and self-consistency decoding.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        use_self_consistency: bool = False,
        sc_num_samples: int = 5,
        sc_temperature: float = 0.7,
        max_new_tokens: int = 64,
        num_beams: int = 1,
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Language model
            tokenizer: Tokenizer
            use_self_consistency: Whether to use self-consistency
            sc_num_samples: Number of samples for self-consistency
            sc_temperature: Temperature for self-consistency sampling
            max_new_tokens: Maximum new tokens
        """
        self.model = model
        self.tokenizer = tokenizer
        self.use_self_consistency = use_self_consistency
        self.max_new_tokens = max_new_tokens
        self.num_beams = max(1, int(num_beams))
        
        if use_self_consistency:
            self.sc_decoder = SelfConsistencyDecoder(
                model=model,
                tokenizer=tokenizer,
                num_samples=sc_num_samples,
                temperature=sc_temperature,
                max_new_tokens=max_new_tokens,
            )
        else:
            self.sc_decoder = None
    
    def predict_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        parse_fn: callable,
    ) -> Dict[str, Any]:
        """
        Make prediction for a single input.
        
        Args:
            input_ids: Input token IDs [1, seq_len]
            attention_mask: Attention mask [1, seq_len]
            parse_fn: Function to parse output
            
        Returns:
            Prediction result dictionary
        """
        input_ids = input_ids.to(self.model.device)
        attention_mask = attention_mask.to(self.model.device)
        
        if self.use_self_consistency:
            samples = self.sc_decoder.generate_samples(input_ids, attention_mask)
            answer, confidence, votes = self.sc_decoder.majority_vote(samples, parse_fn)
            
            return {
                "answer": answer,
                "confidence": confidence,
                "votes": votes,
                "method": "self_consistency",
            }
        else:
            raw_output = greedy_decode(
                self.model,
                self.tokenizer,
                input_ids,
                attention_mask,
                self.max_new_tokens,
                self.num_beams,
            )
            answer = parse_fn(raw_output)
            
            return {
                "answer": answer,
                "confidence": 1.0,
                "raw_output": raw_output,
                "method": "greedy",
            }
    
    def predict_batch(
        self,
        dataloader,
        parse_fn: callable,
        id_key: str = "id",
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Make predictions for entire dataset.
        
        Args:
            dataloader: DataLoader with inputs
            parse_fn: Function to parse outputs
            id_key: Key for sample IDs
            show_progress: Show progress bar
            
        Returns:
            List of prediction results
        """
        self.model.eval()
        results = []
        
        iterator = tqdm(dataloader, desc="Predicting") if show_progress else dataloader
        
        for batch in iterator:
            batch_size = batch["input_ids"].shape[0]
            
            for i in range(batch_size):
                input_ids = batch["input_ids"][i:i+1]
                attention_mask = batch["attention_mask"][i:i+1]
                
                result = self.predict_single(input_ids, attention_mask, parse_fn)
                
                # Add ID if available
                if id_key in batch:
                    result["id"] = batch[id_key][i]
                
                # Add country if available
                if "country" in batch:
                    result["country"] = batch["country"][i]
                
                results.append(result)
        
        return results


def run_inference(
    model,
    tokenizer,
    dataloader,
    task: str = "mcq",
    use_self_consistency: bool = False,
    sc_num_samples: int = 5,
    sc_temperature: float = 0.7,
    max_new_tokens: int = 64,
) -> Dict[str, Any]:
    """
    Run inference on dataset.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        dataloader: DataLoader
        task: Task type ('mcq' or 'saq')
        use_self_consistency: Use self-consistency decoding
        sc_num_samples: Samples for self-consistency
        sc_temperature: Temperature for sampling
        max_new_tokens: Max new tokens
        
    Returns:
        Dictionary with predictions and metadata
    """
    from ..data.preprocessing import parse_mcq_response, parse_saq_response
    
    parse_fn = parse_mcq_response if task == "mcq" else parse_saq_response
    id_key = "mcq_id" if task == "mcq" else "id"
    
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        use_self_consistency=use_self_consistency,
        sc_num_samples=sc_num_samples,
        sc_temperature=sc_temperature,
        max_new_tokens=max_new_tokens,
    )
    
    results = engine.predict_batch(
        dataloader=dataloader,
        parse_fn=parse_fn,
        id_key=id_key,
    )
    
    return {
        "predictions": results,
        "task": task,
        "use_self_consistency": use_self_consistency,
        "num_samples": len(results),
    }

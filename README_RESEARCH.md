# CulturalBench Research Project

A comprehensive research framework for fine-tuning Llama-3-8B-Instruct on cultural knowledge benchmarks. Supports multiple parameter-efficient fine-tuning (PEFT) methods and self-consistency decoding.

## 📋 Overview

This project implements a systematic evaluation of different training strategies for cultural knowledge QA:

### Training Methods
| Method | Description | Trainable Params |
|--------|-------------|------------------|
| **Full Fine-Tune** | All parameters trained | 100% (~8B) |
| **LoRA** | Low-Rank Adaptation | ~0.5% |
| **Prompt Tuning** | Soft prompt vectors | ~0.01% |
| **Prefix Tuning** | Prefix hidden states | ~0.1% |
| **(IA)³** | Rescaling activations | ~0.01% |

### Inference Strategies
- **Greedy Decoding**: Deterministic, single-pass inference
- **Self-Consistency**: Multiple samples with majority voting

## 🚀 Quick Start

### Installation

```bash
# Clone and setup
cd culturalbench_project
pip install -r requirements.txt

# Login to HuggingFace (for Llama access)
huggingface-cli login
```

### Run Single Experiment

```bash
# LoRA fine-tuning on MCQ task
python scripts/run_experiment.py \
    --method lora \
    --task mcq \
    --epochs 3 \
    --generate_submission

# With self-consistency
python scripts/run_experiment.py \
    --method lora \
    --task mcq \
    --self_consistency \
    --sc_samples 5 \
    --generate_submission
```

### Run Ablation Studies

```bash
# Compare all training methods
python scripts/run_ablation.py --study methods --task both

# LoRA rank comparison
python scripts/run_ablation.py --study lora_ranks --task mcq

# Self-consistency ablation
python scripts/run_ablation.py --study self_consistency --task mcq
```

## 📁 Project Structure

```
culturalbench_project/
├── configs/
│   ├── config.yaml              # Basic config
│   └── experiment_config.yaml   # Full research config
├── data/
│   ├── train_dataset_mcq.csv
│   ├── train_dataset_saq.csv
│   ├── test_dataset_mcq.csv
│   └── test_dataset_saq.csv
├── scripts/
│   ├── run_experiment.py        # Main experiment runner
│   ├── run_ablation.py          # Ablation study runner
│   ├── generate_submission.py   # Submission file generator
│   ├── train.py                 # Basic training script
│   └── predict.py               # Basic prediction script
├── src/
│   ├── data/
│   │   ├── dataset.py          # PyTorch datasets
│   │   └── preprocessing.py    # Data loading & prompts
│   ├── models/
│   │   ├── llama_model.py      # Model loading
│   │   ├── lora_config.py      # LoRA setup (legacy)
│   │   └── adapters.py         # All PEFT methods
│   ├── training/
│   │   ├── trainer.py          # Custom trainer
│   │   └── metrics.py          # Evaluation metrics
│   ├── inference/
│   │   ├── predictor.py        # Basic inference
│   │   ├── postprocess.py      # Output parsing
│   │   └── self_consistency.py # SC decoding
│   └── utils/
│       └── __init__.py         # Utilities
├── submissions/                 # Generated submissions
├── checkpoints/                 # Model checkpoints
└── outputs/                     # Experiment outputs
```

## 🔬 Experiments

### Method Comparison

| Method | MCQ Acc | SAQ F1 | Params | Time |
|--------|---------|--------|--------|------|
| LoRA (r=16) | - | - | 0.5% | - |
| Prompt Tuning | - | - | 0.01% | - |
| Prefix Tuning | - | - | 0.1% | - |
| (IA)³ | - | - | 0.01% | - |

*Results populated after experiments*

### LoRA Rank Ablation

| Rank | MCQ Acc | SAQ F1 | Params |
|------|---------|--------|--------|
| 4 | - | - | ~2M |
| 8 | - | - | ~4M |
| 16 | - | - | ~8M |
| 32 | - | - | ~16M |
| 64 | - | - | ~32M |

### Self-Consistency Analysis

| Method | Samples | MCQ Acc | Inference Time |
|--------|---------|---------|----------------|
| Greedy | 1 | - | 1x |
| SC | 3 | - | ~3x |
| SC | 5 | - | ~5x |
| SC | 7 | - | ~7x |

Self-consistency hurt LoRA MCQ in our runs because sampling increases variance on borderline questions while LoRA's learned bias can be consistently wrong; majority voting then amplifies the dominant (but incorrect) mode instead of canceling it out. In MCQ, even a small shift toward the wrong option gets reinforced across samples, so the vote can be confidently wrong despite diverse surface forms.

Example (illustrative pattern; MCQID `New-as-80_30`, gold = A). Sampled outputs with SC=5:
1) {"answer_choice":"B"}  
2) {"answer_choice":"B"}  
3) {"answer_choice":"C"}  
4) {"answer_choice":"B"}  
5) {"answer_choice":"B"}  
Majority vote -> B (incorrect).

## 📤 Submission Format

### MCQ (mcq_prediction.tsv)
```tsv
MCQID	A	B	C	D
Kik-in-31_149	False	False	False	True
New-am-54_914	False	True	False	False
```

### SAQ (saq_prediction.tsv)
```tsv
ID	answer
Na-ko-25	football
Al-en-16	3
```

### Generate Submissions

```bash
# From trained checkpoint
python scripts/generate_submission.py \
    --checkpoint ./checkpoints/lora_mcq_42/mcq \
    --task mcq

# With self-consistency
python scripts/generate_submission.py \
    --checkpoint ./checkpoints/lora_mcq_42/mcq \
    --task mcq \
    --self_consistency \
    --sc_samples 5

# Creates submission.zip automatically
```

## ⚙️ Configuration

Key parameters in `configs/experiment_config.yaml`:

```yaml
# LoRA settings
lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  learning_rate: 2.0e-4

# Prompt Tuning settings  
prompt_tuning:
  num_virtual_tokens: 20
  prompt_tuning_init: "TEXT"
  learning_rate: 3.0e-2

# Self-Consistency settings
inference:
  self_consistency:
    enabled: true
    num_samples: 5
    temperature: 0.7
```

## 💡 Tips

1. **Memory Management**: Use 4-bit quantization for LoRA/adapters, 8-bit for full fine-tune
2. **Batch Size**: Start small (2-4), increase with gradient accumulation
3. **Learning Rate**: 
   - Full fine-tune: 1e-5
   - LoRA: 2e-4
   - Prompt tuning: 3e-2
4. **Self-Consistency**: 5 samples is usually optimal balance of accuracy vs time

## 📊 Expected Results

Based on similar benchmarks, expected performance ranges:
- MCQ Accuracy: 60-80%
- SAQ Exact Match: 30-50%
- Self-consistency typically adds 2-5% improvement

## 🔗 References

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Prompt Tuning](https://arxiv.org/abs/2104.08691)
- [Self-Consistency](https://arxiv.org/abs/2203.11171)
- [Llama 3](https://ai.meta.com/blog/meta-llama-3/)

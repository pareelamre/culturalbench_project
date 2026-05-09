# CulturalBench: Cultural Knowledge QA with Llama 3

This repository contains experiments for the SecretLLM CulturalBench project. The project studies cultural knowledge question answering with `meta-llama/Meta-Llama-3-8B-Instruct` on a four-country subset of CulturalBench: United States, United Kingdom, China, and Iran.

The work compares full fine-tuning, parameter-efficient fine-tuning, retrieval-augmented generation, self-consistency decoding, and prediction ensembling for two task formats:

- **MCQ**: choose one of four answer options, submitted as `A/B/C/D`.
- **SAQ**: generate a concise free-form answer.

The accompanying report is [Culturalbench report.pdf](./Culturalbench%20report.pdf).

## Main Findings

| Method | MCQ Accuracy | SAQ Accuracy |
| --- | ---: | ---: |
| Base Llama 3 zero-shot | 0.75 | 0.55 |
| Prompt tuning | 0.71 | 0.63 |
| Prompt tuning + self-consistency | 0.71 | 0.63 |
| IA3 | 0.74 | 0.64 |
| IA3 + self-consistency | 0.74 | 0.64 |
| LoRA, rank 16 | 0.76 | 0.69 |
| LoRA, rank 16 + self-consistency | 0.71 | 0.69 |
| LoRA, rank 64 | 0.75 | 0.65 |
| LoRA + RAG | 0.77 | 0.66 |
| Full fine-tuning, 3 epochs | **0.78** | **0.73** |
| Full fine-tuning, 3 epochs + self-consistency | **0.78** | **0.73** |
| Full fine-tuning, 3 epochs + RAG | 0.70 | 0.56 |
| Full fine-tuning, 5 epochs | 0.76 | 0.70 |

Key conclusions:

- Full fine-tuning gives the best overall accuracy, but LoRA rank 16 is the strongest lower-cost PEFT method.
- RAG with Wikivoyage is mixed: it slightly improves LoRA MCQ performance, but hurts SAQ and full fine-tuning in these experiments.
- Self-consistency does not improve the best model and can degrade MCQ accuracy when sampled generations share the same wrong belief.
- Country-level gaps remain. For the best full fine-tuned model, MCQ accuracy is US 0.84, UK 0.90, China 0.71, Iran 0.67; SAQ accuracy is US 0.82, UK 0.74, China 0.73, Iran 0.65.

## Dataset

| Split | Train | Test | Format |
| --- | ---: | ---: | --- |
| MCQ | 836 | 419 | Multiple choice with four options |
| SAQ | 1,333 | 667 | Short free-form answer |

The training data is clean and approximately balanced. MCQ labels are nearly uniform across A/B/C/D, and country coverage is similar across China, the US, Iran, and the UK. SAQ examples have multiple annotated answers, with about four annotations per question on average.

RAG-augmented versions of the datasets add a `rag_context` column while preserving the original example counts and labels.

## Methods

### Prompting

All experiments use Llama 3 chat formatting. MCQ models are trained to emit:

```json
{"answer_choice": "X"}
```

where `X` is one of `A`, `B`, `C`, or `D`. SAQ models are prompted to return a brief direct answer, usually 1-5 words.

### Fine-Tuning

Implemented methods include:

- **Full fine-tuning**: updates all model parameters; strongest accuracy, highest cost.
- **LoRA**: applies low-rank adapters to attention and MLP projection layers (`q/k/v/o` and `gate/up/down`), with ranks tested at 16 and 64.
- **Prompt tuning**: learns 20 virtual prompt tokens while freezing the base model.
- **Prefix tuning**: learns prefix parameters for task adaptation.
- **IA3**: learns lightweight activation scaling vectors for attention and feed-forward modules.

The main model is loaded with 4-bit quantization for memory efficiency. Most jobs use seed 42, AdamW, cosine scheduling, 10% warmup, and a single GPU.

### Retrieval-Augmented Generation

The RAG pipeline uses Wikivoyage as the external knowledge source:

1. Chunk Wikivoyage pages into overlapping passages.
2. Embed passages with `intfloat/e5-base-v2`.
3. Store embeddings in a FAISS index.
4. Retrieve top-k passages for each question.
5. Prepend retrieved context to the Llama 3 chat prompt.

RAG assets live in `rag_data/`, and precomputed datasets live in `data/*_rag.csv`.

### Decoding and Ensembling

Greedy decoding is the default. Self-consistency samples multiple candidate outputs at temperature 0.7 and majority-votes parsed MCQ answers or normalized SAQ strings. The repository also includes a majority-vote ensemble script for combining submission files.

## Project Structure

```text
culturalbench_project/
|-- Culturalbench report.pdf        # Final project report
|-- README.md
|-- requirements.txt
|-- run_all_experiments.sh          # Batch experiment runner
|-- configs/
|   |-- config.yaml                 # Baseline LoRA config
|   |-- experiment_config.yaml      # Full method comparison config
|   `-- rag_lora_config.yaml        # RAG + LoRA config
|-- data/
|   |-- train_dataset_mcq.csv
|   |-- train_dataset_saq.csv
|   |-- test_dataset_mcq.csv
|   |-- test_dataset_saq.csv
|   `-- *_rag.csv                   # Datasets with retrieved context
|-- rag_data/
|   |-- wikivoyage.xml
|   |-- wikivoyage_passages.json
|   `-- faiss_e5.index
|-- scripts/
|   |-- train.py                    # LoRA training entry point
|   |-- run_experiment.py           # Full FT / PEFT experiment runner
|   |-- train_rag.py                # RAG-aware training
|   |-- precompute_rag_context.py   # Add rag_context to datasets
|   |-- generate_submission.py      # Produce Codabench TSV/ZIP files
|   |-- ensemble_predictions.py     # Majority-vote submissions
|   `-- error_analysis_train.py     # Error taxonomy analysis
|-- src/
|   |-- data/                       # Loading, preprocessing, datasets
|   |-- inference/                  # Prediction, parsing, self-consistency
|   |-- models/                     # Llama loading and PEFT methods
|   |-- training/                   # Trainer and metrics
|   `-- utils/                      # Logging, seeds, GPU helpers
|-- notebooks/
|   `-- eda.ipynb
|-- checkpoints/                    # Trained model/adapters
|-- submissions/                    # Generated leaderboard submissions
|-- outputs/                        # Error analysis and diagnostic outputs
`-- logs/                           # Cluster job logs
```

## Setup

Create an environment and install dependencies:

```bash
conda create -n culturalbench python=3.10 -y
conda activate culturalbench
pip install -r requirements.txt
```

Log in to Hugging Face and make sure you have access to Llama 3:

```bash
huggingface-cli login
```

Model page: <https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct>

## Usage

### Run a Simple LoRA Training Job

```bash
python scripts/train.py \
  --task mcq \
  --config configs/config.yaml \
  --output_dir checkpoints/lora_mcq_42
```

```bash
python scripts/train.py \
  --task saq \
  --config configs/config.yaml \
  --output_dir checkpoints/lora_saq_42
```

### Run Method Comparisons

```bash
python scripts/run_experiment.py \
  --method lora \
  --task mcq \
  --config configs/experiment_config.yaml \
  --epochs 3 \
  --lora_r 16 \
  --generate_submission
```

Supported methods:

- `full_finetune`
- `lora`
- `prompt_tuning`
- `prefix_tuning`
- `ia3`

Supported tasks:

- `mcq`
- `saq`
- `both`

To run the batch script:

```bash
./run_all_experiments.sh --methods-only
```

For a smoke test:

```bash
./run_all_experiments.sh --debug --quick
```

### Precompute RAG Context

```bash
python scripts/precompute_rag_context.py \
  --task mcq \
  --input data/train_dataset_mcq.csv \
  --output data/train_dataset_mcq_rag.csv \
  --faiss_index rag_data/faiss_e5.index \
  --wikivoyage rag_data/wikivoyage_passages.json \
  --top_k 5 \
  --max_context 1500
```

Repeat with `--task saq` and the SAQ input/output paths for short-answer data.

### Generate a Submission

```bash
python scripts/generate_submission.py \
  --mcq_checkpoint checkpoints/full_finetune_mcq_42_20260117_221612 \
  --saq_checkpoint checkpoints/full_finetune_saq_42_20260117_211805/saq \
  --task both \
  --output_dir submissions/full_finetune
```

The script writes:

- `mcq_prediction.tsv`
- `saq_prediction.tsv`
- `submission.zip`

### Ensemble Predictions

```bash
python scripts/ensemble_predictions.py \
  --mcq_preds submissions/full_finetune/mcq_prediction.tsv submissions/lora_rag_precompute/mcq_prediction.tsv \
  --saq_preds submissions/full_finetune/saq_prediction.tsv submissions/lora/saq_prediction.tsv \
  --output_dir submissions/ensemble
```

## Error Analysis Summary

The report analyzes errors from the best full fine-tuned model on the training set. The dominant error category is `missing_cultural_fact`, especially for SAQ. SAQ also has format errors where the model gives verbose lists instead of a short answer, and some apparent mistakes are ambiguity cases where the output matches a valid non-primary annotation.

| Error Type | MCQ | SAQ |
| --- | ---: | ---: |
| format_or_parsing | 0 | 175 |
| country_confusion | 27 | 0 |
| temporal_drift | 0 | 0 |
| ambiguity | 0 | 51 |
| missing_cultural_fact | 50 | 785 |
| **Total errors** | **77 / 836** | **1011 / 1333** |

## Submission Target

Codabench competition: <https://www.codabench.org/competitions/11605/>

## Limitations

The study is limited to English questions and four countries. Wikivoyage has uneven regional coverage, and noisy retrieved context can hurt generation. Larger models and broader retrieval or decoding settings were not explored because of compute constraints.

## Author

Pareel H. Amre

## License

Academic course project for SecretLLM at TU Dresden.

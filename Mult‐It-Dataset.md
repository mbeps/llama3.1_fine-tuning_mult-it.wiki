# Overview

This page documents the Mult-IT dataset and the data engineering pipeline used to fine-tune **Llama 3.1 8B Ita** (`DeepMount00/Llama-3.1-8b-ITA`) on Italian cultural alignment tasks. It covers the dataset's origin, structure, and selection rationale, followed by a detailed description of the formatting, tokenisation, and training configuration applied in the Llama 3.1 fine-tuning repository (`llama3.1_fine-tuning_mult-it-main/`). The Llama 3.1 variant represents the **standard SFT baseline** in the project — no chain-of-thought augmentation, no quantisation, plain prompt formatting.

---

# The Mult-IT Dataset

## Origin

Mult-IT is a large-scale native Italian multiple-choice exam dataset introduced by Rinaldi et al. at CLiC-it 2024 [1]. It was developed as part of the CALAMITA challenge and covers authentic Italian examination material — not machine-translated content. The dataset was provided under a **research-only licence**, with explicit permission granted by Matteo Rinaldi for use in this project [7].

## Format and Domains

Each sample is a multiple-choice question-answer pair with between three and five answer options. Questions are grouped across **12 domains** divided into two thematic categories:

| Category | Domains |
|---|---|
| **Culture & Commonsense** | Art, Civic Education, Current Events, Geography, History, Literature, Tourism |
| **Language Capability** | Lexicon, Morphology, Orthography, Synonyms, Syntax |

The training split contains approximately **90,000 samples**, making it sufficiently large for full-epoch fine-tuning runs.

## Selection Rationale

Mult-IT was selected over two alternative datasets that were evaluated and rejected:

| Dataset | Reason Rejected |
|---|---|
| **MorphyNet** [Batsuren et al., 2022] | Inflection-table format is incompatible with multiple-choice tasks; degraded performance on other domains |
| **BLM-CausI / BLM-Odl** [de la Cruz et al., 2024] | Narrow rule-based prediction task; no overlap with ITALIC's broad knowledge domains; degraded results |
| **Mult-IT** ✓ | Direct format compatibility with the ITALIC benchmark [6]; native Italian; broad domain coverage |

The decisive factor was **format compatibility**: Mult-IT's multiple-choice structure mirrors the ITALIC benchmark exactly, ensuring that training and evaluation share the same task framing. This alignment is what the rejected datasets lacked.

## JSONL Schema

Training data is stored in JSONL format, with one JSON object per line. The base schema (used in the Llama 3.1 variant) is:

```json
{
  "question": "Quale articolo della Costituzione italiana sancisce il principio di uguaglianza?",
  "options": [
    {"A": "Articolo 1"},
    {"B": "Articolo 3"},
    {"C": "Articolo 10"},
    {"D": "Articolo 27"}
  ],
  "answer": "B"
}
```

See [Section 4](#4-dataset-schema) for the full field-level schema table.

---

# Data Engineering Pipeline

## Data Loading

Data is loaded via a static `load_jsonl()` method in `LlamaFineTuning`:

- Reads the file line by line with UTF-8 encoding
- Parses each line as a JSON object
- Returns a `list[dict]`

No filtering, deduplication, or preprocessing is applied at load time. The Llama variant operates on raw Mult-IT samples as-is.

## Prompt Construction

The prompt format is **plain text** — no chat template, no system prompt, no special tokens. Italian-language labels are used throughout:

```
Domanda: {question}

A) {option_A_text}
B) {option_B_text}
C) {option_C_text}
D) {option_D_text}

Risposta: {answer_letter}
```

Options are formatted as `{letter}) {text}` joined by newlines. The `Risposta:` line is included during training (supervised signal) and omitted during inference. This minimalist format was a deliberate design choice: Llama 3.1 8B Ita does not support a reasoning/thinking mode, so no `<think>` tags or chat template wrapping are required.

## Dataset Preparation

The `prepare_dataset()` method iterates all loaded samples, calls `format_prompt()` with the answer included, and wraps each result as `{"text": formatted_string}`. The list is then converted to a `datasets.Dataset` object via `Dataset.from_list()` for compatibility with `SFTTrainer`.

## Tokenisation

Tokenisation is handled internally by `SFTTrainer`. Key parameters:

| Parameter | Value |
|---|---|
| `max_length` | 512 tokens |
| `dataset_text_field` | `"text"` |
| `packing` | `True` (sequence packing enabled) |
| `padding_side` | `"right"` |
| `pad_token` | Set to `eos_token` |

Sequence packing (`packing=True`) combines multiple short examples into a single sequence up to `max_length`, improving GPU utilisation by reducing padding waste.

## No Thinking / CoT Mode

Unlike the Qwen3 and Magistral variants, the Llama 3.1 pipeline has **no chain-of-thought injection**. There is no `ThinkingMode` enum, no `<think>` tag handling, and no hybrid dataset mixing. This makes the Llama 3.1 fine-tuning the cleanest, most straightforward pipeline in the project — a pure SFT baseline on standard Q&A pairs.

## Library Stack

| Library | Role |
|---|---|

| `transformers` | `AutoModelForCausalLM`, tokeniser |
| `peft` | LoRA adapter configuration [2] |
| `trl` (SFTTrainer) | Supervised fine-tuning loop [5] |
| `datasets` | Dataset wrapper (`Dataset.from_list()`) |
| `torch` | bfloat16 mixed-precision training |

---

# Dataset Schema

## Field Reference

| Field | Type | Required | Example |
|---|---|---|---|
| `question` | `string` | Yes | `"Quale articolo della Costituzione..."` |
| `options` | `array[object]` | Yes | `[{"A": "..."}, {"B": "..."}, ...]` |
| `answer` | `string` | Yes | `"B"` |
| `thinking` | `string` | No (absent in Llama variant) | `"Okay, let's think about this..."` |
| `category` | `string` | No | `"History"` |

The `thinking` and `category` fields are **not present** in the Llama 3.1 training data. They appear only in the Magistral and Qwen3 fine-tuning variants.

## Data Pipeline Diagram

```mermaid
flowchart LR
    A[Raw JSONL\ndata/train.jsonl] --> B[load_jsonl\nUTF-8, line-by-line]
    B --> C[format_prompt\nDomanda / Risposta\nplain text]
    C --> D[Dataset.from_list\nHuggingFace datasets]
    D --> E[SFTTrainer\npacking=True\nmax_length=512]
    E --> F[LoRA Fine-Tuned\nLlama 3.1 8B Ita]
```

---

# Fine-Tuning Configuration

## LoRA Configuration

Standard LoRA [2] is used — no quantisation (no QLoRA, no BitsAndBytes). The model is loaded in `bfloat16` with `device_map="auto"`.

| Parameter | Value |
|---|---|
| `lora_r` (rank) | 24 |
| `lora_alpha` | 48 (2× rank — standard scaling) |
| `lora_dropout` | 0.1 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Precision | `bfloat16` |
| Quantisation | None |

All seven linear projection layers in both the attention and feed-forward blocks are targeted, giving broad coverage without modifying embedding or normalisation layers.

## Training Hyperparameters

| Parameter | Value |
|---|---|
| `batch_size` (per device) | 4 |
| `gradient_accumulation_steps` | 8 |
| Effective batch size | 32 |
| `learning_rate` | 5e-5 |
| `num_epochs` | 1 |
| `lr_scheduler_type` | `cosine` |
| `warmup_ratio` | 0.1 |
| `weight_decay` | 0.01 |
| `gradient_checkpointing` | `True` |
| `dataloader_num_workers` | 4 |
| `dataloader_pin_memory` | `True` |
| `seed` | 42 |
| `output_dir` | `./results_optimized` |

A single epoch over the full training set is sufficient given the dataset size (~90K samples) and the fact that LoRA adapters are being trained rather than full model weights.

---

# Data Files

| File | Schema | Description |
|---|---|---|
| `data/train.jsonl` | Base (question, options, answer) | Main training file. Standard Mult-IT samples with no CoT augmentation. Approximately 90,000 samples from the Mult-IT training split. Used exclusively for SFT; no validation split is applied during training. |

The evaluation dataset is the **ITALIC benchmark** [6] — a separate held-out benchmark. Mult-IT training data is never used for evaluation.

---

# References

[1] Rinaldi, M., Gili, G., Francis, S., Goffetti, G., Patti, V., & Nissim, M. (2024). Mult-IT: A Multi-task Benchmark for Italian. *Proceedings of CLiC-it 2024*.

[2] Hu, E. J., Shen, Y., Wallis, P., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv:2106.09685*.

[3] Meta AI (2024). Meta Llama 3.1. https://llama.meta.com/

[4] Unsloth (2024). Unsloth — Fast LLM Fine-tuning. https://github.com/unslothai/unsloth

[5] Von Werra, L., et al. (2023). TRL: Transformer Reinforcement Learning. https://github.com/huggingface/trl

[6] Seveso, A., et al. (2025). ITALIC: An Italian Cultural Alignment Benchmark. *Proceedings of NAACL 2025*.

[7] Bepary, M. (2024). Alignment in Large Language Models. Master's thesis, King's College London.

[8] Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS 2023)*. arXiv:2305.14314.

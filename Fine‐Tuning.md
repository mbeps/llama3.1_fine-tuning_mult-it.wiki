# Overview

This pipeline is part of an MSc Artificial Intelligence project (*Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding*, King's College London, 7CCSMPRJ) that investigates **cultural and linguistic alignment** of large language models for Italian. The primary evaluation instrument is the ITALIC benchmark [4], a 10,000-question Italian-language multiple-choice suite spanning cultural knowledge and language capability.

| Field | Value |
|---|---|
| **Model** | `DeepMount00/Llama-3.1-8b-ITA` [5] |
| **Base family** | Meta Llama 3.1 8B [6] |
| **Architecture type** | Decoder-only causal LM |
| **Reasoning mode** | Non-reasoning — standard supervised fine-tuning (SFT), no chain-of-thought |
| **Fine-tuning method** | LoRA (Low-Rank Adaptation) [1] without quantisation |
| **Training dataset** | Mult-IT / CALAMITA — Italian multiple-choice QA [3] |
| **Evaluation benchmark** | ITALIC [4] |

The Italian-adapted checkpoint `DeepMount00/Llama-3.1-8b-ITA` achieves **70.49%** overall accuracy on ITALIC at baseline (versus 66.38% for the multilingual base). The goal of this fine-tuning iteration is to improve performance on language capability tasks (morphology, orthography, syntax), where smaller models exhibit a disproportionate weakness relative to culture and commonsense tasks. This pipeline represents **Iteration 1** of a 3-iteration experimental design, establishing the baseline SFT approach before hybrid reasoning was explored in subsequent iterations.

---

# Architecture

## Llama 3.1 8B

Llama 3.1 8B [6] is a **decoder-only transformer** with approximately 8 billion parameters. Key architectural features include:

- **Rotary Position Embeddings (RoPE)** — relative positional encoding applied to query and key projections.
- **Grouped Query Attention (GQA)** — reduces the KV-cache memory footprint by sharing key/value heads across groups of query heads.
- **SwiGLU activation** — gated linear unit with Swish activation in the feed-forward blocks, replacing the standard ReLU MLP.
- **RMSNorm** — root mean-square layer normalisation in place of LayerNorm.

This is a **non-reasoning model**: it produces a direct answer token without any intermediate thinking steps. There are no `<think>` tags, no chain-of-thought scaffolding, and no reasoning-toggle API. The model is fine-tuned in Iteration 1 of the project as the primary non-reasoning baseline, serving as a control against which reasoning-capable hybrid models (Qwen3, Magistral-Small) are compared.

## LoRA

LoRA [1] freezes all pre-trained weights and injects trainable low-rank matrices into targeted linear layers. For a weight matrix $W_0 \in \mathbb{R}^{d \times k}$, the adapted forward pass is:

$$W' = W_0 + \frac{\alpha}{r} \cdot BA$$

where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, rank $r \ll \min(d, k)$, and $\alpha/r$ is a fixed scaling factor. Only $A$ and $B$ are trained; $W_0$ remains frozen throughout. This reduces the number of trainable parameters by orders of magnitude compared to full fine-tuning, with no additional inference latency once the adapter is merged.

```mermaid
flowchart TD
    subgraph Frozen["Frozen Base Layer (W₀)"]
        W["W₀ · x"]
    end

    subgraph LoRA["LoRA Adapter"]
        A["A  (r × k) — trainable"]
        B["B  (d × r) — trainable"]
        Scale["Scale: α/r"]
        A --> B --> Scale
    end

    Input["Input x"] --> W
    Input --> A
    Scale --> Add["⊕  Residual Addition"]
    W --> Add
    Add --> Output["Output h"]
```

---

# Dataset

## Mult-IT / CALAMITA [3]

Mult-IT is a large-scale, native Italian multiple-choice question-answering dataset constructed from authentic Italian public examination materials (not machine-translated). It was introduced as part of the **CALAMITA** shared task at EVALITA 2023 and covers domains that directly mirror the ITALIC benchmark: morphology, orthography, syntax, lexicon, literature, geography, history, civic education, and art. Questions are formatted as A–E multiple-choice items with a single correct answer.

The dataset was accessed with explicit author permission under a research-only licence.

## Format

Each training record is a JSONL line with the following schema:

```json
{
  "question": "...",
  "options": [{"A": "..."}, {"B": "..."}, {"C": "..."}, {"D": "..."}, {"E": "..."}],
  "answer": "C",
  "category": "syntax",
  "macro_category": "language capability"
}
```

Options are variable in number (3, 4, or 5 per question). Answer labels are single uppercase letters.

## Prompt Template

No system prompt or chat template is applied. Each record is serialised into a plain Italian MCQ string by `LlamaFineTuning.format_prompt()`:

```
Domanda: {question}

A) {option_A}
B) {option_B}
C) {option_C}
...

Risposta: X
```

During training, the `answer` field is appended. During evaluation, the prompt is truncated at `Risposta:` and the model generates the answer letter.

## Tokenisation

| Setting | Value |
|---|---|
| **Tokeniser class** | `AutoTokenizer` (HuggingFace `transformers`) |
| **Padding token** | Set to `eos_token` when `pad_token` is `None` |
| **Padding side** | `"right"` |
| **Max length** | `512` tokens |
| **Packing** | `True` — `ConstantLengthDataset` concatenates examples end-to-end [2] |

Packing eliminates wasted padding on short MCQ sequences, significantly increasing GPU utilisation. The `dataset_text_field` is set to `"text"`.

---

# Fine-Tuning Pipeline

```mermaid
flowchart LR
    A["Raw JSONL Dataset"] --> B["Analyse Data\ndistribution stats"]
    B --> C["Load Base Model\nBF16 precision"]
    C --> D["Apply LoRA Config\nr=24, α=48"]
    D --> E["Format Prompts\nDomanda template"]
    E --> F["HF Dataset\npacking=True"]
    F --> G["SFTTrainer\nSFTConfig"]
    G --> H["Train\n1 epoch"]
    H --> I["Save LoRA Adapters\nadapter_model.safetensors"]
```

## LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (`r`) | `24` |
| Alpha (`α`) | `48` — scale factor $\alpha / r = 2.0$ |
| Dropout | `0.1` |
| Bias | `"none"` — bias parameters are frozen |
| Task type | `CAUSAL_LM` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

All seven linear projections in each transformer block are targeted — the full attention mechanism (`q`, `k`, `v`, `o`) and both MLP projections (`gate`, `up`, `down`). This is a broad LoRA coverage that maximises adaptation capacity whilst keeping the parameter footprint modest.

## Training Configuration

| Parameter | Value |
|---|---|
| Learning rate | `5e-5` |
| Per-device batch size | `4` |
| Gradient accumulation steps | `8` |
| Effective batch size | `32` (4 × 8) |
| Epochs | `1` |
| LR scheduler | `cosine` [7] |
| Warmup ratio | `0.1` (10 % of total steps) |
| Weight decay | `0.01` |
| Mixed precision | `bf16=True` [8] |
| Gradient checkpointing | `True` (`use_reentrant=False`) |
| Max sequence length | `512` tokens |
| Packing | `True` |
| Optimiser | AdamW (HuggingFace default) |
| Seed | `42` |
| Save strategy | `"epoch"` |
| Logging steps | `20` |
| Dataloader pin memory | `True` |
| Dataloader workers | `4` |
| Output directory | `./results_optimized` |

The cosine learning rate schedule [7] — a single half-cosine decay without warm restarts — linearly warms up the learning rate from 0 to `5e-5` over the first 10 % of training steps, then decays smoothly following a half-cosine curve. This prevents large gradient updates from destabilising the frozen pre-trained weights early in training, when the LoRA matrices `A` and `B` are randomly initialised.

Gradient accumulation [see 2] simulates an effective batch size of 32 without requiring additional GPU memory per step:

<!-- $$\text{effective\_batch} = \text{batch\_size} \times \text{grad\_accum\_steps} = 4 \times 8 = 32$$ -->

$$\text{effective\\_batch} = \text{batch\\_size} \times \text{grad\\_accum\\_steps} = 4 \times 8 = 32$$

## Trainer

The trainer is `SFTTrainer` from the TRL library [2], configured via `SFTConfig` (a `TrainingArguments` subclass). Key settings:

- `packing=True` — wraps the dataset in `ConstantLengthDataset`, concatenating tokenised examples into fixed-length blocks of `max_length=512` tokens.
- `dataset_text_field="text"` — instructs `SFTTrainer` to read the `"text"` column from the dataset.
- No custom `Trainer` subclass; no PEFT `peft_config` argument passed — the model is wrapped with `get_peft_model()` directly before training.

---

# Model Saving

After training, only the **LoRA adapter weights** are saved. The base model is never merged or modified:

| Step | Detail |
|---|---|
| **Method** | `trainer.save_model()` — PEFT adapter format |
| **Artefacts** | `adapter_config.json`, `adapter_model.safetensors` |
| **Tokeniser** | `tokenizer.save_pretrained(config.output_dir)` |
| **Output path** | `./results_optimized` |
| **Full model merge** | Not performed — no `merge_and_unload()` call |
| **Hub push** | Not performed — `push_to_hub=False` |

To use the adapter at inference time, load the base model and apply the adapter via `PeftModel.from_pretrained()`.

---

# Evaluation

The fine-tuned model is evaluated on the **ITALIC benchmark** [4], a zero-shot Italian multiple-choice suite with 10,000 questions across 12 domains:

| Macro-category | Domains |
|---|---|
| Culture & Commonsense | History, Geography, Literature, Art, Civic Education, Current Events, Tourism |
| Language Capability | Morphology, Orthography, Syntax, Lexicon, Synonyms |

## Inference Configuration

| Setting | Value |
|---|---|
| Decoding strategy | Greedy (`do_sample=False`) |
| `max_new_tokens` | `5` |
| Answer extraction | Regex `\b([ABCDE])\b` on upper-cased output |
| Primary metric | Exact-match accuracy (`correct / total`) |

The model is placed in `eval()` mode and a truncated prompt ending at `Risposta:` is passed to `model.generate()`. Only the generated suffix (decoded from the tokens after the prompt) is inspected for the answer letter. Cases where no letter is matched are tracked separately as failed extractions.

Results are compared between the **base checkpoint** (`DeepMount00/Llama-3.1-8b-ITA`) and the **fine-tuned adapter**, with per-category breakdowns reported across both ITALIC macro-categories.

---

# Results

The following results are drawn from the project report (*Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding*, King's College London).

| Metric | Base Model | Fine-Tuned | Change |
|---|---|---|---|
| Overall accuracy (ITALIC) | 70.49% | 73.91% | **+3.42 pp** |
| Language Capability | — | — | **+4.80 pp** |

Fine-tuning on the Mult-IT dataset produced a meaningful improvement across both macro-categories, with Language Capability showing the larger gain (+4.80 pp), consistent with the hypothesis that the dataset's coverage of morphology, orthography, and syntax directly targets the identified weakness in smaller Italian-adapted models.

---

# Key Design Decisions

| Decision | Rationale |
|---|---|
| **No quantisation (bfloat16 full precision)** | Llama 3.1 8B with LoRA fits in ~24 GB VRAM; BF16 [8] provides the same dynamic range as FP32 without loss scaling, avoiding the overflow risk of FP16. QLoRA was reserved for the larger Magistral-Small (24B). |
| **`packing=True`** | Italian MCQ prompts are short; packing maximises GPU utilisation by eliminating per-sequence padding tokens. |
| **Plain-text prompt format** | No chat template, no `[INST]` tokens. The format matches the benchmark evaluation prompt used in ITALIC, ensuring train–eval consistency. |
| **LoRA over full fine-tuning** | Full fine-tuning (FFT) risks catastrophic forgetting of general Italian knowledge and is computationally expensive. LoRA trains <1 % of parameters whilst preserving the pre-trained weight manifold. |
| **Broad target module coverage** | Targeting all seven linear layers (attention + MLP) provides more adaptation capacity than attention-only LoRA, beneficial for domain-specific lexical and syntactic knowledge. |
| **Single epoch** | The Mult-IT dataset is large enough relative to the task; single-epoch training reduces overfitting risk on the narrow MCQ format. |

---

# References

1. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685. <https://arxiv.org/abs/2106.09685>

2. HuggingFace TRL. *SFTTrainer — Supervised Fine-Tuning Trainer*. <https://huggingface.co/docs/trl/sft_trainer>

3. Rinaldi, A., et al. (2024). *Mult-IT: Multiple Choice Questions on Multiple Topics in Italian — A CALAMITA Challenge*. Proceedings of LREC-COLING 2024. <https://aclanthology.org/2024.clicit-1.131.pdf> Dataset: <https://huggingface.co/datasets/sapienzanlp/Mult-IT>

4. Seveso, A., et al. (2025). *ITALIC: An Italian Culture-Aware Natural Language Benchmark*. Proceedings of NAACL 2025. <https://aclanthology.org/2025.naacl-long.68.pdf>

5. Montebovi, M. (DeepMount00). *DeepMount00/Llama-3.1-8b-ITA*. HuggingFace Model Hub. <https://huggingface.co/DeepMount00/Llama-3.1-8b-ITA>

6. Meta AI. (2024). *The Llama 3 Herd of Models*. Technical Report. <https://ai.meta.com/research/publications/the-llama-3-herd-of-models/>

7. HuggingFace. *`get_cosine_schedule_with_warmup` — Transformers Optimisation Utilities*. HuggingFace Transformers documentation. <https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules#transformers.get_cosine_schedule_with_warmup> — implements a single half-cosine decay (no warm restarts).

8. Google Brain / HuggingFace. *Mixed Precision Training with BF16*. HuggingFace Transformers documentation. <https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one#mixed-precision>

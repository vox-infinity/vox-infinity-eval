<div align="center">

# Vox-Infinity Evaluation Suite

**Evaluation utilities for long-context spoken language models**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![Context Length](https://img.shields.io/badge/Context-Configurable-orange.svg)](#context-length)
[![Judge](https://img.shields.io/badge/LLM%20Judge-Prompt--Faithful-purple.svg)](#llm-as-a-judge-evaluation)

</div>

---

## Overview

This repository provides scoring and aggregation utilities for **Vox-Infinity**, a benchmark designed to evaluate long-context memory and paralinguistic understanding in spoken language models across three complementary scenarios:

| Subset | Scenario | QA Format | Samples | Primary Capability |
|---|---|---|---:|---|
| **UMT** (`Ultra Multi-Turn Dialogues`) | Rapid back-and-forth multi-turn dialogues | Open-ended | 7,086 | Fine-grained lexical & slot retrieval |
| **PM** (`Personal Monologues`) | Extended single-speaker monologues | Open-ended | 1,050 | Long-range narrative reasoning |
| **BSD** (`Beyond-Semantic Dialogues`) | Extended emotional dialogues (Natural + Controlled) | Multiple-choice | 5,380 | Acoustic/paralinguistic emotion memory |

Use a model adapter or your own inference runner to produce JSONL predictions. The Judge scores those predictions and can resume from completed records. The summary script reports accuracy by evidence distance.

---

## Directory Structure

```text
vox-infinity-eval/
├── README.md
├── config.yaml                  # Blank template for dataset, model & Judge API config
├── prompts.py                   # Shared open-ended judge prompt (Correct / Incorrect / Unknown)
├── run_eval_template.py         # Inference adapter template (Audio & Text history)
├── run_judge.py                 # Stdlib-only, resumable LLM judge with exponential backoff
├── summarize.py                 # Aggregates duration bins & Natural/Controlled BSD splits
└── scripts/
    └── download_models.sh       # Public Hugging Face Hub download helper
```

---

## Quickstart

### 1. Download Model Checkpoints

Use the standard Hugging Face CLI (requires `pip install -U "huggingface_hub[cli]"`):

```bash
bash scripts/download_models.sh ./checkpoints
```

> Edit `scripts/download_models.sh` to uncomment the models you want to evaluate. If a repository is gated, run `huggingface-cli login` first.

### 2. Configure Paths and Judge API

Fill in `config.yaml` with your local dataset directories, model checkpoint paths, and OpenAI-compatible Judge endpoint. All sensitive fields are intentionally left blank:

```yaml
inference_template:
  model_name: ""
  model_path: ""
  max_seq_length: null  # Choose for your model and backend
  max_new_tokens: null  # Set the generation budget separately

judge:
  api_base: ""         # e.g. https://api.openai.com/v1
  api_key: ""          # Or export VOX_JUDGE_API_KEY in your shell
  model: ""            # e.g. gpt-4o-mini
  workers: 6
```

### 3. Run Inference

Implement `load_model()` and `generate_answer()` in `run_eval_template.py`, or use your own inference runner and export predictions in the JSONL format below. The supplied template defines the output format and adapter hooks.

### Context Length

Choose the context and generation budgets in your runner. The `inference_template` section in `config.yaml` records those choices for an adapter. Leave `max_seq_length` unset to use the model's native limit, or specify a budget supported by your model and backend. For paper reproduction, use the recorded settings for the corresponding model and subset.

| Backend or model | Where to set the limit |
|---|---|
| vLLM | Set `max_model_len` when initializing the engine. Pass the same budget to the multimodal processor if it exposes a separate limit. |
| Model-specific chat API | Set its input budget explicitly when needed. MiniCPM-o, for example, accepts `max_inp_length` in `chat()`. |
| Transformers checkpoint that requires a positional override | Load a local configuration override before model initialization. Check that the architecture supports the requested length and configure RoPE scaling if the model requires it. |
| Hosted API | Use the provider's supported model and context limit. |

Keep the complete history available to the model. Check the actual encoded audio or text input, including the question and chat template, plus the generation budget against the effective context limit. Record the effective limit and overflow separately from predictions. Use a separate output file when switching context settings.

### 4. Score Outputs with LLM-as-a-Judge

`run_judge.py` can run with the Python standard library and uses the open-ended three-label prompt in `prompts.py` for UMT, PM, and BSD, skips already-scored items on restart, and handles HTTP `429`/transient failures with backoff:

```bash
export VOX_JUDGE_API_KEY="your-api-key"

python run_judge.py \
  --config config.yaml \
  --input ./results/<model_name>/<subset>_audio.jsonl \
  --output ./results/<model_name>/<subset>_audio_judged.jsonl \
  --workers 6
```

For BSD, keep the original options in the prediction JSONL when available. The Judge receives the question, reference answer, and model response. Use a fresh output file when scoring a BSD run under the shared prompt so a previous Judge output is not reused.

### 5. Summarize Metrics

Use fully judged predictions with valid durations. Check the number of unique questions against the evaluation split before reporting accuracy.

Compute overall accuracy, required-context-duration bins (`0–2m`, `2–4m`, `4–8m`, `8m+`), and `Natural` / `Controlled` breakdowns for **BSD**:

```bash
python summarize.py ./results/<model_name>/<subset>_audio_judged.jsonl
```

---

## Unified Evaluation Protocol

To ensure fair, reproducible comparisons across spoken language models:

- **Full dialogue history** with a context budget selected for the model and backend.
- **Deterministic decoding** (`do_sample = False` / `temperature = 0`).
- **Shared open-ended judging** (`Correct`, `Incorrect`, `Unknown`) for all three tasks. Only `Correct` earns credit.
- **Consistent BSD split pairing**: Natural (`n = 2,758`) and Semantically Controlled (`n = 2,622`).
- **Auditability**: Output JSONL records preserve `session_id`, `question_id`, `history_duration`, `model_output`, and judge verdict (`result.evaluation`, `result.success`).

---

## Output JSONL Schema

Each judged line contains:

```json
{
  "session_id": "MUL0001",
  "question_id": "MUL0001_0",
  "question": "What is my telephone number?",
  "options": "",
  "correct_answer": "Your telephone number is 561-916-8228.",
  "model_output": "Your telephone number is 561-916-8228.",
  "history_duration": 12.7,
  "max_seq_length": 65536,
  "result": {
    "evaluation": "Correct",
    "score": 1,
    "success": true,
    "error": null
  }
}
```

---

## Reference Results

See the [Vox-Infinity leaderboard](https://vox-infinity.github.io/#leaderboard) for published results by model, task, and history modality.

## Citation

If you find Vox-Infinity or this evaluation toolkit useful in your research, please cite our paper:

```bibtex
@inproceedings{voxinfinity2027,
  title     = {Vox-Infinity: Benchmarking the Limits of Long-Context Spoken Language Models},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

Released under the **MIT License**.

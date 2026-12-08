# zolai-training — LoRA/QLoRA fine-tuning + GGUF export
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Version: 0.1.0](https://img.shields.io/badge/Version-0.1.0-blue.svg)

<p align="center"><img src="logo.png" alt="Zolai AI" width="120"></p>

Fine-tuning small Zolai LLMs (0.5B–3B) via PEFT/TRL, adapter merge + GGUF export.

## What's here
- `scripts/training/` — LoRA (FP16 r=16) / QLoRA (NF4 r=8) sessions
- `kaggle_notebook_upload/` — canonical Kaggle notebook + kernel metadata for the Qwen2.5-0.5B QLoRA T4x2 flow (`kaggle_notebook.ipynb`); the session-1 fresh-start copy is kept as `kaggle_notebook_0_5b_session1_fresh.backup.ipynb`
- `kaggle_dataset/` — Kaggle dataset metadata, README, and `train_kaggle_t4x2.py` (heavy `.jsonl` mirrored, not committed)

## Kaggle training (current)
- Notebook: [`kaggle_notebook_upload/kaggle_notebook.ipynb`](kaggle_notebook_upload/kaggle_notebook.ipynb)
- Kernel: `peterpausianlian/zolai-llm-finetuning-t4x2`
- Dataset: `peterpausianlian/zolai-llm-training-dataset` — inputs `llm_train_clean_v2.jsonl` / `llm_val_clean_v2.jsonl`
- Model: `Qwen/Qwen2.5-0.5B-Instruct`, QLoRA 4-bit, 100k-sample resumable sessions via HF adapter `peterpausianlian/zolai-qwen-0.5b`

## Hardware
- LoRA FP16 on T4x2; QLoRA NF4 for 3B; target ~5.1M-pair dataset.

## Note
Models/adapters publish to HF Hub (`peterpausianlian/zolai-*`) — credentials env-only.

---

## Part of the Zolai-AI org

This repo is a component of the **Zolai-AI** organization — see the
[org profile](https://github.com/Zolai-AI) for the full ecosystem and
[`.github/CONTRIBUTING.md`](https://github.com/Zolai-AI/.github/blob/main/CONTRIBUTING.md) to contribute.

---

*Zolai AI · preserving Tedim Zolai (ZVS 2018) with a RAG-first bilingual toolkit for the Zomi people.*



---

## Org context

Full project ecosystem, architecture, design, status & plans: **[Zolai AI Project Brain](https://github.com/Zolai-AI/.github/blob/main/docs/ZOLAI_AI_PROJECT_BRAIN.md)**.
Part of the [Zolai-AI](https://github.com/Zolai-AI) org.

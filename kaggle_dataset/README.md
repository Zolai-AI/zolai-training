# Zolai LLM Training Dataset

Kaggle dataset published as **`peterpausianlian/zolai-llm-training-dataset`**.

## Files

- `llm_train_clean_v2.jsonl` — cleaned v2 training split (ChatML records).
- `llm_val_clean_v2.jsonl` — cleaned v2 validation split.
- `dataset-metadata.json` — Kaggle dataset metadata (published as `peterpausianlian/zolai-language-dataset-v2`).
- `kernel-metadata.json` — metadata for the paired training kernel.
- `train_kaggle_t4x2.py` — standalone Kaggle T4x2 training script (reference).

Bulk `.jsonl` files are mirrored to Kaggle / shared storage and are not committed
to this repository.

## Current training flow (clean v2)

The current notebook is **`kaggle_notebook_upload/kaggle_notebook.ipynb`**, published
as kernel **`peterpausianlian/zolai-llm-finetuning-t4x2`**.

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Method: QLoRA 4-bit (NF4)
- Data: `llm_train_clean_v2.jsonl` / `llm_val_clean_v2.jsonl`
- Sessions: 100k-sample chunks, resumable across Kaggle runs
- Adapter checkpoint / resume: `peterpausianlian/zolai-qwen-0.5b` (Hugging Face)
- Dataset source: `peterpausianlian/zolai-llm-training-dataset`

Each session sets `SESSION`, `CHUNK_START`, and `RESUME_ADAPTER` in the notebook's
*Session Config* cell, then saves a public run so Kaggle Secrets are available.
The adapter is uploaded to the HF repo and zipped as a backup at the end of the run.

An unmodified session-1 (fresh start) copy is kept for reference at
`kaggle_notebook_upload/kaggle_notebook_0_5b_session1_fresh.backup.ipynb`.

## Usage

1. Attach `peterpausianlian/zolai-llm-training-dataset` as a dataset source.
2. Open `kaggle_notebook_upload/kaggle_notebook.ipynb` in the kernel
   `peterpausianlian/zolai-llm-finetuning-t4x2`.
3. Update the session config and run **Save Version → Save & Run All (Public)**.

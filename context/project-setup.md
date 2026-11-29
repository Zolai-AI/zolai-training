# Project Setup — zolai-training

## Stack
- Python, PyTorch, LoRA/QLoRA training scripts

## Setup
- Create Python env and install training dependencies per repo docs.
- Set HF/Kaggle credentials via env vars when needed.

## Development
- Run training/eval scripts from `scripts/` as documented.

## Validation
- Run small smoke evals; verify dataset paths and config before long runs.

## Notes
- Read `zolai-training/AGENTS.md` before editing.
- Keep secrets in env vars/secret stores; never commit `.env`.
- Use Conventional Commits and verify changes before handoff.

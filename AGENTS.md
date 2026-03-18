# Repository Guidelines

## Project Structure & Module Organization
Top-level Python entry points drive the RESDSQL pipeline: `preprocessing.py`, `schema_item_classifier.py`, `text2sql_data_generator.py`, `text2sql.py`, and `evaluate_text2sql_ckpts.py`. Shared model, dataset, and metric code lives under `utils/`, including Spider evaluators in `utils/spider_metric/`. NatSQL conversion logic is vendored under `NatSQL/`. Reproducible workflows are scripted in `scripts/train/`, `scripts/inference/`, and `scripts/evaluate_robustness/`. Generated artifacts belong in `models/`, `predictions/`, `eval_results/`, and `tensorboard_log/`. The `data/` and `database/` paths are symlinks to an external dataset checkout; treat them as inputs, not source files.

## Build, Test, and Development Commands
Activate the project environment first with `conda activate drsql`. Install dependencies with `pip install -r requirements.txt`, then fetch tokenizer data with `python nltk_downloader.py`. Common workflows:

- `bash scripts/train/text2sql/preprocess.sh`: preprocess Spider data for SQL training.
- `bash scripts/train/text2sql/train_text2sql_schema_item_classifier.sh`: train the schema selector.
- `bash scripts/train/text2sql/generate_text2sql_dataset.sh`: build ranked RESDSQL training/dev sets.
- `bash scripts/train/text2sql/train_text2sql_t5_base.sh`: train and score the T5-base SQL generator.
- `bash scripts/inference/infer_text2sql.sh base spider`: run end-to-end SQL inference on Spider dev.
- `bash scripts/inference/infer_text2natsql.sh base spider`: run the NatSQL variant.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, `snake_case` for functions, variables, files, and long-form `argparse` flags such as `--output_dataset_path`. Keep orchestration scripts in shell, reusable logic in `utils/`, and dataset/model-specific code paths explicit rather than hidden behind magic defaults. Match the repository's direct, comment-light style; add a short comment only when control flow or tensor shaping is not obvious.

## Testing Guidelines
There is no standalone `pytest` suite in this checkout. Treat preprocessing, inference, and evaluator runs as regression tests. Before opening a PR, rerun the relevant pipeline for your change and capture the exact command plus output location, for example `predictions/Spider-dev/...` or `eval_results/...`. If you modify NatSQL integration, also validate the corresponding `text2natsql` script path.

## Commit & Pull Request Guidelines
This workspace does not include `.git`, so commit conventions cannot be verified from local history. Use short, imperative subjects with a clear scope, for example `text2sql: fix Spider dev output path`. PRs should state the dataset split, model family, scripts run, metric impact, and any external data assumptions. Do not commit large checkpoints, generated predictions, or symlink target contents.

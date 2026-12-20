# Local experiment results

Run `python -m scripts.benchmark` to create a run folder with `run.json`, `metrics.csv` and `outputs.csv`.
Run `python -m scripts.compare --a <run> <model> --b <run> <model> --dataset <arxiv|openstax>` to compare two models item by item with a paired bootstrap.
Run `python -m scripts.human_eval <run-folder>` to make a blinded summary rating form, and add `--ratings <completed.csv>` to combine finished ratings into `human_scores.csv`. This tool was not used for the reported results.

Keep `human_key.json` with the coordinator, because it links form rows to model names. Results are not committed.

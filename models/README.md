# Local model checkpoints

- `bart-summary/` and `t5-summary/` are created by `python -m training.train_bart` and `python -m training.train_t5_summary`. Each export includes `study_checkpoint.json`, which the app and benchmark check.
- `bertscore/` is created by `python -m scripts.download_models bertscore` and is used only by the benchmark.

The deployed app can also download `bart-summary/` from the private Hugging Face repo set in `STUDY_BART_REPO`. Model files are not committed. See the project README.

# Fix plan: small fixes before the smoke test

Written on 2026-12-13 from a review of `main` at commit `7d2b3fe` and decisions by Kenneth. Keep every change small: reuse existing code, no new dependencies, no refactoring. One commit for all of it.

## Fixes

1. **Clean the arXiv text** (`scripts/prepare_data.py`). The dataset is pre-tokenized: maths is `@xmath12`, citations are `@xcite`, and punctuation has spaces around it (`word , word ( see fig . 2 )`). Add a small `clean_arxiv(text)` function, applied to `article` and `abstract` before hashing:
   - remove `@xcite` markers with their brackets and separators,
   - replace `@xmath<number>` with `[math]`,
   - remove the space before `, . ; : ? ! ) ]` and `'s`, and after `( [`,
   - collapse repeated spaces, keep paragraph breaks, skip rows that end up empty.

   Add `"cleaning": "clean_arxiv v1"` to the arXiv `manifest.json`. Then re-run the arXiv data preparation with the same settings, since the current files were made before this fix.
2. **Early stopping** (`config/training.yaml`): `patience: 1`. Evaluation runs once per epoch, so patience 3 over 3 epochs never triggers.
3. **BART input length** (`config/training.yaml`): `max_input: 1024` for `bart`, as in the proposal. T5 stays at 512. If the smoke test later goes above 7 GB of VRAM, go back to 768.
4. **Generation length** (`src/models.py`): replace the hardcoded `max_new = 112` with `training_settings.max_target` from `study_checkpoint.json`, falling back to 160.
5. **Fair lengths in the benchmark** (`scripts/benchmark.py`):
   - arXiv, BART and T5: one generation per paper from the first N tokens (truncation, N = trained input length), like training. No chunking.
   - OpenStax, BART and T5: keep chunking and try the second-stage merge by default.
   - Lead-k and TextRank: pick sentences until a word budget (`--budget-words`, default 120) would be passed, at least one sentence, output in source order. The app's `k` sliders stay as they are.
6. **Memory numbers** (`scripts/benchmark.py`): run each model in its own fresh process and report the RSS increase over that process's starting point (`cpu_rss_delta_mib`), so results no longer depend on which model ran first. `cuda_peak_mib` stays as it is.
7. **CPU and GPU numbers** (`scripts/benchmark.py`): `--devices cpu cuda`, default both when CUDA is available, otherwise CPU. ROUGE and BERTScore are computed once, from the first device. CPU timing for BART and T5 uses a seeded sample of `--cpu-limit` items (default 30). `metrics.csv` gets a `device` column.
8. **App** (`study_ui/study.py`): the "Processing time" metric shows the device, for example `Processing time (CPU)`.
9. **README**: update "Changes from the proposal" (arXiv cleaning, BART at 1,024, benchmark protocol, CPU and GPU rows) and the benchmark options.
10. **Tests**: a few short cases for `clean_arxiv` and the word budget. Run `python -m pytest -q`.

## Done when

- Tests pass.
- The prepared arXiv files contain no `@xmath` or `@xcite`.
- A 3-item benchmark run gives every model similar summary lengths and writes GPU and CPU rows for BART.

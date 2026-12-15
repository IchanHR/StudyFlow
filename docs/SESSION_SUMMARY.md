# Session summary (handoff, 2026-12-16)

Read this first in a fresh session, then `CLAUDE.md`, `docs/RESULTS_REPORT.md` and `docs/KNOWN_ISSUES.md`. The 2026-12-15 summary is in git: `git show 0e0f674:docs/SESSION_SUMMARY.md`; the one before it: `git show 6248360:docs/SESSION_SUMMARY.md`.

On 2026-12-16 Claude Code carried out `docs/FAIRNESS_TOGGLE_PLAN.md`: 4a (DistilBART with matched length settings) and 4b (document-type choice in the app).

## Current state

- Branch `main`. Nothing is pushed. The latest commits, newest first:
  - `809892c` 4a: report DistilBART with matched length settings
  - `597a7d9` 4b: choose the summarizer by document type, with an advanced override
  - `7581130` 4a: decode every model with the same length settings
  - `401c326` Docs: deploy guide and the fairness and toggle plan
  - `0e0f674` Docs: rewrite the session summary as a handoff after the retrain
  - `6248360` Report: add the author's own paper to the real-PDF tests
  - `36b165b` App: merge chunk summaries off by default
  - `64035ce` C: benchmark arXiv with chunk-and-merge, rewrite the results report after the retrain
  - `1a0a4ca` B: cut training targets at sentence boundaries, add DistilBART as a third research model
  - `d495a88` A: read PDF tables as rows, split headings, drop reference lists, trim half sentences and [math]
- Tests: `python -m pytest -q` gives **26 passed**.
- Python: plain `python` in a new shell may not be the studyflow env. Use `C:\Kenneth\Code\conda-envs\studyflow\python.exe` (torch with CUDA 12.8; the GPU works).
- App: `.claude/launch.json` has a `studyflow` config (Streamlit on 127.0.0.1:8501). The Summarization page starts with a **Document type** choice: Research paper runs BART, Textbook or lecture notes runs TextRank. Under **Advanced**, "Choose the model myself" shows the old model list and overrides the type. The merge checkbox is off by default. DistilBART shows in the model list only when its local checkpoint exists.
- Decoding: `generate()` passes `min_length=0` and `length_penalty=1.0` for every model. BART and T5 outputs are unchanged (checked on 10 arXiv papers); DistilBART's changed.

### Models (all gitignored)

| Folder | What it is |
|---|---|
| `models/bart-summary` | New fine-tuned BART-base (retrained 2026-12-15, sentence-cut targets, 225 steps). The one to deploy. |
| `models/t5-summary` | New fine-tuned T5-base (225 steps). Research only. |
| `models/distilbart-summary` | Fine-tuned DistilBART (`sshleifer/distilbart-cnn-6-6`, 225 steps). Research, local app only. |
| `models/bertscore` | BERTScore model for the benchmark. |
| `models/old/bart-summary`, `models/old/t5-summary` | The models before the retrain. |

## Main results

1. arXiv ROUGE-1 (single pass): DistilBART 0.390 with matched length settings (0.401 before), BART 0.361, T5 0.334. BART beats Lead-k and T5, with 95% intervals clear of zero. DistilBART still beats BART here (+0.029, [+0.015, +0.045]) but loses with chunk-and-merge (-0.026) and on OpenStax with the merge (-0.065).
2. OpenStax: TextRank is best (ROUGE-1 0.411), ahead of BART with merge (0.374). DistilBART (matched): 0.310 with merge, 0.345 in a single pass (no clear difference from BART's 0.326).
3. The overnight fixes work: no `[math]` in outputs, 1 of 558 outputs ends mid-sentence, and PDF tables read as rows.
4. No model is faithful on real PDFs. BART invents numbers. Merging keeps the research question and drops the results, on both long and short papers.
5. Deployment: BART uses at most 779 MiB of RAM and 4.7 s per arXiv paper on CPU. DistilBART uses about 1,195 MiB and is up to 1.9x slower.

## Open decisions

- **App routing by document type:** built (4b). Research paper uses BART, Textbook or lecture notes uses TextRank, with a manual override. Still to do: a hand test in the app, and the team's agreement on the wording.
- **LLM API question to the lecturer:** sent or still pending. Check with the team before adding any LLM.
- **DistilBART comparison:** settled (4a). Every model now decodes with the same length rules; the report section "DistilBART with matched length settings" has the new numbers. DistilBART is still longer (89 against 71 words on arXiv), so ROUGE still favours it a little in a single pass. BART stays the model to deploy.
- **Human evaluation:** not done. Run `scripts/human_eval.py` on the 30 OpenStax sections with the raters.
- **Hugging Face upload and Streamlit deploy:** not done. Upload the whole `models/bart-summary` folder, including `study_checkpoint.json`, to the private repo, then deploy with `STUDY_BART_REPO` and `HF_TOKEN` as secrets.

## Where things live

- Docs: `docs/RESULTS_REPORT.md` (full results), `docs/AUDIT.md` (the step 0 audit), `docs/KNOWN_ISSUES.md`, `docs/OVERNIGHT_PLAN.md`, `docs/TRIM_PLAN.md`.
- Results (each with `metrics.csv`, `outputs.csv` and `run.json`):
  - `results/final/`: all models on both datasets (arXiv single pass, OpenStax chunk-and-merge).
  - `results/final-single-pass/`: the neural models on OpenStax in a single pass.
  - `results/final-arxiv-merge/`: the neural models on 50 arXiv papers with chunk-and-merge.
  - `results/final-distilbart-matched*/`: DistilBART with matched length settings, the same three settings (4a). `results/check-unchanged/`: BART and T5 on 10 arXiv papers after the change.
  - Older runs: `results/full-default/`, `results/openstax-single-pass/`, `results/20261213T*`.
- Training logs: `training-runs/bart-v2.log`, `t5-v2.log`, `distilbart-v2.log`, `train-v2-summary.log`, `smoke-v2.log`. Older runs: `bart-train.log`, `t5-train.log`.
- Benchmark logs: `training-runs/benchmark-final.log`, `benchmark-final-single-pass.log`, `benchmark-final-arxiv-merge.log`, `bench-v2-summary.log`. Older: `benchmark.log`, `benchmark-full.log`, `benchmark-neural.log`, `benchmark-single-pass.log`. Real-PDF run: `real-pdfs.log`. 4a runs: `matched-summary.log` (step times), `benchmark-check-unchanged.log`, `benchmark-final-distilbart-matched*.log`, `real-pdfs-matched.log`.
- Training work folders (trainer checkpoints) and all smoke-test folders were deleted on 2026-12-15 to free space; the exported models in `models/` are what remains. Resuming a training run is no longer possible; retraining starts from the base model. `training-runs/_xfer/` holds a split copy of the new BART weights (kept for a transfer).
- Helper scripts in `training-runs/overnight/` (gitignored):
  - `leakage.py`, `chunks.py`: audit checks.
  - `extract_check.py` with `old_preprocessing.py`: extraction before and after A (`extract-*.txt`).
  - `peak.py`, `smoke.ps1`, `train.ps1`, `bench.ps1`: run scripts.
  - `analysis.py`: bootstrap, phrasing and CPU tables (`analysis.md`).
  - `tidy_effect.py`: the effect of the tidy-up on old outputs.
  - `real_pdfs.py`, `chunk_check.py`, `faithful_paper.py`: real-PDF tests. Every chunk summary and merge round is in `real-pdfs/*.md`.
  - `notes.md`: working notes from the overnight run.
  - `matched.ps1`, `matched_analysis.py` (output `matched_analysis.md`), `real_pdfs_matched.py`: the 4a runs and tables.
- Test PDFs (gitignored, never commit): `data/real-pdfs/page2.pdf`, `2512.21602v2.pdf`, `2026267929.pdf`.

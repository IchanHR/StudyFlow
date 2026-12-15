# Session summary (handoff, 2026-12-15)

Read this first in a fresh session, then `CLAUDE.md`, `docs/RESULTS_REPORT.md` and `docs/KNOWN_ISSUES.md`. The previous summary (2026-12-13 to 2026-12-14) is in git: `git show 6248360:docs/SESSION_SUMMARY.md`.

## Current state

- Branch `main`. Nothing is pushed. The latest commits, newest first:
  - `6248360` Report: add the author's own paper to the real-PDF tests
  - `36b165b` App: merge chunk summaries off by default
  - `64035ce` C: benchmark arXiv with chunk-and-merge, rewrite the results report after the retrain
  - `1a0a4ca` B: cut training targets at sentence boundaries, add DistilBART as a third research model
  - `d495a88` A: read PDF tables as rows, split headings, drop reference lists, trim half sentences and [math]
- Tests: `python -m pytest -q` gives **24 passed**.
- Python: plain `python` in a new shell may not be the studyflow env. Use `C:\Kenneth\Code\conda-envs\studyflow\python.exe` (torch with CUDA 12.8; the GPU works).
- App: `.claude/launch.json` has a `studyflow` config (Streamlit on 127.0.0.1:8501). The merge checkbox is now off by default. DistilBART shows in the app only when its local checkpoint exists.

### Models (all gitignored)

| Folder | What it is |
|---|---|
| `models/bart-summary` | New fine-tuned BART-base (retrained 2026-12-15, sentence-cut targets, 225 steps). The one to deploy. |
| `models/t5-summary` | New fine-tuned T5-base (225 steps). Research only. |
| `models/distilbart-summary` | Fine-tuned DistilBART (`sshleifer/distilbart-cnn-6-6`, 225 steps). Research, local app only. |
| `models/bertscore` | BERTScore model for the benchmark. |
| `models/old/bart-summary`, `models/old/t5-summary` | The models before the retrain. |

## Main results

1. arXiv ROUGE-1: DistilBART 0.401, BART 0.361, T5 0.334. BART beats Lead-k and T5, with 95% intervals clear of zero.
2. OpenStax: TextRank is best (ROUGE-1 0.411), ahead of BART with merge (0.374). DistilBART: 0.322 with merge, 0.363 in a single pass.
3. The overnight fixes work: no `[math]` in outputs, 1 of 558 outputs ends mid-sentence, and PDF tables read as rows.
4. No model is faithful on real PDFs. BART invents numbers. Merging keeps the research question and drops the results, on both long and short papers.
5. Deployment: BART uses at most 779 MiB of RAM and 4.7 s per arXiv paper on CPU. DistilBART uses about 1,195 MiB and is up to 1.9x slower.

## Open decisions

- **App routing by document type:** for example, TextRank for textbook text and a neural model for papers. Not decided, and nothing is built.
- **LLM API question to the lecturer:** sent or still pending. Check with the team before adding any LLM.
- **DistilBART comparison is unequal:** DistilBART keeps its own `min_length` 56 and `length_penalty` 2.0, so its summaries are longer (95 against 71 words on arXiv). Either rerun with matched length settings or state this in the report next to its scores.
- **Human evaluation:** not done. Run `scripts/human_eval.py` on the 30 OpenStax sections with the raters.
- **Hugging Face upload and Streamlit deploy:** not done. Upload the whole `models/bart-summary` folder, including `study_checkpoint.json`, to the private repo, then deploy with `STUDY_BART_REPO` and `HF_TOKEN` as secrets.

## Where things live

- Docs: `docs/RESULTS_REPORT.md` (full results), `docs/AUDIT.md` (the step 0 audit), `docs/KNOWN_ISSUES.md`, `docs/OVERNIGHT_PLAN.md`, `docs/TRIM_PLAN.md`.
- Results (each with `metrics.csv`, `outputs.csv` and `run.json`):
  - `results/final/`: all models on both datasets (arXiv single pass, OpenStax chunk-and-merge).
  - `results/final-single-pass/`: the neural models on OpenStax in a single pass.
  - `results/final-arxiv-merge/`: the neural models on 50 arXiv papers with chunk-and-merge.
  - Older runs: `results/full-default/`, `results/openstax-single-pass/`, `results/20261213T*`.
- Training logs: `training-runs/bart-v2.log`, `t5-v2.log`, `distilbart-v2.log`, `train-v2-summary.log`, `smoke-v2.log`. Older runs: `bart-train.log`, `t5-train.log`.
- Benchmark logs: `training-runs/benchmark-final.log`, `benchmark-final-single-pass.log`, `benchmark-final-arxiv-merge.log`, `bench-v2-summary.log`. Older: `benchmark.log`, `benchmark-full.log`, `benchmark-neural.log`, `benchmark-single-pass.log`. Real-PDF run: `real-pdfs.log`.
- Training work folders (trainer checkpoints) and all smoke-test folders were deleted on 2026-12-15 to free space; the exported models in `models/` are what remains. Resuming a training run is no longer possible; retraining starts from the base model. `training-runs/_xfer/` holds a split copy of the new BART weights (kept for a transfer).
- Helper scripts in `training-runs/overnight/` (gitignored):
  - `leakage.py`, `chunks.py`: audit checks.
  - `extract_check.py` with `old_preprocessing.py`: extraction before and after A (`extract-*.txt`).
  - `peak.py`, `smoke.ps1`, `train.ps1`, `bench.ps1`: run scripts.
  - `analysis.py`: bootstrap, phrasing and CPU tables (`analysis.md`).
  - `tidy_effect.py`: the effect of the tidy-up on old outputs.
  - `real_pdfs.py`, `chunk_check.py`, `faithful_paper.py`: real-PDF tests. Every chunk summary and merge round is in `real-pdfs/*.md`.
  - `notes.md`: working notes from the overnight run.
- Test PDFs (gitignored, never commit): `data/real-pdfs/page2.pdf`, `2512.21602v2.pdf`, `2026267929.pdf`.

# Overnight plan: better summaries, retrain, final benchmark

Written 2026-12-14. Background: `docs/KNOWN_ISSUES.md` (what went wrong on a real PDF and why) and the review of commits `40ba614` and `f5bada4`. Keep every change small: reuse existing code, no new dependencies, no refactoring.

## Decide before starting

Tick one option per line (edit this file). Claude Code follows what is ticked and does not wait for answers overnight.

- [ ] **Domain adaptation:** also train on OpenStax sections from chapters that are not in the test set (step B3). Recommended if there is at least a week before the deadline. Default if unticked: skip B3.
- [ ] **Smaller app chunks:** BART in the app reads about 512 tokens per chunk instead of 1,024, so later sections are not skipped (2 to 3 times slower on CPU). Default if unticked: keep 1,024.

## A. App fixes (no retrain needed)

1. **PDF tables** (`src/preprocessing.py`, `_pdf()`): stop using `page.get_text(sort=True)`. Sorting by position interleaves table columns. Extract tables with `page.find_tables()` and write each row as `cell | cell | cell` (the PPTX reader already does this), and take the rest of the page with `page.get_text()` without `sort`, leaving out text inside table areas. If `find_tables()` fails on a page, fall back to plain `page.get_text()`.
2. **Headings** (`src/preprocessing.py`): a short line (at most about 12 words) without ending punctuation becomes its own paragraph, so it is not glued to the next sentence ("1. Project topic and problem Bangka Belitung is...").
3. **Merge on by default** (`study_ui/study.py`): `st.checkbox("Merge the chunk summaries into one", value=True)`.
4. **No half sentences** (`src/models.py`, `Generator.generate()`): if the output does not end with `.`, `!` or `?`, cut it after its last complete sentence. Keep the output as it is if it has no complete sentence.
5. **Smaller app chunks** (only if ticked above): the app loads BART with a 512-token chunk limit (`Generator` already has a `limit` parameter; pass it through `load_generator`). The OpenStax benchmark must use the same limit, so record it in `run.json` options.
6. **Tests:** one test that a two-column table in a generated PDF comes out as `cell | cell` rows, one for the heading rule, one for the sentence trim.

Check: extract `fixtures/` or any small PDF with a table, print the text, and confirm the rows read in order.

## B. Data and training fixes (need a retrain)

1. **Training targets end at a sentence boundary** (`training/runner.py`, `seq_features`): when the abstract is longer than `max_target` tokens, keep only its whole sentences that fit (use `sentence_pipeline()` from `src/preprocessing.py`). If even the first sentence does not fit, keep the current token truncation. Record `"target_cut": "sentence"` in the training settings.
2. **OpenStax empty parentheses** (`scripts/prepare_data.py`): remove `\s*\(\s*\)` left by stripped figure links. Re-run `python -m scripts.prepare_data openstax --chapters 6`.
3. **Domain adaptation** (only if ticked above): add a `prepare_data openstax-train` option that builds training sections from chapters 7 and later of the same two books, with the same parser, written to `data/openstax-train/`. Check with `assert_disjoint` that no section ID is in `data/openstax/test.jsonl`. Train BART and T5 on arXiv train plus these sections (validation stays arXiv). Record the extra data in `study_checkpoint.json`.
4. **Same decoding** (`src/models.py`): also pass `early_stopping=True` in `generate()` (BART inherits it from its generation config, T5 does not).
5. **Retrain BART and T5.** The trainer refuses existing folders, so first move `models/bart-summary` and `models/t5-summary` to `models/old/` (move, do not delete) and use fresh work dirs: `--work-dir training-runs\bart-v2` and `training-runs\t5-v2`.

## C. Benchmark and report

1. **Single-pass option** (`scripts/benchmark.py`): `--single-pass` uses the existing `truncate` path for BART and T5 on OpenStax too. The default stays chunk and merge. Record it in `run.json` options.
2. **ROUGE-1 precision and recall** (`src/evaluation.py`): `overlap_scores` also returns `rouge1_p` and `rouge1_r`; add them to `METRICS`.
3. **Final runs**, after training:
   - `python -m scripts.benchmark --output results\final` (all models, both datasets)
   - `python -m scripts.benchmark --summary-models bart t5 --datasets openstax --single-pass --output results\final-single-pass`
4. **Rewrite `docs/RESULTS_REPORT.md`** from those two folders only:
   - old models vs new models (the old benchmark folders stay as they are),
   - 95% paired bootstrap intervals for BART vs Lead-k (arXiv), BART vs T5 (arXiv) and TextRank vs BART (OpenStax),
   - ROUGE-1 precision and recall next to summary length,
   - single-pass vs chunk-and-merge on OpenStax, with what it says about domain shift,
   - the share of OpenStax summaries with research-paper phrasing ("in this paper/article", "we propose/present/discuss"),
   - CPU-run maximum memory and same-item CPU vs GPU timings for deployment; no explanations for timings that were not tested.

## Rules for the overnight run

- Do not stop to ask. If something is unclear, take the most cautious option, write the choice in the report, and continue.
- If a step fails, write the error in the report and continue with the steps that do not depend on it.
- One commit for A, one for B, one for C, no co-author lines. Do not push.
- Tests must pass before each commit.

## Prompt for Claude Code

```
Read docs/OVERNIGHT_PLAN.md and docs/KNOWN_ISSUES.md, then carry out the plan
unattended: sections A, B and C in order, following the ticked decisions at the
top (unticked = default). I am asleep, so do not wait for answers: pick the most
cautious option when unsure, note it in docs/RESULTS_REPORT.md, and keep going.
If a step fails, record the error and continue with whatever does not depend on it.

Keep changes small and in the existing style, no new dependencies. One commit per
section (A, B, C), tests passing before each, no co-author lines, no push. Move
the old models to models/old/ before retraining; never delete them.

When everything is done, finish docs/RESULTS_REPORT.md as described in section C
and add a short "What happened overnight" list at the top: steps done, steps
skipped or failed, total time.
```

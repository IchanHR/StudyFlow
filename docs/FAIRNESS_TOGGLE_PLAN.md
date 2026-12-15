# Plan: fair DistilBART comparison (4a) and document-type toggle (4b)

Written 2026-12-15. One Claude Code session does both. Background: `docs/RESULTS_REPORT.md` (DistilBART findings 1 and 2), `docs/SESSION_SUMMARY.md` (open decisions).
Keep every change small: reuse existing code, no new dependencies, no refactoring. User-facing text in plain language, no em dashes.

## Why one session and this order

The two tasks touch different code (4a: `src/models.py` and the benchmark; 4b: `study_ui/study.py`), but both touch `README.md`, the tests and the docs, and both commit to `main`. Two sessions at once would collide there. The only slow part is 4a's GPU benchmark, so the session overlaps the work instead: change the code for 4a, start its benchmarks in the background, build 4b while they run, then write the report.

## 4a. Fair DistilBART comparison

### The problem

`generate()` passes `generation_config=self.model.generation_config`, so DistilBART keeps its news-era defaults from `models/distilbart-summary/generation_config.json`: `min_length` 56 and `length_penalty` 2.0. BART and T5 set neither, so they decode with the library defaults (0 and 1.0). DistilBART therefore writes longer summaries (95 against 71 words on arXiv), and ROUGE rewards length. The current "DistilBART is best on arXiv" result is not a like-for-like comparison.

### The change

1. In `src/models.py`, `Generator.generate()`: pass `min_length=0` and `length_penalty=1.0` explicitly, next to the other decoding arguments, with a short comment: every model decodes under the same length rules. This applies to all models and to the app.
2. These are the values BART and T5 already use, so their outputs must not change. Prove it (step 4 below) instead of assuming it.
3. Add a test that `generate()` passes `min_length=0` and `length_penalty=1.0` (mock the model, as the existing tests do).
4. Commit: `4a: decode every model with the same length settings`.

### The runs (GPU, in the background, each with a log in `training-runs\`)

Use `C:\Kenneth\Code\conda-envs\studyflow\python.exe`. Run one after another, not in parallel (one GPU):

1. **Proof that BART and T5 are unchanged:**
   `-m scripts.benchmark --summary-models bart t5 --datasets arxiv --limit 10 --devices cuda --output results\check-unchanged`
   Compare each summary with the same paper ID in `results\final\outputs.csv`. They must be identical. If any differs, stop 4a, write down which and why in the report, and continue with 4b.
2. **DistilBART, default runs:**
   `-m scripts.benchmark --summary-models distilbart --output results\final-distilbart-matched`
3. **DistilBART, OpenStax single pass:**
   `-m scripts.benchmark --summary-models distilbart --datasets openstax --single-pass --output results\final-distilbart-matched-single-pass`
4. **DistilBART, arXiv chunk-and-merge, same 50 papers as before:**
   `-m scripts.benchmark --summary-models distilbart --datasets arxiv --chunk-arxiv --limit 50 --cpu-limit 10 --output results\final-distilbart-matched-arxiv-merge`
   Check that the 50 paper IDs match `results\final-arxiv-merge`; if the sample differs, say so.
5. **Real PDFs, DistilBART only:** rerun `training-runs\overnight\real_pdfs.py` (or the smallest variant of it) for DistilBART on `data\real-pdfs\2512.21602v2.pdf` and `2026267929.pdf`, merge on, and count the findings again (lists in `docs/RESULTS_REPORT.md`). Label it as Claude Code's own check.

Expected time: about 1 to 1.5 hours of GPU work in total.

### The report

In `docs/RESULTS_REPORT.md`, add a section **"DistilBART with matched length settings"** and update findings 1 and 2:
- Old DistilBART, matched DistilBART and BART side by side: ROUGE-1/2/L, R1 precision and recall, BERTScore, words, for arXiv single pass, OpenStax chunk-and-merge, OpenStax single pass and arXiv chunk-and-merge.
- 95% paired bootstrap (reuse `training-runs\overnight\analysis.py`): matched DistilBART minus BART, and matched minus old DistilBART, ROUGE-1 and BERTScore, on arXiv and OpenStax.
- The CPU seconds and RAM for matched DistilBART.
- One plain-language verdict: does DistilBART still beat BART once both follow the same length rules, and by how much?
- State that the old DistilBART rows were produced with `min_length` 56 and `length_penalty` 2.0 and are kept for comparison.

Commit: `4a: report DistilBART with matched length settings`.

## 4b. Document-type toggle in the app

### What the user sees (Summarization page)

1. A **Document type** choice at the top, as a horizontal `st.radio`:
   - **Research paper** (default): uses BART-base. Help line: "Trained on research papers. Best for papers with an abstract and sections."
   - **Textbook or lecture notes**: uses TextRank. Help line: "Picks the most important sentences. In our tests it was the most accurate on textbook sections."
2. Under it, a caption naming the model that will run.
3. An expander **"Advanced: choose the model yourself"** with a checkbox; when ticked, the existing model selectbox appears and overrides the document type. This keeps every model available for the demo and the research.
4. Everything else stays: the BART download from Hugging Face, the availability warning, the merge checkbox (still off by default) for neural models, the length slider for TextRank and Lead-k, the 20,000-word limit.
5. If BART is not available in Research paper mode, keep the existing warning and add: "You can switch to Textbook or lecture notes, which uses TextRank."

### Rules

- Reuse `select_available()` and its BART download path; do not duplicate it. If it has to change, keep the change small (for example, let it take an already chosen model key).
- Keep the summaries dictionary in session state keyed by model, as now.
- Tests: Research paper mode selects `bart`, Textbook mode selects `textrank`, the advanced override wins, and the BART-unavailable message mentions TextRank. Follow the style in `tests/test_app.py`.
- `README.md`: one short paragraph on the toggle and why (link the benchmark result).
- Do not open the app in a browser while a GPU benchmark runs if it would load BART on the GPU; set `STUDY_DEVICE=cpu` for any manual check, or wait until the runs finish.

Commit: `4b: choose the summarizer by document type, with an advanced override`.

## Also commit

`docs/DEPLOY_GUIDE.md` and this plan file, in a first small commit: `Docs: deploy guide and the fairness and toggle plan`.

## Rules for the session

- Tests (`python -m pytest -q`) pass before every commit.
- No co-author lines. Do not push (the user pushes).
- Never delete files; old results stay.
- If something is unclear, take the cautious option, write it in the report, and continue.
- At the end, update `docs/SESSION_SUMMARY.md` (state, commits, what changed in the open decisions) and print a short summary: commits, the matched DistilBART verdict, and what the user should test by hand in the app.

## Prompt for Claude Code

```
Read docs/FAIRNESS_TOGGLE_PLAN.md, docs/SESSION_SUMMARY.md and docs/RESULTS_REPORT.md,
then carry out the plan: first commit the two docs, then 4a's code change and test,
start 4a's GPU runs one after another in the background (logs in training-runs\,
check them every few minutes, never in the foreground), build 4b while they run,
and finish 4a's report when the runs are done.

Use C:\Kenneth\Code\conda-envs\studyflow\python.exe. Keep changes small and in the
existing style, no new dependencies, plain language without em dashes in anything
the user sees. Tests pass before each commit, no co-author lines, no push, never
delete files. If unsure, take the cautious option and note it in the report.

At the end, update docs/SESSION_SUMMARY.md and tell me: the commits, whether
DistilBART still beats BART with matched length settings, and what I should
test by hand in the app.
```

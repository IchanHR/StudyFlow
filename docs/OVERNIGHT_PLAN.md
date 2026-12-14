# Overnight plan v2: faithful summaries on real documents

Written 2026-12-14. Replaces `docs/OVERNIGHT_PLAN.md`. Background: `docs/KNOWN_ISSUES.md` and `docs/RESULTS_REPORT.md`.
Keep every change small: reuse existing code, no new dependencies, no refactoring.

## What the numbers say (why this plan)

- On arXiv, BART already beats Lead-k and TextRank (ROUGE-1 0.374 vs 0.329). The model works **in its own domain**.
- On OpenStax, TextRank beats BART. On a real PDF report, BART flips negations, invents facts, repeats words and stops mid-sentence.
- So the problem is not one bug. It is three things stacked:
  1. **Bad input:** PDF tables come out interleaved, and headings get glued to sentences (`sort=True`).
  2. **A model that writes too freely:** bart-base learned summarizing from only 225 steps, so it writes fluent text that is not tied to the source.
  3. **Learned bad habits:** training targets were cut at 160 tokens mid-sentence, so stopping mid-sentence looks normal to the model.
  4. **Long documents collapse in the merge:** on a 15,000-word arXiv paper (`data/real-pdfs/2512.21602v2.pdf`, 22 chunks), chunk 1's summary had the main findings, but merge round 1 (7 chunk summaries into one) dropped them and round 2 copied the first 4 sentences of its input. About half the chunk summaries open like an abstract ("We investigate...", "We present...") because every training pair is "opening of a paper -> abstract", so the model treats each chunk as the start of a paper. Cutting the reference list (22 -> 15 chunks) did not fix it on its own. The benchmark cannot see this: arXiv always runs single pass, and the test texts have no references or appendix.
- The plan fixes them in that order: clean the input (A), retrain a model that copies from the source more (B), then measure whether it worked (C). Point 4 is not fixed tonight, only measured: A6 removes the reference list, and C1 and C3 score the long-document path so the report shows whether it got better.

## Already done in 94271ee (do not redo)

Merge on by default, `early_stopping=True` for both models, OpenStax empty brackets removed, `--single-pass` benchmark option, ROUGE-1 precision and recall.

Note: `docs/KNOWN_ISSUES.md` says the merge checkbox was off "(the default)" during the PDF test. In the code it is on by default (`study_ui/study.py:161`). Fix that sentence, or note that the test ran with it unticked.

## Decide before starting

Tick one option per line. Claude Code follows what is ticked and does not wait for answers overnight.

- [x] **DistilBART as a third model:** fine-tune `sshleifer/distilbart-cnn-6-6` next to bart-base and T5 (step B2). Do **not** replace bart-base. Reason: summarizers trained on news copy more from the source, which may mean fewer invented facts, but swapping the base model in the same retrain as B1 would make it impossible to tell which change helped, and would leave nothing to fall back on if DistilBART is worse. Untick to skip DistilBART.
- [ ] **Domain adaptation:** also train on OpenStax sections from chapters 7 and later (step B3). Recommended only if there are at least 7 days to the deadline and the lecturer accepts the change from "OpenStax test only". Default if unticked: skip B3.
- [ ] **Smaller app chunks (512 tokens).** Recommended: leave unticked. BART already needs about 24 s per textbook section on CPU, and 512-token chunks would make that 50 to 70 s.

## 0. Audit of the NLP pipeline (report only, at most 45 minutes)

Before section A, read `src/`, `training/`, `scripts/` and `study_ui/study.py` and check the NLP core for correctness. Write the findings to `docs/AUDIT.md`, most serious first, each with file and line, what is wrong, and what it would change in the results.

Check at least:
- **Leakage:** no arXiv test or validation paper in the training data, and no OpenStax test section in anything used for training (`assert_disjoint`, manifests, article IDs in `study_checkpoint.json`).
- **Metrics:** ROUGE is called as `score(reference, prediction)` in that order, stemming is on, BERTScore compares the right pairs, and means are taken over the right rows.
- **Tokenization and lengths:** inputs and targets are cut where the config says; `fits()` and training use the same tokenizer and prefix; chunks never exceed the model's input limit.
- **Chunking and merging:** no sentence is lost or duplicated between chunks; merge rounds end.
- **Decoding:** the settings in `generate()` and in each checkpoint's `generation_config.json` (beams, `min_length`, `length_penalty`, `no_repeat_ngram_size`) and which one wins.
- **Data cleaning:** what `clean_arxiv` and the OpenStax parser remove, with one cleaned example each.

Rules for this step:
- Fix a finding tonight **only** if it would make tonight's training or benchmark numbers wrong (for example leakage or a metric bug). Fix it in its own commit (`Audit: ...`) with a test, before section A.
- Everything else (style, structure, possible improvements, anything that needs a rewrite) goes in `docs/AUDIT.md` as a recommendation for the team. Do not change it.
- Do not refactor or rewrite working code. If the audit runs past 45 minutes, write what you have and move on to section A.

## A. Input and output fixes (no retrain)

1. **PDF tables** (`src/preprocessing.py`, `_pdf()`): stop using `page.get_text(sort=True)`. Get tables with `page.find_tables()` and write each row as `cell | cell | cell`, as the PPTX reader does. Take the rest of the page with `page.get_text()` without `sort`, leaving out text inside table areas. If `find_tables()` fails on a page, fall back to plain `page.get_text()`. `_drop_running_margins` must still run on the result.
2. **Headings** (`src/preprocessing.py`, `_clean()`): a line of at most about 12 words without ending punctuation becomes its own paragraph, so "1. Project topic and problem" is not glued to the next sentence.
3. **No half sentences** (`src/models.py`, `Generator.generate()`): if the output does not end with `.`, `!` or `?`, cut it after its last complete sentence. Keep the output unchanged if it has no complete sentence.
4. **Hide `[math]`** (`src/models.py`, `Generator.generate()`): remove `[math]` placeholders from the output text. Comment: `shortcut: hides arXiv math placeholders, drop if summaries need formulas`.
5. **Tests:** a two-column table in a generated PDF comes out as `cell | cell` rows; the heading rule; the sentence trim; the `[math]` removal; the reference-list cut (A6).
6. **Stop at the reference list** (`src/preprocessing.py`, `extract()`): if a line that is only `References` or `Bibliography` (any case, optional number in front) appears in the second half of the document, drop it and everything after it. Add a line to the document warnings saying the reference list was left out. On the 15,000-word paper this cuts 22 chunks to 15 and removes bibliography text from the summaries.

Check: run `extract()` on the one-page project update from `docs/KNOWN_ISSUES.md`, saved as `data/real-pdfs/project-update.pdf` (gitignored). If that file is missing, generate a small PDF with a two-column table and a numbered heading instead, and say so in the report. Then print the text, and confirm that table rows read in order and headings stand alone. Run it on `data/real-pdfs/2512.21602v2.pdf` too: `find_tables()` can detect tables that are not there in two-column papers, and text inside a false table area would be lost. Compare the word count with the old extraction and write both numbers in the report; if more than about 5% of the body text (before the references) is lost, fall back to plain `page.get_text()` for pages where tables were found but no ruling lines exist, and note it.

## B. Training fixes (need a retrain)

1. **Targets end at a sentence boundary** (`training/runner.py`, `seq_features`): when the abstract is longer than `max_target` tokens, keep only its whole sentences that fit (use `sentence_pipeline()` from `src/preprocessing.py`). If even the first sentence does not fit, keep the current token truncation. Record `"target_cut": "sentence"` in the training settings. This applies to both BART and T5.
2. **DistilBART as a third model** (only if ticked). Add it next to `bart`; keep `bart` exactly as it is.
   - `src/models.py` `TASKS`: add `"distilbart": ("distilbart-summary", "sshleifer/distilbart-cnn-6-6", "bart", 1024, ""),`. The architecture stays `"bart"` because DistilBART is a BART model.
   - `src/summarization.py` `MODELS`: add `"distilbart": "DistilBART · academic"`.
   - `config/training.yaml`: add a `distilbart` task with the same settings as `bart`.
   - Training entry point: reuse `training/train_bart.py` with a task option, or add a thin `training/train_distilbart.py` that calls the same runner. Pick whichever needs fewer lines.
   - `scripts/benchmark.py`: accept `distilbart` in `--summary-models` and include it in the default run when its checkpoint exists. Also add it to `NEURAL = {"bart", "t5"}` (line 24): without that, the benchmark loads no model for DistilBART and every DistilBART row fails.
   - `training/runner.py` (line 80): the fp16 fallback checks `task == "bart"`; make it `task in {"bart", "distilbart"}`. (The RTX 5050 supports bf16, so this only matters on other GPUs.)
   - App (`study_ui/study.py`): show DistilBART in the model picker only when its checkpoint exists, so the deployed app still loads one neural model at a time. Tests that list the models get the new entry.
   - `README.md` and `CLAUDE.md`: add DistilBART as an extra research model with a credit row (sshleifer/distilbart-cnn-6-6, Apache 2.0), and a line under "Changes from the proposal": "Added a summarization-pretrained DistilBART (trained on news) as a third model, to test whether it writes more faithful summaries than our fine-tuned bart-base." Do not describe bart-base as trained from scratch: it is a pretrained model that we fine-tuned.
   - Before training, print DistilBART's generation config (`min_length`, `length_penalty`, `num_beams`) into the report, because it carries news-summary defaults that `generate()` does not override.
   - DistilBART has 230M parameters against bart-base's 139M (about 920 MB of fp32 weights against 558 MB), so expect slower training and CPU generation.
3. **Domain adaptation** (only if ticked): add a `prepare_data openstax-train` option that builds training sections from chapters 7 and later of the same two books with the same parser, written to `data/openstax-train/`. Use `assert_disjoint` to check that no section ID is in `data/openstax/test.jsonl`. Train BART and T5 on arXiv train plus these sections (validation stays arXiv). Record the extra data in `study_checkpoint.json`.
4. **Smoke test first:** `python -m training.train_bart --train-limit 8 --validation-limit 4 --max-steps 1 --output models\bart-smoke --work-dir training-runs\bart-smoke`, and the same for DistilBART (if ticked) with its own output and work dir. Write the peak GPU memory into the report. If a full run would not fit in 7 GB, use `--max-input 768` for that model and record that.
5. **Retrain BART, DistilBART (if ticked) and T5.** First move `models/bart-summary` and `models/t5-summary` to `models/old/` (move, never delete). Use fresh work dirs: `training-runs\bart-v2`, `training-runs\distilbart-v2` and `training-runs\t5-v2`. Train in this order: BART, T5, DistilBART, so that if the night runs out, the two models the plan depends on are done. T5 is retrained too, because B1 changes the targets and the comparison must stay fair.
6. **Expect shorter summaries after B1:** many arXiv abstracts are longer than 160 tokens, so sentence-cut targets are shorter than before. Summaries may get shorter and ROUGE recall may drop a little. Say this in the report next to the length column, so a lower recall is not read as a worse model.

## C. Benchmark and report

1. **Final runs**, after training (the commands below include `distilbart`; leave it out only if it was not trained):
   - `python -m scripts.benchmark --output results\final`
   - `python -m scripts.benchmark --summary-models bart t5 distilbart --datasets openstax --single-pass --output results\final-single-pass`
   - **Long-document path on arXiv:** add a `--chunk-arxiv` option to `scripts/benchmark.py` so arXiv runs with chunk-and-merge (`truncate=False`, second stage on) instead of single pass, recorded in `run.json` under `options`. Then `python -m scripts.benchmark --summary-models bart t5 distilbart --datasets arxiv --chunk-arxiv --output results\final-arxiv-merge`. This is the path the app uses for any paper longer than 1,024 tokens. If the run would take more than about 90 minutes, use the first 50 test papers and record that.
2. **Deployment check:** from the CPU rows, write the maximum `cpu_rss_delta_mib` for BART and DistilBART. The old bart-base used 783 MiB. If a value is above about 1,500 MiB, say plainly that it may not fit on Streamlit Cloud. Also give CPU seconds per document against the old bart-base (about 5.6 s per arXiv paper, 24 s per OpenStax section with chunk-and-merge), because Streamlit Cloud has no GPU.
3. **The real-PDF tests again**, with the old and every new model (merge on):
   - `data/real-pdfs/project-update.pdf` (the one-page project update from `docs/KNOWN_ISSUES.md`, gitignored). If it is missing, skip this bullet and write "skipped: project-update.pdf not found" in the report. Otherwise put the old and new summaries side by side, and for each issue in KNOWN_ISSUES (negation, hallucination, repetition, PDF artifacts, half sentence, numbers) write whether it is still there.
   - `data/real-pdfs/2512.21602v2.pdf` (gitignored, do not commit it): same side-by-side table. The paper's main findings, from its abstract, are: TabPFN v2.6 and TabICL rank best on MIMIC-IV-ED; XGBoost leads on eICU; TabNet degrades most under imbalance and costs the most compute; TabResNet beats TabNet but not the tree ensembles; no single model family wins on both datasets. For each summary, count how many of these 5 findings it states correctly, and list any claim that is not in the paper. Also print each chunk summary and the output of every merge round, and note in which round findings are lost. Label these counts in the report as Claude Code's own check, not the team's human evaluation.
4. **Rewrite `docs/RESULTS_REPORT.md`** from the three new folders (`results\final`, `results\final-single-pass`, `results\final-arxiv-merge`) and the real-PDF tests (C3):
   - old (`results/full-default`, `results/openstax-single-pass`) against new, per model and dataset,
   - 95% paired bootstrap intervals for BART vs Lead-k (arXiv), BART vs T5 (arXiv), TextRank vs BART (OpenStax), and DistilBART vs BART (both datasets, if trained),
   - arXiv single pass against arXiv chunk-and-merge (`results/final-arxiv-merge`) per model,
   - ROUGE-1 precision and recall next to summary length,
   - the share of OpenStax summaries with research-paper phrasing ("in this paper/article", "we propose/present/discuss/investigate"), and the same share among the chunk summaries of the 15,000-word paper (C3), where this habit shows up most,
   - training time, validation loss per epoch, and `trained_steps` for each model.

## Rules for the overnight run

- Do not stop to ask. If something is unclear, take the most cautious option, write the choice in the report, and continue.
- If a step fails, write the error in the report and continue with the steps that do not depend on it.
- One commit for A, one for B, one for C (plus an "Audit: ..." commit only if step 0 fixed a bug), no co-author lines. Do not push.
- Tests must pass before each commit.

## Prompt for Claude Code

```
Read docs/OVERNIGHT_PLAN.md, docs/KNOWN_ISSUES.md and docs/RESULTS_REPORT.md, then
carry out the plan unattended: step 0 (audit, report only) and then sections A, B and C in order (DistilBART is trained
as a third model next to bart-base, never instead of it), following the ticked
decisions at the top (unticked = default). I am asleep, so do not wait for answers:
pick the most cautious option when unsure, note it in docs/RESULTS_REPORT.md, and
keep going. If a step fails, record the error and continue with whatever does not
depend on it.

Keep changes small and in the existing style, no new dependencies. One commit per
section (A, B, C), tests passing before each, no co-author lines, no push. Move
the old models to models/old/ before retraining; never delete them.

When everything is done, finish docs/RESULTS_REPORT.md as described in section C
and add a short "What happened overnight" list at the top: steps done, steps
skipped or failed, total time.
```

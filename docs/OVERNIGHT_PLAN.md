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
- The plan fixes them in that order: clean the input (A), retrain a model that copies from the source more (B), then measure whether it worked (C).

## Already done in 94271ee (do not redo)

Merge on by default, `early_stopping=True` for both models, OpenStax empty brackets removed, `--single-pass` benchmark option, ROUGE-1 precision and recall.

Note: `docs/KNOWN_ISSUES.md` says the merge checkbox was off "(the default)" during the PDF test. In the code it is on by default (`study_ui/study.py:161`). Fix that sentence, or note that the test ran with it unticked.

## Decide before starting

Tick one option per line. Claude Code follows what is ticked and does not wait for answers overnight.

- [x] **BART base model:** `sshleifer/distilbart-cnn-6-6` instead of `facebook/bart-base` (step B2). Recommended: it is already a summarizer, and summarizers trained on news copy much more from the source, so there are fewer invented facts and flipped negations. Untick to keep bart-base.
- [ ] **Domain adaptation:** also train on OpenStax sections from chapters 7 and later (step B3). Recommended only if there are at least 7 days to the deadline and the lecturer accepts the change from "OpenStax test only". Default if unticked: skip B3.
- [ ] **Smaller app chunks (512 tokens).** Recommended: leave unticked. BART already needs about 24 s per textbook section on CPU, and 512-token chunks would make that 50 to 70 s.

## A. Input and output fixes (no retrain)

1. **PDF tables** (`src/preprocessing.py`, `_pdf()`): stop using `page.get_text(sort=True)`. Get tables with `page.find_tables()` and write each row as `cell | cell | cell`, as the PPTX reader does. Take the rest of the page with `page.get_text()` without `sort`, leaving out text inside table areas. If `find_tables()` fails on a page, fall back to plain `page.get_text()`. `_drop_running_margins` must still run on the result.
2. **Headings** (`src/preprocessing.py`, `_clean()`): a line of at most about 12 words without ending punctuation becomes its own paragraph, so "1. Project topic and problem" is not glued to the next sentence.
3. **No half sentences** (`src/models.py`, `Generator.generate()`): if the output does not end with `.`, `!` or `?`, cut it after its last complete sentence. Keep the output unchanged if it has no complete sentence.
4. **Hide `[math]`** (`src/models.py`, `Generator.generate()`): remove `[math]` placeholders from the output text. Comment: `shortcut: hides arXiv math placeholders, drop if summaries need formulas`.
5. **Tests:** a two-column table in a generated PDF comes out as `cell | cell` rows; the heading rule; the sentence trim; the `[math]` removal.

Check: run `extract()` on the PDF from `docs/KNOWN_ISSUES.md` (or any small PDF with a table), print the text, and confirm that table rows read in order and headings stand alone.

## B. Training fixes (need a retrain)

1. **Targets end at a sentence boundary** (`training/runner.py`, `seq_features`): when the abstract is longer than `max_target` tokens, keep only its whole sentences that fit (use `sentence_pipeline()` from `src/preprocessing.py`). If even the first sentence does not fit, keep the current token truncation. Record `"target_cut": "sentence"` in the training settings. This applies to both BART and T5.
2. **DistilBART** (only if ticked):
   - `src/models.py:13`: `"bart": ("bart-summary", "sshleifer/distilbart-cnn-6-6", "bart", 1024, ""),`
   - `src/summarization.py:17`: label `"DistilBART · academic"`.
   - `tests/test_app.py:31`: the same new label.
   - `study_ui/study.py:19`: help text says DistilBART instead of BART-base.
   - `README.md` (lines 7, 8, 172) and `CLAUDE.md` (lines 11, 12, 30): new name, credit row (sshleifer/distilbart-cnn-6-6, Apache 2.0), and a line under "Changes from the proposal": "bart-base trained from scratch produced unfaithful summaries on real documents; replaced by a summarization-pretrained DistilBART."
   - Before training, print the base model's generation config (`min_length`, `length_penalty`, `num_beams`) into the report, because it carries news-summary defaults that `generate()` does not override.
3. **Domain adaptation** (only if ticked): add a `prepare_data openstax-train` option that builds training sections from chapters 7 and later of the same two books with the same parser, written to `data/openstax-train/`. Use `assert_disjoint` to check that no section ID is in `data/openstax/test.jsonl`. Train BART and T5 on arXiv train plus these sections (validation stays arXiv). Record the extra data in `study_checkpoint.json`.
4. **Smoke test first:** `python -m training.train_bart --train-limit 8 --validation-limit 4 --max-steps 1 --output models\bart-smoke --work-dir training-runs\bart-smoke`. Write the peak GPU memory into the report. If a full run would not fit in 7 GB, use `--max-input 768` and record that.
5. **Retrain BART and T5.** First move `models/bart-summary` and `models/t5-summary` to `models/old/` (move, never delete). Use fresh work dirs: `--work-dir training-runs\bart-v2` and `training-runs\t5-v2`. T5 is retrained too, because B1 changes the targets and the comparison must stay fair.

## C. Benchmark and report

1. **Final runs**, after training:
   - `python -m scripts.benchmark --output results\final`
   - `python -m scripts.benchmark --summary-models bart t5 --datasets openstax --single-pass --output results\final-single-pass`
2. **Deployment check:** from the CPU rows, write BART's maximum `cpu_rss_delta_mib`. The old bart-base used 783 MiB. If the new value is above about 1,500 MiB, say plainly that it may not fit on Streamlit Cloud.
3. **The real-PDF test again:** run the PDF from `docs/KNOWN_ISSUES.md` through `extract()` and `summarize()` with the new model (merge on). Put the old and new summaries side by side in the report, and for each issue in KNOWN_ISSUES (negation, hallucination, repetition, PDF artifacts, half sentence, numbers) write whether it is still there.
4. **Rewrite `docs/RESULTS_REPORT.md`** from the two new folders:
   - old (`results/full-default`, `results/openstax-single-pass`) against new, per model and dataset,
   - 95% paired bootstrap intervals for BART vs Lead-k (arXiv), BART vs T5 (arXiv) and TextRank vs BART (OpenStax),
   - ROUGE-1 precision and recall next to summary length,
   - the share of OpenStax summaries with research-paper phrasing ("in this paper/article", "we propose/present/discuss"),
   - training time, validation loss per epoch, and `trained_steps` for each model.

## Rules for the overnight run

- Do not stop to ask. If something is unclear, take the most cautious option, write the choice in the report, and continue.
- If a step fails, write the error in the report and continue with the steps that do not depend on it.
- One commit for A, one for B, one for C, no co-author lines. Do not push.
- Tests must pass before each commit.

## Prompt for Claude Code

```
Read docs/OVERNIGHT_PLAN.md, docs/KNOWN_ISSUES.md and docs/RESULTS_REPORT.md, then
carry out the plan unattended: sections A, B and C in order, following the ticked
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

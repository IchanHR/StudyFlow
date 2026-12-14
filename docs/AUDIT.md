# Audit of the NLP pipeline (2026-12-15, before the overnight retrain)

Step 0 of `docs/OVERNIGHT_PLAN.md`. Read `src/`, `training/`, `scripts/` and `study_ui/study.py`, and checked them with small scripts on the real data and checkpoints (`training-runs/overnight/leakage.py`, `training-runs/overnight/chunks.py`).

**Result: no bug found that would make tonight's training or benchmark numbers wrong.** No code was changed in this step, so there is no `Audit:` commit. The findings below are ordered by how much they matter for the results; all are recommendations for the team.

## Findings, most serious first

1. **Most training targets are cut mid-sentence** (`training/runner.py:22-23`). 796 of 1,200 arXiv abstracts are longer than 160 BART tokens (904 of 1,200 for T5), and 844 of the 1,200 BART targets end without `.`, `!` or `?` after the cut. The model therefore learned that a summary may stop mid-sentence. Section B1 of the overnight plan fixes this tonight. Effect on results: the old checkpoints' summaries end in half sentences, and ROUGE recall may drop a little after the fix because targets get shorter.

2. **arXiv text is lowercased and keeps spaced hyphens** (`scripts/prepare_data.py:30-38`, the dataset itself). Example from `train.jsonl`: "the electron - doped infinite - layer compounds (sr[math]ln[math])cuo[math] ...". The `ccdv/arxiv-summarization` dataset is lowercased, so the models learn to read and write lowercase text, while real PDFs are cased. ROUGE and the uncased BERTScore ignore case, so the scores do not show this, but it is part of the domain shift to real documents. Recommendation: mention it in the error analysis; joining " - " back into "-" in `clean_arxiv` would be a small fix for a later data rebuild.

3. **`[math]` is common on both sides.** 1,188 of 1,200 training sources and 725 of 1,200 abstracts contain `[math]`. ROUGE's tokenizer turns `[math]` into the word "math", which matches the same token in the reference. Section A4 removes `[math]` from generated text tonight, so new arXiv ROUGE scores lose these matches. Effect: a small drop in arXiv ROUGE that comes from the output filter, not from the model. The report must say this next to the old-against-new comparison.

4. **"Maximum extra RAM" is measured after each item, not at its peak** (`scripts/benchmark.py:42`). `cpu_rss_delta_mib` is the process RSS after generation minus the RSS at start. A short peak during beam search is not captured, so the deployment memory figures are a lower bound. Recommendation: say "RAM after each document" in the report, or sample peak RSS (`psutil` is already installed) in a later version.

5. **ROUGE-L is computed over the whole text, not per sentence** (`src/evaluation.py:23`). The scorer uses `rougeL`, not `rougeLsum`, which most summarization papers report for multi-sentence summaries. It is computed the same way for every model, so comparisons inside this project are fair, but the numbers are not directly comparable with published arXiv results. Recommendation: add `rougeLsum` with newline-split sentences in a later version and note it in the report.

6. **Decoding settings: the call overrides the checkpoint** (`src/models.py:107-108`). `generate()` passes `num_beams=2`, `no_repeat_ngram_size=3`, `early_stopping=True` and `max_new_tokens` from training (160). Arguments passed to `generate()` win over `generation_config.json`, so BART's saved `num_beams: 4` is not used. Settings not passed fall back to the checkpoint: BART keeps `forced_bos_token_id: 0` and `forced_eos_token_id: 2`; neither BART nor T5 sets `min_length` or `length_penalty`, so both use the library defaults (0 and 1.0). DistilBART (`sshleifer/distilbart-cnn-6-6`) carries news-summary defaults that are not overridden; they are printed into `docs/RESULTS_REPORT.md` before training.

7. **BERTScore truncates at 512 tokens** (`src/evaluation.py:35`). DistilBERT reads at most 512 tokens, so very long references or summaries are scored on their start only. Summaries are short (at most 160 generated tokens or 120 words) and most references fit, so the effect is small.

8. **The app allows up to 20,000 words for BART** (`study_ui/study.py:16`). A 15,000-word paper is accepted and gives about 22 chunks and several merge rounds, which is where the long-document collapse described in the overnight plan happens. Not a bug; worth stating in the app help text later.

## Checks that passed

- **Leakage:** arXiv train, validation and test share no ID, no source text and no abstract (normalised whitespace and case), and no test paper shares its first 300 characters with a training paper. The article IDs in both checkpoints' `study_checkpoint.json` (1,350 = 1,200 + 150) do not overlap the 150 test papers, and the recorded train file hash matches `data/arxiv/train.jsonl`. `assert_disjoint` runs in `prepare_arxiv` and again in `training/runner.py:67`, and `checked_manifest` (`scripts/benchmark.py:48`) refuses a model trained on a test paper. OpenStax is used only for testing: 54 sections with unique IDs, none of them in arXiv train or validation.
- **ROUGE:** called as `score(reference, prediction)` (`src/evaluation.py:27`), the order `rouge_score` expects, with `use_stemmer=True`. F-measure, plus ROUGE-1 precision and recall.
- **BERTScore:** predictions and references are passed as aligned lists of the same scored rows (`scripts/benchmark.py:76`); unscored CPU timing rows are left out.
- **Means:** `aggregate_outputs` groups by task, dataset, model and device, and averages each field only over rows that have it, so GPU (scored) and CPU (timing) rows are kept apart.
- **Tokenization and lengths:** `fits()` and training use the same tokenizer, the same prefix ("summarize: " for T5, none for BART) and the same special tokens; truncating at inference gives exactly the token IDs used in training. Limits: BART 1,024, T5 512, both taken from the checkpoint's `max_input`.
- **Chunking:** over all 54 OpenStax sections and 20 arXiv test papers, no chunk is over the limit (325 BART chunks, 723 T5 chunks), and the chunks together hold every non-space character of the source exactly once.
- **Merge rounds end:** each round either reduces the number of parts or stops (`src/summarization.py:150`).

## Data cleaning

- `clean_arxiv` (`scripts/prepare_data.py:30`) removes `@xcite` citation markers (with their brackets), turns `@xmath12` into `[math]`, removes spaces before punctuation and inside brackets, and collapses blank lines. No `@x` marker is left in the training data. It does not restore case or join spaced hyphens (finding 2).
- The OpenStax parser (`scripts/prepare_data.py:83-120`) keeps titles, paragraphs and list items; it drops exercises, figures, media, tables, glossaries, review and critical-thinking questions, reference lists and the section summary (which becomes the reference). Empty brackets left by figure links are removed. Example (`biology-2e/m66434`, "Water"): source starts "Why do scientists spend time looking for water on other planets? Why is water so important? ..."; reference starts "Water has many properties that are critical to maintaining life. It is a polar molecule ...".

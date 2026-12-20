# StudyFlow: results

This document describes how the summarizers were trained and evaluated, what the results are, and what they mean for the app. All scores come from the benchmark runs in `results/` (not committed) and can be reproduced with the commands in the README.

## 1. Summary

We compared two extractive baselines (Lead-k, TextRank) with three fine-tuned neural models (BART-base, T5-base, DistilBART) on arXiv papers and OpenStax textbook sections.

- **The comparison is fair.** Every neural model decodes with the same length settings. Before we matched them, DistilBART's ROUGE-1 on arXiv was 0.401. With matched settings it is 0.390.
- **Domain shift matters.** The fine-tuned models were trained on arXiv papers only. On arXiv, BART beats Lead-k and T5. On textbook sections, the simple TextRank baseline beats every neural model.
- **ROUGE does not measure faithfulness.** Merging chunk summaries raises BART's ROUGE-1 on long papers by 0.066, yet on real papers the merge drops the main findings and keeps the opening.

Because of this, the app uses BART for research papers and TextRank for textbooks and lecture notes. By default it shows one summary per chunk, with its source pages, instead of one merged summary.

## 2. Data

| Dataset | Use | Size | Notes |
|---|---|---|---|
| arXiv (`ccdv/arxiv-summarization`, pinned revision, seed 42) | train / validation / test | 1,200 / 150 / 150 papers | Target: the paper's abstract. The dataset itself lowercases all text. |
| OpenStax *Biology 2e* and *Psychology 2e* (CC BY 4.0) | test only | 54 sections (25 + 29) | Target: the publisher's section summary. The text keeps its capitals. |

**Leakage check.** We compared the test split with the train and validation splits on paper ids, hashes of the article and the abstract, and the first 300 characters of each. No overlap was found. The benchmark also refuses a model whose training ids overlap the arXiv test set. No OpenStax text is used for training.

## 3. Models and training

| Model | Type | Input | Notes |
|---|---|---|---|
| Lead-k | extractive | whole document | first sentences until a 120-word budget is reached |
| TextRank | extractive | whole document | TF-IDF sentence graph and PageRank, same 120-word budget |
| BART-base | fine-tuned | 1,024 tokens | 139M parameters, the deployed model |
| T5-base | fine-tuned | 512 tokens | input prefix `summarize: ` |
| DistilBART (`sshleifer/distilbart-cnn-6-6`) | fine-tuned | 1,024 tokens | 230M parameters, already trained on news summaries |

All three neural models use the same training settings (`config/training.yaml`):
- 3 epochs, batch size 1 with 16 accumulation steps (225 optimizer steps), seed 42;
- Adafactor, learning rate 3e-5 for BART and DistilBART and 1e-4 for T5;
- targets of at most 160 tokens, cut at the last whole sentence that fits;
- the checkpoint with the lowest validation loss is kept (early stopping, patience 1).

All neural models decode with the same settings: 2 beams, `no_repeat_ngram_size` 3, `min_length` 0, `length_penalty` 1.0, at most 160 new tokens, no sampling. After generation, `[math]` placeholders and an unfinished last sentence are removed.

## 4. Evaluation method

- **ROUGE-1, ROUGE-2, ROUGE-L**: `rouge_score` with stemming and its default tokenizer (lowercase, letters and digits). ROUGE-L is computed over the whole text, not per sentence (it is not ROUGE-Lsum), so it is not directly comparable with published ROUGE-Lsum numbers.
- **BERTScore F1**: local `distilbert-base-uncased`, 5 layers, no idf weighting, no baseline rescaling, the same settings for every run.
- **Paired bootstrap**: for two models, the difference A minus B is paired by item, resampled 10,000 times (seed 42), and the 95% interval is the 2.5th to 97.5th percentile. "A better" means the whole interval is above zero. Reproduce any interval with:

  ```powershell
  python -m scripts.compare --a results\final bart --b results\final lead --dataset arxiv
  ```

- **Three reading modes** for the neural models:
  - *Single pass*: the document is cut to the model's first 1,024 or 512 tokens and summarized once, as in training.
  - *Chunk-and-merge*: the document is split into chunks that fit, each chunk is summarized, and the chunk summaries are summarized again in rounds until one is left.
  - *Per-chunk*: the same chunk summaries with no merge. This is the app's default.

The default benchmark uses single pass on arXiv and chunk-and-merge on OpenStax. Scores for the neural models come from the GPU run. All scores are means over the test items.

## 5. Results

### ROUGE-1

| Model | arXiv, single pass (150) | arXiv, chunk-and-merge (50) | OpenStax, chunk-and-merge (54) | OpenStax, single pass (54) |
|---|---|---|---|---|
| Lead-k | 0.329 | | 0.357 | |
| TextRank | 0.279 | | **0.411** | |
| BART-base | 0.361 | **0.416** | 0.374 | 0.326 |
| T5-base | 0.334 | 0.332 | 0.260 | 0.271 |
| DistilBART | **0.390** | 0.390 | 0.310 | **0.345** |

The arXiv chunk-and-merge run uses a seeded random sample of 50 test papers. On the same 50 papers in a single pass, BART scores 0.350.

### All metrics, default settings

Read from `metrics.csv` of the `final` run (DistilBART from the run with matched settings). Words is the mean summary length, from `outputs.csv`.

| Dataset | Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Words |
|---|---|---|---|---|---|---|
| arXiv, single pass | Lead-k | 0.329 | 0.080 | 0.176 | 0.774 | 105 |
| | TextRank | 0.279 | 0.063 | 0.163 | 0.749 | 101 |
| | BART-base | 0.361 | 0.123 | 0.211 | 0.803 | 71 |
| | T5-base | 0.334 | 0.105 | 0.202 | 0.795 | 67 |
| | DistilBART | 0.390 | 0.129 | 0.219 | 0.802 | 89 |
| OpenStax, chunk-and-merge | Lead-k | 0.357 | 0.084 | 0.177 | 0.783 | 110 |
| | TextRank | 0.411 | 0.135 | 0.228 | 0.813 | 105 |
| | BART-base | 0.374 | 0.094 | 0.195 | 0.793 | 112 |
| | T5-base | 0.260 | 0.061 | 0.161 | 0.771 | 54 |
| | DistilBART | 0.310 | 0.074 | 0.181 | 0.783 | 61 |

### Paired differences (ROUGE-1, 95% interval)

| Setting | A - B | Difference | 95% interval | Reading |
|---|---|---|---|---|
| arXiv, single pass | BART - Lead-k | +0.032 | [+0.015, +0.049] | BART better |
| arXiv, single pass | BART - T5 | +0.027 | [+0.012, +0.041] | BART better |
| OpenStax, chunk-and-merge | TextRank - BART | +0.037 | [+0.015, +0.058] | TextRank better |
| arXiv, single pass | DistilBART - BART | +0.029 | [+0.015, +0.044] | DistilBART better |
| arXiv, chunk-and-merge (50) | DistilBART - BART | -0.026 | [-0.046, -0.007] | BART better |
| OpenStax, chunk-and-merge | DistilBART - BART | -0.065 | [-0.091, -0.038] | BART better |
| OpenStax, single pass | DistilBART - BART | +0.019 | [-0.011, +0.049] | no clear difference |
| arXiv (50), BART | chunk-and-merge - single pass | +0.066 | [+0.041, +0.092] | merge better |

DistilBART rows use matched length settings. Before matching, DistilBART minus BART on arXiv was +0.040 [+0.026, +0.055]. The BART - T5 row was computed with `scripts/compare.py` on the `final` run.

**BERTScore.** On arXiv in a single pass, DistilBART and BART are the same (0.802 against 0.803; difference 0.000 [-0.004, +0.003]). DistilBART's ROUGE-1 lead comes with longer summaries (89 against 71 words, 95 before matching), and ROUGE rewards the extra recall.

## 6. What the checks changed

- **Fairness.** DistilBART first decoded with its own news settings (`min_length` 56, `length_penalty` 2.0). With the same settings as the other models, its arXiv ROUGE-1 fell from 0.401 to 0.390. It still leads BART in a single pass, but loses to BART with chunk-and-merge, the path used for long documents. BART and T5 outputs did not change when the settings were matched (checked on 10 papers per model, all identical).
- **Domain shift.** On OpenStax, TextRank beats BART by 0.037 ROUGE-1 and on BERTScore. The models learned to write arXiv abstracts, and textbook sections are a different kind of text. So the app uses TextRank for textbooks and lecture notes.
- **Faithfulness.** Merging chunk summaries raises BART's ROUGE-1 by 0.066 on long arXiv papers, mostly because the merged summaries are longer. On real papers the merge drops the results (section 7). So the app shows per-chunk summaries by default, and merging is an option.
- **Input and output fixes.** Before the fixes, 15 of 150 BART outputs and 48 of 150 T5 outputs on arXiv ended mid-sentence. After them, 1 of 612 neural outputs in the final run did. `[math]` placeholders appeared in 64 of 150 BART outputs before, and in none after. PDF tables are now read row by row, headings stand on their own line, and the reference list is dropped.

## 7. Real-paper error analysis

The team checked three real documents with the help of an AI assistant. These are not independent ratings, and three documents are too few to generalize from. They show what the scores miss.

- **A long arXiv paper** (28 pages, about 15,000 words, 10,619 after the reference list is cut). BART read it in 15 chunks with 2 merge rounds. The final summary contained 0 of the paper's 5 main findings. Some chunk summaries had correct findings (DistilBART, for example, stated two of them correctly in one chunk), but every merge dropped them and kept the paper's opening.
- **A published conference paper by a team member** (4,290 words after the reference cut, 7 chunks, 1 merge round). The final summary contained 0 of 5 findings and stated only the research question. One chunk summary reversed the conclusion, claiming that the method clearly improved accuracy.
- **A one-page project document with two tables.** BART invented two percentages, and it copied the page header into the summary.

Taken together, per-chunk summaries keep more of a paper's content than the merged summary, and invented facts remain. Readers should check summaries against the linked sources.

## 8. Deployment

The app runs on Streamlit Community Cloud on CPU only, with about 1 to 2.7 GB of memory, so it loads one neural model: BART-base.

| Model | Extra RAM after each document (CPU) | CPU time |
|---|---|---|
| BART-base | at most 779 MiB | 4.7 s per arXiv paper in a single pass; about 60 s per full paper with chunk-and-merge (10-paper sample) |
| DistilBART | about 1.2 GB | up to 1.8x slower than BART |
| T5-base | about 1.1 GB | about 161 s per full paper with chunk-and-merge |

The times above were measured on a laptop CPU. The memory figure is the growth in process memory after each document, not the true peak during generation. On Streamlit Cloud, a 4,290-word paper took about 170 s (measured once on the live app). The app downloads BART from a private Hugging Face repo, pinned to the exact checkpoint that was benchmarked.

## 9. Human evaluation

In progress. The planned protocol: 30 OpenStax sections, BART and TextRank, blinded, at least two raters per summary. Raters count invented numbers, invented claims and reversed results, and agreement is reported with Cohen's kappa. Results will be added here.

## 10. Limitations

- The app's default (per-chunk summaries with no merge) has no benchmark score. The benchmark scores single pass and chunk-and-merge only.
- The training run is small: 1,200 papers and 225 optimizer steps per model.
- The arXiv training data is lowercase, while textbooks and real uploads have capitals. ROUGE and uncased BERTScore hide this difference.
- Our ROUGE-L is computed over the whole text and is not comparable with published ROUGE-Lsum scores.
- The real-paper checks cover three documents and were not done by independent raters.

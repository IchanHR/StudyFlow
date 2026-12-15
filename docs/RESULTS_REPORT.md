# StudyFlow: training and benchmark report

Updated 2026-12-15 after the overnight run of `docs/OVERNIGHT_PLAN.md` (step 0 and sections A, B, C), done by Claude Code unattended. It replaces the 2026-12-14 report; the old numbers are kept below as "old" for comparison.

Updated 2026-12-16 with "DistilBART with matched length settings" (plan `docs/FAIRNESS_TOGGLE_PLAN.md`, 4a). Findings 1 and 2 now use those runs.

## What happened overnight

Run from 01:19 to 05:25 (+07:00), about 4 h 6 min in total.

Done:
- **Step 0, audit** (01:19 to 01:40): `docs/AUDIT.md`. No bug found that would make tonight's numbers wrong, so there is no `Audit:` commit; the audit file went into commit A.
- **A, input and output fixes**: commit `d495a88`. PDF tables read as `cell | cell` rows, headings on their own line, the reference list dropped, half sentences and `[math]` removed from generated text. Tests: 23 passed.
- **B, training fixes**: commit `1a0a4ca`. Training targets cut at a sentence boundary; DistilBART added as a third model next to BART-base. Tests: 24 passed. Smoke tests passed for BART and DistilBART.
- **B5, retraining** (01:30 to 01:54): BART-base, T5-base and DistilBART, all 225 optimizer steps (3 epochs). The old models are in `models/old/`.
- **C1, benchmarks**: `results/final` (01:56 to 03:14), `results/final-single-pass` (03:14 to 03:26) and `results/final-arxiv-merge` (03:35 to 05:22). Nothing was skipped in any of them.
- **C3, real-PDF tests** (03:31 to 03:35): both PDFs with the old and new models.
- **C, report and commit**: this file and the C commit.

Skipped or changed:
- **arXiv chunk-and-merge run reduced**: a full run (150 papers) would have taken about 3 hours, over the plan's 90-minute limit. I stopped it after 5 minutes (it had written nothing) and reran it on 50 papers with CPU timing on 10. Details are under "Choices made overnight".
- **Domain adaptation (B3) and 512-token app chunks**: skipped, because these options were not ticked in the plan.

Failed and fixed during the run:
- The first DistilBART generation test crashed in beam search (`TypeError`, `length_penalty` was `None`). Fixed in commit B; see "Choices made overnight".

## Choices made overnight

Where the plan was unclear I took the most cautious option and wrote it down here.

1. **Python environment.** Plain `python` in the shell was not the studyflow env (it could not import `pymupdf`), so everything ran with `C:\Kenneth\Code\conda-envs\studyflow\python.exe`.
2. **The KNOWN_ISSUES PDF** is `data/real-pdfs/page2.pdf` (one page, two tables). Like the long paper, it is gitignored and was not committed.
3. **Heading rule (A2) has extra checks.** A short line (at most 12 words, no ending punctuation) becomes a heading only if:
   - it starts with a capital letter or a digit,
   - the line before ends a sentence or is blank,
   - the line after starts with a capital letter or a digit.

   Without these checks, every wrapped line of a two-column paper (8 to 12 words) would become its own paragraph. A line that ends in `:`, `;` or `,` also counts as ending with punctuation.
4. **Sentence trim (A3)** uses the spaCy sentencizer, so "3.5" and "e.g." are not taken as sentence ends. It ignores closing quotes and brackets when it checks the last character. `[math]` is removed first (A4).
5. **Reference cut (A6)** happens at the first "References" or "Bibliography" heading in the second half of the text, counted in characters. It applies to PDF, PPTX and TXT uploads.
6. **DistilBART fix.** DistilBART's `config.json` stores empty (null) decoding values, and transformers rebuilt the generation settings from it, so beam search crashed. `generate()` now passes the checkpoint's own `generation_config`. BART and T5 already used that config, so their decoding did not change; I checked this by generating with the old BART and T5.
7. **No `--max-input 768`.** Peak GPU memory in the smoke tests was 1,480 MiB for BART and 2,305 MiB for DistilBART, far below 7 GB.
8. **arXiv chunk-and-merge run: 50 papers.** The benchmark has no "first N papers" option, so I used its existing `--limit 50`, a seeded random sample (seed 42). CPU timing used `--cpu-limit 10` instead of 30. The run took 1 h 47 min. The bootstrap rows for this run compare the same 50 papers.
9. **Old models in the real-PDF test** ran with the new extraction and output tidy-up, so the differences come from the model. One extra run, old BART with the old extraction and no tidy-up on page2.pdf, reproduces the KNOWN_ISSUES result.
10. **KNOWN_ISSUES fix.** It said the merge box was off "(the default)". The code default was on, so the sentence now says the test ran with the box unticked. Since 2026-12-15 the app default is off: in a test on a research paper, merging dropped the conclusion chunk.
11. **Smoke models** were exported to `models/bart-smoke-v2` and `models/distilbart-smoke-v2`, then moved to `models/old/` with the old BART and T5. Nothing was deleted.

## Where things stand

- Code: `main`, commits A (`d495a88`), B (`1a0a4ca`) and C, not pushed. Tests: 24 passed.
- Environment: conda env `studyflow` (Python 3.11, torch 2.11 cu128), RTX 5050 Laptop GPU, 8 GB.
- Trained: BART-base, T5-base and DistilBART on arXiv with sentence-cut targets, in `models/bart-summary`, `models/t5-summary` and `models/distilbart-summary`. The old BART and T5 are in `models/old/`.
- Not done yet:
  - human evaluation,
  - the Hugging Face upload of the new BART,
  - the Streamlit Cloud deploy,
  - a manual test of the app with the new models.

## What changed tonight

- **Extraction (A):**
  - PDF tables are written as `cell | cell` rows where they appear on the page.
  - The rest of the page is read in stream order, no longer sorted by position (the sorting interleaved table columns).
  - Short headings stand on their own.
  - The reference list is dropped, with a warning in the app.
- **Generated text (A):** `[math]` is removed, and a trailing half sentence is cut after the last complete sentence.
- **Training targets (B1):**
  - Abstracts longer than 160 tokens are cut at the last whole sentence that fits. The mean target drops from 145 to 130 tokens for BART and from 149 to 130 for T5.
  - No abstract needed the token-cut fallback.
  - The setting is recorded as `"target_cut": "sentence"` in each `study_checkpoint.json`.
- **DistilBART (B2):** `sshleifer/distilbart-cnn-6-6`, a BART model already trained to summarize news, fine-tuned with the same settings as BART-base.
  - Decoding settings from its config: `min_length` 56, `max_length` 142, `length_penalty` 2.0, `num_beams` 4, `no_repeat_ngram_size` 3.
  - `generate()` overrides `num_beams` (2), `no_repeat_ngram_size` (3), `early_stopping` and the length (160 new tokens).
  - `min_length` 56 and `length_penalty` 2.0 stay in effect, which pushes DistilBART towards longer summaries than BART-base.
- **Benchmark:** new `--chunk-arxiv` option. arXiv papers are then summarized chunk by chunk with a merge, the path the app uses for long papers. The option is recorded in `run.json` under `options`.

## Data

| Dataset | Use | Size | Notes |
|---|---|---|---|
| arXiv (`ccdv/arxiv-summarization`, pinned revision) | train / validation / test | 1,200 / 150 / 150 papers | cleaned; test papers average 5,140 words; no leakage (see `docs/AUDIT.md`) |
| OpenStax Biology 2e and Psychology 2e (CC BY 4.0) | test only | 54 sections from 12 chapters | unchanged since 94271ee |

## Training

The settings are unchanged except for the targets:
- 3 epochs,
- batch size 1 with 16 accumulation steps (225 optimizer steps),
- Adafactor (learning rate 3e-5 for BART and DistilBART, 1e-4 for T5),
- bf16 and gradient checkpointing,
- targets of 160 tokens, now cut at a sentence boundary,
- seed 42.

| Model | Input tokens | Time | Validation loss by epoch | Train loss | trained_steps |
|---|---|---|---|---|---|
| BART-base (new) | 1,024 | 5.2 min | 3.034, 2.986, 2.952 | 3.312 | 225 |
| T5-base (new) | 512 | 9.8 min | 2.797, 2.762, 2.755 | 2.953 | 225 |
| DistilBART (new) | 1,024 | 6.7 min | 3.073, 2.993, 2.975 | 3.050 | 225 |
| BART-base (old) | 1,024 | 48 min | 3.10, 3.03, 3.00 | 3.37 | 225 |
| T5-base (old) | 512 | 59 min | 2.87, 2.83, 2.82 | 3.10 | 225 |

Notes:
- **Loss comparisons.** New and old losses cannot be compared directly, because the targets changed. BART and T5 losses cannot be compared with each other either, because they split text into tokens differently.
- **Training time.** Training was 6 to 9 times faster than the old runs, with the same steps, data and machine. I did not investigate why. All three runs completed every step and saved the best checkpoint by validation loss.
- **Peak GPU memory** in the one-step smoke tests: BART 1,480 MiB, DistilBART 2,305 MiB.

## Benchmark runs

- `results/final/`: all five models on both datasets, default settings (arXiv single pass, OpenStax chunk-and-merge). Log: `training-runs/benchmark-final.log`.
- `results/final-single-pass/`: `--summary-models bart t5 distilbart --datasets openstax --single-pass`. Log: `training-runs/benchmark-final-single-pass.log`.
- `results/final-arxiv-merge/`: `--summary-models bart t5 distilbart --datasets arxiv --chunk-arxiv --limit 50 --cpu-limit 10`. Log: `training-runs/benchmark-final-arxiv-merge.log`.
- Old runs, for comparison: `results/full-default/` and `results/openstax-single-pass/`.

Scores are means over the whole test set, from the GPU run for the neural models. R1 P and R1 R are ROUGE-1 precision and recall; Words is the mean summary length.

### arXiv (150 papers, single pass)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words |
|---|---|---|---|---|---|---|---|
| Lead-k | 0.329 | 0.080 | 0.176 | 0.397 | 0.299 | 0.774 | 105 |
| TextRank | 0.279 | 0.063 | 0.163 | 0.351 | 0.254 | 0.749 | 101 |
| BART (new) | 0.361 | 0.123 | 0.211 | **0.567** | 0.286 | **0.803** | 71 |
| T5 (new) | 0.334 | 0.105 | 0.202 | 0.534 | 0.257 | 0.795 | 67 |
| **DistilBART (new)** | **0.401** | **0.132** | **0.222** | 0.512 | **0.354** | **0.803** | 95 |
| BART (old) | 0.374 | 0.128 | 0.212 | 0.543 | 0.315 | 0.805 | 82 |
| T5 (old) | 0.373 | 0.112 | 0.212 | 0.496 | 0.319 | 0.800 | 89 |

### OpenStax (54 sections)

| Model | Mode | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words |
|---|---|---|---|---|---|---|---|---|
| Lead-k | | 0.357 | 0.084 | 0.177 | 0.397 | 0.357 | 0.783 | 110 |
| **TextRank** | | **0.411** | **0.135** | **0.228** | 0.478 | **0.407** | **0.813** | 105 |
| BART (new) | chunk-and-merge | 0.374 | 0.094 | 0.195 | 0.419 | 0.374 | 0.793 | 112 |
| BART (new) | single pass | 0.326 | 0.082 | 0.182 | 0.495 | 0.275 | 0.789 | 70 |
| T5 (new) | chunk-and-merge | 0.260 | 0.061 | 0.161 | 0.475 | 0.193 | 0.771 | 54 |
| T5 (new) | single pass | 0.271 | 0.081 | 0.171 | **0.533** | 0.200 | 0.782 | 47 |
| DistilBART (new) | chunk-and-merge | 0.322 | 0.078 | 0.185 | 0.478 | 0.266 | 0.785 | 66 |
| DistilBART (new) | single pass | 0.363 | 0.099 | 0.201 | 0.467 | 0.330 | 0.794 | 88 |
| BART (old) | chunk-and-merge | 0.369 | 0.092 | 0.192 | 0.400 | 0.382 | 0.790 | 121 |
| BART (old) | single pass | 0.325 | 0.087 | 0.184 | 0.498 | 0.274 | 0.787 | 71 |
| T5 (old) | chunk-and-merge | 0.269 | 0.068 | 0.167 | 0.464 | 0.207 | 0.773 | 56 |
| T5 (old) | single pass | 0.282 | 0.077 | 0.178 | 0.509 | 0.211 | 0.780 | 51 |

Merged summaries with chunk-and-merge: BART 48 of 54, DistilBART 48 of 54, T5 54 of 54.

### arXiv: single pass against chunk-and-merge (the same 50 papers)

| Model | Mode | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words | GPU s/paper |
|---|---|---|---|---|---|---|---|---|---|
| BART | single pass | 0.350 | | | | | 0.801 | 66 | |
| BART | chunk-and-merge | **0.416** | 0.145 | 0.229 | 0.499 | 0.374 | 0.805 | 110 | 9.3 |
| DistilBART | single pass | 0.407 | | | | | 0.802 | 95 | |
| DistilBART | chunk-and-merge | 0.387 | 0.120 | 0.219 | 0.520 | 0.322 | 0.800 | 90 | 8.9 |
| T5 | single pass | 0.337 | | | | | 0.795 | 66 | |
| T5 | chunk-and-merge | 0.332 | 0.114 | 0.199 | 0.561 | 0.250 | 0.797 | 63 | 37.6 |

The single-pass rows are the `results/final` outputs for the same 50 paper IDs. Only ROUGE-1, BERTScore and length were recomputed for them. In the chunk-and-merge run, 49 of 50 papers were merged for BART and DistilBART, and 50 of 50 for T5.

### Paired bootstrap, 95% intervals

The difference is A minus B, paired by item, with 10,000 resamples (`training-runs/overnight/analysis.py`). "A better" means the whole interval is above zero.

| Dataset | A - B | Metric | Mean difference | 95% interval | Reading |
|---|---|---|---|---|---|
| arXiv | BART - Lead-k | ROUGE-1 | +0.032 | [+0.015, +0.049] | BART better |
| arXiv | BART - Lead-k | BERTScore | +0.029 | [+0.024, +0.034] | BART better |
| arXiv | BART - T5 | ROUGE-1 | +0.027 | [+0.012, +0.041] | BART better |
| arXiv | BART - T5 | BERTScore | +0.008 | [+0.004, +0.011] | BART better |
| OpenStax | TextRank - BART | ROUGE-1 | +0.037 | [+0.015, +0.058] | TextRank better |
| OpenStax | TextRank - BART | BERTScore | +0.020 | [+0.013, +0.026] | TextRank better |
| arXiv | DistilBART - BART | ROUGE-1 | +0.040 | [+0.026, +0.055] | DistilBART better |
| arXiv | DistilBART - BART | BERTScore | +0.000 | [-0.003, +0.004] | no clear difference |
| OpenStax | DistilBART - BART | ROUGE-1 | -0.053 | [-0.079, -0.025] | BART better |
| OpenStax | DistilBART - BART | BERTScore | -0.009 | [-0.017, +0.000] | no clear difference |
| arXiv | BART new - BART old | ROUGE-1 | -0.013 | [-0.024, -0.002] | old better |
| arXiv | BART new - BART old | BERTScore | -0.002 | [-0.004, +0.001] | no clear difference |
| OpenStax | BART new - BART old | ROUGE-1 | +0.006 | [-0.008, +0.020] | no clear difference |
| arXiv | T5 new - T5 old | ROUGE-1 | -0.039 | [-0.047, -0.031] | old better |
| arXiv | T5 new - T5 old | BERTScore | -0.005 | [-0.007, -0.003] | old better |
| OpenStax | T5 new - T5 old | ROUGE-1 | -0.009 | [-0.031, +0.015] | no clear difference |
| arXiv (50) | BART merge - BART single pass | ROUGE-1 | +0.066 | [+0.041, +0.092] | merge better |
| arXiv (50) | DistilBART merge - single pass | ROUGE-1 | -0.020 | [-0.041, +0.001] | no clear difference |
| arXiv (50) | T5 merge - single pass | ROUGE-1 | -0.005 | [-0.031, +0.020] | no clear difference |

The OpenStax rows use the chunk-and-merge outputs (`results/final`). The full table, including BERTScore for every pair, is in `training-runs/overnight/analysis.md`.

### Why new BART and T5 score lower on arXiv

The old-against-new drop on arXiv comes from two expected changes, not from a worse model:

1. **The output tidy-up.** Applying the new `tidy()` to the old outputs, without retraining, already lowers ROUGE-1:
   - BART: from 0.374 to 0.369.
   - T5: from 0.373 to 0.363.

   The old outputs had `[math]` in 64 of 150 (BART) and 62 of 150 (T5) papers, and the reference abstracts contain `[math]` too, so removing it loses matching words. `docs/AUDIT.md` finding 3 predicted this. 15 of 150 old BART outputs and 48 of 150 old T5 outputs ended mid-sentence. In the new outputs, 1 of 558 ends mid-sentence and none contains `[math]`.
2. **Shorter targets (B1, B6).**
   - BART's summaries shrink from 82 to 71 words and T5's from 89 to 67.
   - Recall falls (BART 0.315 to 0.286, T5 0.319 to 0.257).
   - Precision rises (BART 0.543 to 0.567, T5 0.496 to 0.534).

   ROUGE is an F-score, so shorter, more precise summaries lose some points. Read the lower recall next to the length column, not as a worse model. BERTScore is unchanged for BART.

### Time: GPU against CPU on the same items

Seconds per document. The GPU column is the mean of the GPU run over the same items as the CPU sample.

| Dataset | Model | Mode | GPU | CPU | CPU / GPU |
|---|---|---|---|---|---|
| arXiv | BART | single pass | 0.85 | 4.73 | 5.6x |
| arXiv | DistilBART | single pass | 1.13 | 8.96 | 7.9x |
| arXiv | T5 | single pass | 1.79 | 6.69 | 3.7x |
| OpenStax | BART | chunk-and-merge | 3.96 | 21.29 | 5.4x |
| OpenStax | DistilBART | chunk-and-merge | 3.09 | 23.70 | 7.7x |
| OpenStax | T5 | chunk-and-merge | 8.81 | 32.18 | 3.7x |
| OpenStax | BART | single pass | 0.75 | 4.48 | 6.0x |
| OpenStax | DistilBART | single pass | 0.94 | 7.53 | 8.0x |
| OpenStax | T5 | single pass | 1.19 | 4.62 | 3.9x |
| arXiv (10 papers) | BART | chunk-and-merge | | 59.9 | |
| arXiv (10 papers) | DistilBART | chunk-and-merge | | 78.1 | |
| arXiv (10 papers) | T5 | chunk-and-merge | | 160.5 | |

Lead-k and TextRank run on CPU only and take at most 0.03 s per document.

### Deployment check (C2)

Maximum extra RAM after any single item in the CPU runs, in MiB. `docs/AUDIT.md` finding 4 explains why this is a lower bound and not the true peak.

| Model | arXiv single pass | arXiv chunk-and-merge | OpenStax chunk-and-merge | OpenStax single pass | CPU load time |
|---|---|---|---|---|---|
| BART (new) | 776 | 776 | 771 | 779 | 2.5 to 2.7 s |
| DistilBART (new) | 1,190 | 1,162 | 1,187 | 1,195 | 2.5 to 2.6 s |
| T5 (new) | 1,135 | 1,093 | 1,099 | 1,120 | 2.5 to 2.7 s |
| BART (old) | 780 | | 783 | 771 | 2.4 to 2.5 s |

- **BART (new)** uses the same RAM as the old one (at most 779 MiB, against 783 before). Its CPU time is a little lower: 4.7 s per arXiv paper in one pass (old 5.6 s) and 21 s per OpenStax section with chunk-and-merge (old 24 s).
- **DistilBART** needs up to 1,195 MiB. That is below the 1,500 MiB warning line, but about 400 MiB more than BART. It is also slower on CPU: 9.0 s per arXiv paper and 24 s per OpenStax section. It may fit on Streamlit Cloud's 1 to 2.7 GB, but with little room to spare. BART stays the safer model to deploy.
- **A full paper on CPU** through the app's chunk-and-merge path takes about 60 s with BART, 78 s with DistilBART and 161 s with T5 (10-paper sample).

## Real-PDF tests (C3)

These are Claude Code's own checks, not the team's human evaluation. The script is `training-runs/overnight/real_pdfs.py`. Every chunk summary and merge round is in `training-runs/overnight/real-pdfs/*.md`. Runs used the GPU with the merge on.

### Extraction (A check)

- **`page2.pdf`:** 754 words with the old and the new extraction.
  - Both tables (6 and 7 rows) now read as `Dataset | Source | Current status / role` rows, in order.
  - Before, the columns were interleaved, for example "OpenStreetMap; Minerba One GSLC 1 reports 19 OSM mining sites ... Tin mining / quarry areas Map Indonesia (MOMI) permits".
  - "1. Project topic and problem" and the other headings now stand alone.
- **`2512.21602v2.pdf`:**
  - Old extraction: 14,885 words in total, 10,607 before the references.
  - New extraction: 10,619 words. The reference list is cut from page 19 of 28.
  - `find_tables()` found no tables in this two-column paper, so no body text was lost to false table areas, and the fallback the plan describes was not needed.

### page2.pdf (the KNOWN_ISSUES page)

For each issue in `docs/KNOWN_ISSUES.md`, "yes" means it is still there.

| Run | Negation flipped | Invented or distorted facts | Repetition | PDF artifacts | Half sentence | Numbers |
|---|---|---|---|---|---|---|
| Old BART, old pipeline (reproduces KNOWN_ISSUES) | yes, "can yet state" | yes, "based on data obtained from Sentinel-2" | yes, "extent and extent", "forest-cover-loss loss" | yes, "2.", "1.", "2,3." | yes, "...and in" | dropped |
| Old BART, new pipeline | no (not mentioned) | yes, "whether it is caused by mining expansion or by reclamation" | no | yes, "1.", "2.", and a stray "3." at the end | no | dropped |
| New BART | no (not mentioned) | yes, "Belituk", "[ edit ]", "3.1% of the province is tree-covered", "3.2% is forest-covered" | no | yes, "1.1.2.2,2.1,2,3.2" | no | 1.33 and 1.68 million ha kept; 3.1% and 3.2% invented |
| New DistilBART | no (not mentioned) | mild: "project update project is a major topic and problem"; output (2) of the list dropped | mild, "expected ... expected" | no | no | dropped |
| New T5 | no (not mentioned) | no (close to one source sentence) | no | no | no | kept: 140,500 ha, 12,400 ha in 2016, 5,100 ha |
| Old T5 | no | yes, "impact on the local economy"; the 2016 peak is attached to mining, not tree-cover loss | yes, "land use, and land use" | no | no | 12,400 and 5,100 kept but attached to the wrong claim |

What this shows:
- **Fixed in every run with the new pipeline:** the half sentence, the PDF table fragments and the flipped negation. The negation is gone only because no new summary mentions that claim at all.
- **The new BART copies the page header** (title, member names, student IDs) into its summary. It treats the first lines as the start of a paper. It still invents numbers.
- **T5 is the most faithful** on this page, but it covers only one paragraph.
- **The stray "3."** at the end of the old BART summary passes the sentence trim, because it ends with a full stop.

### 2512.21602v2.pdf (15,000-word paper; 5 main findings)

The 5 findings, taken from the paper's abstract:
1. TabPFN v2.6 and TabICL rank best on MIMIC-IV-ED.
2. XGBoost leads on eICU.
3. TabNet degrades most and costs the most compute.
4. TabResNet beats TabNet but not the tree ensembles.
5. No single model family wins on both datasets.

| Run | Chunks | Merge rounds | Findings correct in the final summary | Claims not in the paper | Where findings were lost | Research-paper phrasing in chunk summaries |
|---|---|---|---|---|---|---|
| Old BART | 15 | 2 | 0 | circular claims such as "class distributions are correlated with class distributions of target outcomes" | chunk 1 had finding 5 ("no single family dominated across both datasets and all tasks"); lost in merge round 1 | 10 of 15 |
| New BART | 15 | 2 | 0 | "observed class distributions are strongly correlated with the expected target distribution"; chunk 4 calls TabPFN v2.6 "a custom deep neural network"; chunk 14 says TabPFN and TabICL "share a model family with XGBoost" | chunk 14 mentions the right models but garbles them; nothing reached round 1 | 7 of 15 |
| New DistilBART | 15 | 2 | 0 | "multi-centre multi-Centre multi centre"; "significantly better than those of previous models" (chunk 14) | chunk 11 had findings 1 and 2 right ("On MIMIC-IV-ED, TabPFN and TabICL attained the strongest average ranks ... On eICU, XGBoost variants consistently achieved the best overall ranks"), with one slip (it names TabICL instead of TabResNet among the weaker models); lost in merge round 1 | 7 of 15 |
| Old T5 | 34 | 3 | 1 (finding 5: "the relative ordering of model families differed significantly between datasets and tasks") | describes TabResNet as a "tree-derived method" compared against the others | pieces of findings 1 and 5 in chunks 24, 25 and 27; most lost in rounds 1 and 2 | 19 of 34 |
| New T5 | 34 | 3 | 0 | chunk 26: "TabPFN and TabICL consistently outperformed tree-based models on eICU" (the paper says XGBoost leads there) | chunk 24 (finding 1, partly) survived round 1 and was dropped in round 2 | 20 of 34 |

What this shows:
- **Collapse in the merge (point 4 of the plan).** The reference cut brought the paper from 22 chunks down to 15, but that did not fix the collapse. Three runs had correct findings in a chunk summary: old BART, DistilBART and old T5. Every time, the merge rounds dropped them.
- **What the merge keeps.** The merge keeps the summary of the paper's opening, the "We investigate ..." text, and drops results from later chunks. Each merge input is treated like the start of a new paper.
- **Research-paper phrasing** stays common in the chunk summaries: about half of BART's and DistilBART's, and about 60% of T5's.

### 2026267929.pdf (the author's own conference paper; 5 main findings)

The PDF is gitignored and not committed. This check was done by Claude after the overnight run, with the new BART and the merge on. It is not the team's human evaluation. Script: `training-runs/overnight/faithful_paper.py`; chunk summaries and the merge round in `training-runs/overnight/real-pdfs/2026267929__*.md`.

The 5 findings:
1. The effects depend on the architecture.
2. PatchTST degrades severely with HMM.
3. LSTM shows only marginal shifts.
4. TFT improves most (lowest error, highest return, best Sharpe).
5. No model consistently beats the naive baseline.

- **Input:** 4,290 words after the reference cut, 7 chunks, 1 merge round (one group).
- **Final summary:** 0 of 5 findings. It states the research question only.
- **Chunk 1 reversed the conclusion:** "they outperform the previous models by significantly improving their accuracy and financial utility".
- **Other errors:** "discrete long-term memory (LSTM)" (a wrong expansion), TFT left out of the model list, and the results table garbled in chunk 6.
- **Reading:** short papers avoid the multi-round collapse, but one merge round still keeps the research question and drops the results.

### Research-paper phrasing in benchmark summaries

This is the share of summaries containing "in this paper/article/work/study" or "we propose/present/discuss/investigate/study/show/describe/introduce".

| Run | Model | OpenStax | arXiv |
|---|---|---|---|
| old, chunk-and-merge | BART | 30/54 (56%) | 116/150 (77%) |
| old, chunk-and-merge | T5 | 46/54 (85%) | 116/150 (77%) |
| new, chunk-and-merge (OpenStax) / single pass (arXiv) | BART | 31/54 (57%) | 112/150 (75%) |
| new | T5 | 42/54 (78%) | 109/150 (73%) |
| new | DistilBART | 20/54 (37%) | 105/150 (70%) |
| new, single pass (OpenStax) | BART / T5 / DistilBART | 17/54 (31%), 21/54 (39%), 21/54 (39%) | |
| new, arXiv chunk-and-merge (50) | BART / T5 / DistilBART | | 44/50 (88%), 45/50 (90%), 44/50 (88%) |
| Lead-k / TextRank (final) | | 6% / 2% | 2% / 5% |

On arXiv, the phrasing is partly correct, because the reference abstracts use it too. On OpenStax textbook sections, it never fits. DistilBART uses it least there, but the habit is still common, and it grows with chunk-and-merge.

## DistilBART with matched length settings

Added 2026-12-16 by Claude Code (plan 4a, commit `7581130`).

**Why.** Until 2026-12-15, DistilBART decoded with its own news-era settings, `min_length` 56 and `length_penalty` 2.0. BART and T5 used the library defaults (0 and 1.0). `generate()` now passes `min_length=0` and `length_penalty=1.0` for every model. Every "DistilBART (old)" row in this report was produced with the old settings and is kept for comparison.

**BART and T5 are unchanged.** I reran BART and T5 on 10 arXiv papers on the GPU (`results/check-unchanged`). All 20 summaries are identical, word for word, to the same paper IDs in `results/final`. The CPU path was not rerun.

### Runs

| Folder | What | Log |
|---|---|---|
| `results/final-distilbart-matched/` | DistilBART, default settings (arXiv single pass, OpenStax chunk-and-merge) | `training-runs/benchmark-final-distilbart-matched.log` |
| `results/final-distilbart-matched-single-pass/` | OpenStax single pass | `training-runs/benchmark-final-distilbart-matched-single-pass.log` |
| `results/final-distilbart-matched-arxiv-merge/` | arXiv chunk-and-merge, `--limit 50 --cpu-limit 10` | `training-runs/benchmark-final-distilbart-matched-arxiv-merge.log` |

The 50 arXiv papers are the same IDs as in `results/final-arxiv-merge`. The runs took 51 minutes in total (00:51 to 01:42, +07:00). Step times are in `training-runs/matched-summary.log`. Merged summaries: 48 of 54 on OpenStax and 49 of 50 on arXiv, as before.

### Scores

| Setting | Model | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words |
|---|---|---|---|---|---|---|---|---|
| arXiv single pass (150) | BART | 0.361 | 0.123 | 0.211 | 0.567 | 0.286 | 0.803 | 71 |
| | DistilBART (old) | 0.401 | 0.132 | 0.222 | 0.512 | 0.354 | 0.803 | 95 |
| | DistilBART (matched) | 0.390 | 0.129 | 0.219 | 0.525 | 0.335 | 0.802 | 89 |
| OpenStax chunk-and-merge (54) | BART | 0.374 | 0.094 | 0.195 | 0.419 | 0.374 | 0.793 | 112 |
| | DistilBART (old) | 0.322 | 0.078 | 0.185 | 0.478 | 0.266 | 0.785 | 66 |
| | DistilBART (matched) | 0.310 | 0.074 | 0.181 | 0.479 | 0.247 | 0.783 | 61 |
| OpenStax single pass (54) | BART | 0.326 | 0.082 | 0.182 | 0.495 | 0.275 | 0.789 | 70 |
| | DistilBART (old) | 0.363 | 0.099 | 0.201 | 0.467 | 0.330 | 0.794 | 88 |
| | DistilBART (matched) | 0.345 | 0.095 | 0.194 | 0.491 | 0.291 | 0.791 | 74 |
| arXiv chunk-and-merge (50) | BART | 0.416 | 0.145 | 0.229 | 0.499 | 0.374 | 0.805 | 110 |
| | DistilBART (old) | 0.387 | 0.120 | 0.219 | 0.520 | 0.322 | 0.800 | 90 |
| | DistilBART (matched) | 0.390 | 0.128 | 0.224 | 0.532 | 0.324 | 0.801 | 88 |

### Paired bootstrap, 95% intervals

Same method as above (`training-runs/overnight/analysis.py`, reused by `matched_analysis.py`; output in `matched_analysis.md`).

| Setting | A - B | Metric | Mean difference | 95% interval | Reading |
|---|---|---|---|---|---|
| arXiv single pass | matched - BART | ROUGE-1 | +0.029 | [+0.015, +0.045] | DistilBART better |
| arXiv single pass | matched - BART | BERTScore | -0.001 | [-0.004, +0.003] | no clear difference |
| arXiv single pass | matched - old DistilBART | ROUGE-1 | -0.011 | [-0.015, -0.007] | old better |
| arXiv single pass | matched - old DistilBART | BERTScore | -0.001 | [-0.002, -0.000] | old better |
| OpenStax chunk-and-merge | matched - BART | ROUGE-1 | -0.065 | [-0.091, -0.038] | BART better |
| OpenStax chunk-and-merge | matched - BART | BERTScore | -0.011 | [-0.019, -0.002] | BART better |
| OpenStax chunk-and-merge | matched - old DistilBART | ROUGE-1 | -0.012 | [-0.026, +0.001] | no clear difference |
| OpenStax chunk-and-merge | matched - old DistilBART | BERTScore | -0.002 | [-0.006, +0.002] | no clear difference |
| OpenStax single pass | matched - BART | ROUGE-1 | +0.019 | [-0.011, +0.049] | no clear difference |
| OpenStax single pass | matched - BART | BERTScore | +0.002 | [-0.008, +0.012] | no clear difference |
| OpenStax single pass | matched - old DistilBART | ROUGE-1 | -0.018 | [-0.031, -0.008] | old better |
| OpenStax single pass | matched - old DistilBART | BERTScore | -0.003 | [-0.006, -0.001] | old better |
| arXiv chunk-and-merge (50) | matched - BART | ROUGE-1 | -0.026 | [-0.046, -0.007] | BART better |
| arXiv chunk-and-merge (50) | matched - BART | BERTScore | -0.004 | [-0.009, +0.002] | no clear difference |
| arXiv chunk-and-merge (50) | matched - old DistilBART | ROUGE-1 | +0.003 | [-0.011, +0.019] | no clear difference |
| arXiv chunk-and-merge (50) | matched - old DistilBART | BERTScore | +0.001 | [-0.002, +0.005] | no clear difference |

### CPU time and memory (matched DistilBART)

| Setting | Items | Max extra RAM (MiB) | CPU s/doc |
|---|---|---|---|
| arXiv single pass | 30 | 1,184 | 8.6 |
| OpenStax chunk-and-merge | 30 | 1,188 | 22.6 |
| OpenStax single pass | 30 | 1,166 | 7.2 |
| arXiv chunk-and-merge | 10 | 1,157 | 75.3 |

Practically the same as before: about 1.2 GB, against at most 779 MiB for BART.

### Real PDFs (Claude Code's own check, not the human evaluation)

Script `training-runs/overnight/real_pdfs_matched.py` (merge on, GPU); outputs in `training-runs/overnight/real-pdfs/*__matched-distilbart.md`.

- **`2512.21602v2.pdf`:** 0 of 5 findings in the final summary, as before. Chunk 11 again has findings 1 and 2 right, and this time without the TabICL slip ("XGBoost and TabResNet remaining competitive"). Merge round 1 drops it again. The final summary keeps the opening and garbles the model list ("two TabPFN models (tabPFN and TabResnet net)"). Chunk 14 still says the models are "significantly better than those of previous models", and chunk 12 still has "multi-centre multi-Centre".
- **`2026267929.pdf`:** 0 of 5 findings in the final summary. The old DistilBART summary had part of finding 2 (PatchTST fails worst in two sectors); the matched one has none. Chunk 7 has findings 1 and 5 right ("no model can consistently beat naive and arima baselines", effects "depending on architecture"), but the merge keeps the setup and drops them.
- **Reading:** matching the length settings does not change the main real-PDF problem. The merge keeps a paper's opening and drops its results.

### Verdict

**On arXiv in a single pass, DistilBART still beats BART, but by less: ROUGE-1 +0.029 (95% interval [+0.015, +0.045]) instead of +0.040, with the same BERTScore.** Its summaries are still longer (89 against 71 words): the old settings explained only about 6 words and a quarter of the gap, so DistilBART's longer output is mostly learned, probably from its news pre-training. ROUGE still rewards that length, and the higher recall with lower precision shows it. Everywhere else it does not beat BART: BART is better on OpenStax with chunk-and-merge (-0.065) and on arXiv with chunk-and-merge (-0.026), which is the path the app uses for long papers, and there is no clear difference on OpenStax in a single pass. BART stays the model to deploy.

## Findings

1. **DistilBART is the best model on arXiv in a single pass by ROUGE, also with matched length settings.**
   - Matched: ROUGE-1 0.390 against 0.361 for BART; 95% interval of the difference [+0.015, +0.045]. Before matching it was 0.401 ([+0.026, +0.055]).
   - Its BERTScore is the same as BART's.
   - Its summaries are still longer (89 against 71 words) and its recall higher (0.335 against 0.286). The length is mostly learned, not caused by the old `min_length` 56 and `length_penalty` 2.0.
   - With chunk-and-merge, the app's path for long papers, BART is better (0.416 against 0.390, interval [-0.046, -0.007]).
2. **On OpenStax, DistilBART is worse than BART with chunk-and-merge, and not clearly different in a single pass** (matched settings).
   - Chunk-and-merge: 0.310 against 0.374, interval [-0.091, -0.038].
   - Single pass: 0.345 against 0.326, interval [-0.011, +0.049]. Before matching, 0.363 looked better than BART.
   - DistilBART's merged summaries stay short (61 words), so merging costs it recall.
3. **TextRank is still the best model on OpenStax**, ahead of BART by 0.037 ROUGE-1 (interval [+0.015, +0.058]) and on BERTScore. Domain shift remains the main point for the report: the fine-tuned models were trained only on arXiv papers, and textbook sections are a different kind of text.
4. **BART still beats Lead-k and T5 on arXiv**, with intervals clear of zero on both ROUGE-1 and BERTScore. The new T5 fell behind: its retrained summaries are the shortest (67 words).
5. **The overnight fixes work on what they target.**
   - No more `[math]` in outputs, and 1 of 558 new outputs ends mid-sentence (before: 15 of 150 BART and 48 of 150 T5 outputs on arXiv).
   - PDF tables are no longer interleaved, and headings no longer stick to sentences.
   - The cost is a small drop in arXiv ROUGE for BART (-0.013), explained by the tidy-up and the shorter summaries (see "Why new BART and T5 score lower on arXiv").
6. **Chunk-and-merge helps BART on long arXiv papers by ROUGE** (+0.066 on the same 50 papers) because its summaries get longer. The real-PDF test shows what the scores miss: the merge rounds still drop a paper's results and keep its opening. Use the 15,000-word paper as the example in the error analysis.
7. **Invented facts are still there.** No model is faithful on the real PDFs.
   - New BART invents numbers on page2.
   - New T5 states the opposite of the paper's eICU result in one chunk.
   - DistilBART is the least wrong on page2 but drops content.

   This supports running the human faithfulness ratings, and not reporting ROUGE alone.
8. **Deployment:** keep BART-base for Streamlit Cloud.
   - New BART: at most 779 MiB of RAM, 4.7 s per arXiv paper and 21 s per OpenStax section on CPU.
   - DistilBART: about 1,195 MiB and up to 1.9x slower on CPU. It may fit, but with little room.

## Open questions for the team

- **Which model the app should use.** Since 2026-12-16 the app picks by document type: BART for research papers, TextRank for textbook or lecture notes, with a manual override. DistilBART has the best single-pass arXiv ROUGE, but loses to BART with chunk-and-merge, costs more memory and time on CPU, and is worse on OpenStax with the merge.
- **Domain adaptation (B3).** Losing to TextRank on OpenStax is still the result. B3 was not ticked, so OpenStax stays test only.
- **The merge step.** It loses results on long papers. A fix (for example, merging in source order with a larger summary budget, or extractive selection of chunk sentences) needs a design decision; nothing was changed tonight.
- **Header copying.** The new BART copies a document's header lines (names, student IDs). Showing a warning, or skipping the first lines before the first heading, could be considered.
- **Human evaluation** (`scripts/human_eval.py`, 30 OpenStax sections) still has to be run by the raters.
- **Next steps outside the code:**
  - Upload the new `models/bart-summary` (the whole folder, including `study_checkpoint.json`) to the private Hugging Face repo.
  - Deploy to Streamlit Cloud with `STUDY_BART_REPO` and `HF_TOKEN` as secrets.
  - Test the app by hand with the new models.

## Files

- Audit: `docs/AUDIT.md`.
- Training logs: `training-runs/bart-v2.log`, `training-runs/t5-v2.log`, `training-runs/distilbart-v2.log` and the summary `training-runs/train-v2-summary.log`. Smoke tests: `training-runs/smoke-v2.log`.
- Benchmark logs: `training-runs/benchmark-final.log`, `training-runs/benchmark-final-single-pass.log` and `training-runs/benchmark-final-arxiv-merge.log`.
- Results: `metrics.csv`, `outputs.csv` and `run.json` in `results/final/`, `results/final-single-pass/` and `results/final-arxiv-merge/`.
- Helper scripts and outputs in `training-runs/overnight/` (gitignored):
  - `leakage.py` and `chunks.py`: audit checks.
  - `extract_check.py`, using `old_preprocessing.py` (the pre-A extraction): A check; extracted texts in `extract-*.txt`.
  - `peak.py`, `smoke.ps1`, `train.ps1` and `bench.ps1`: run scripts.
  - `analysis.py`: bootstrap, phrasing and CPU tables (output in `analysis.md`).
  - `tidy_effect.py`: the effect of the tidy-up on old outputs.
  - `real_pdfs.py` and `chunk_check.py`: C3 (outputs in `real-pdfs/`).
  - `faithful_paper.py`: the check on `2026267929.pdf` (outputs in `real-pdfs/2026267929__*.md`).
  - `notes.md`: raw notes from the night.
- Old models: `models/old/bart-summary` and `models/old/t5-summary`, plus the smoke exports.
- Older run folders (`results/20261213T124606.496533Z/` and `results/20261213T151417.540817Z/`) came before `94271ee`; they are not used here.

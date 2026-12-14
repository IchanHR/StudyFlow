# StudyFlow: training and benchmark report

Updated 2026-12-14 for passing to Claude chat. Local only (gitignored). It follows on from `docs/SOFTWARE_REVIEW.md`, whose findings were fixed in commit `40ba614`.

## Where things stand

- Code: `main` at `94271ee`, not pushed. Tests: 19 passed.
- Environment: conda env `studyflow` (Python 3.11, torch 2.11 cu128), RTX 5050 Laptop GPU, 8 GB.
- Trained: BART-base and T5-base on arXiv. Both finished all 3 epochs. Not retrained since.
- Benchmark: two runs after `94271ee`, listed below. Nothing skipped in either. All numbers in this report come from these two runs only.
- App: runs locally with Lead-k, TextRank and the trained BART.
- Not done yet: human evaluation, Hugging Face upload of BART, Streamlit Cloud deploy, a manual test of the app.

## What changed in 94271ee

- **App:** "Merge the chunk summaries into one" is now on by default.
- **Decoding:** `generate()` also passes `early_stopping=True`. BART already had it from its generation config; T5 did not. Both models now decode with 2 beams, `no_repeat_ngram_size=3` and early stopping.
- **OpenStax data:** empty parentheses left behind by stripped figure links (for example "the cell ( )") are removed. Before, 51 of the 54 sections had them; now none do. The data was rebuilt with `prepare_data openstax`; still 54 sections.
- **Benchmark:** new `--single-pass` option. BART and T5 then read only the first tokens of each OpenStax section in one pass, the same way as on arXiv. The default stays chunk-and-merge. The option is recorded in `run.json` under `options`.
- **Metrics:** ROUGE-1 precision and recall (`rouge1_p`, `rouge1_r`) are now in `metrics.csv` and `outputs.csv`.

## Earlier changes, still in effect

- arXiv text cleaning (`@xcite` removed, `@xmath` turned into `[math]`).
- Generation length follows the trained target (160 tokens). BART input 1,024 tokens, T5 512.
- Chunk summaries are merged in rounds until one is left (`f5bada4`).
- Lead-k and TextRank fill a 120-word budget.
- Every model, dataset and device runs in a fresh process.
- BART and T5 are scored on the GPU and timed on a 30-item CPU sample.

## Data

| Dataset | Use | Size | Notes |
|---|---|---|---|
| arXiv (`ccdv/arxiv-summarization`, pinned revision) | train / validation / test | 1,200 / 150 / 150 papers | cleaned; test papers average 5,140 words |
| OpenStax Biology 2e and Psychology 2e (CC BY 4.0) | test only | 54 sections from 12 chapters | `--chapters 6`; empty brackets removed |

## Training

Settings for both: 3 epochs, batch size 1 with 16 accumulation steps (225 optimizer steps), Adafactor (learning rate 3e-5 for BART, 1e-4 for T5), bf16, gradient checkpointing, target 160 tokens, seed 42.

| Model | Input tokens | Time | Validation loss by epoch | Train loss |
|---|---|---|---|---|
| BART-base | 1,024 | 48 min | 3.10, 3.03, 3.00 | 3.37 |
| T5-base | 512 | 59 min | 2.87, 2.83, 2.82 | 3.10 |

The two losses cannot be compared with each other, because BART and T5 split text into tokens differently.

## Benchmark runs

- `results/full-default/`: all four models on both datasets, default settings (OpenStax chunk-and-merge). Log: `training-runs/benchmark-full.log`.
- `results/openstax-single-pass/`: `--summary-models bart t5 --datasets openstax --single-pass`. Log: `training-runs/benchmark-single-pass.log`.

Scores are means over the whole test set, from the GPU run for BART and T5. R1 P and R1 R are ROUGE-1 precision and recall. Words is the mean summary length.

### arXiv (150 papers, full-default)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words |
|---|---|---|---|---|---|---|---|
| Lead-k | 0.329 | 0.080 | 0.176 | 0.397 | 0.299 | 0.774 | 105 |
| TextRank | 0.279 | 0.063 | 0.163 | 0.351 | 0.254 | 0.749 | 101 |
| **BART** | **0.374** | **0.128** | 0.212 | **0.543** | 0.315 | **0.805** | 82 |
| T5 | 0.373 | 0.112 | 0.212 | 0.496 | **0.319** | 0.800 | 89 |

### OpenStax (54 sections)

| Model | Mode | ROUGE-1 | ROUGE-2 | ROUGE-L | R1 P | R1 R | BERTScore F1 | Words |
|---|---|---|---|---|---|---|---|---|
| Lead-k | | 0.357 | 0.084 | 0.177 | 0.397 | 0.357 | 0.783 | 110 |
| **TextRank** | | **0.411** | **0.135** | **0.228** | 0.478 | **0.407** | **0.813** | 105 |
| BART | chunk-and-merge | 0.369 | 0.092 | 0.192 | 0.400 | 0.382 | 0.790 | 121 |
| BART | single pass | 0.325 | 0.087 | 0.184 | 0.498 | 0.274 | 0.787 | 71 |
| T5 | chunk-and-merge | 0.269 | 0.068 | 0.167 | 0.464 | 0.207 | 0.773 | 56 |
| T5 | single pass | 0.282 | 0.077 | 0.178 | **0.509** | 0.211 | 0.780 | 51 |

Merged summaries with chunk-and-merge: BART 48 of 54 (the other 6 fit in one chunk), T5 54 of 54. Single pass never merges.

### Time: GPU against CPU on the same items

The CPU run uses a 30-item sample. The GPU column below is the mean of the GPU run over those same 30 items, so the two columns compare the same documents. Seconds per document.

| Dataset | Model | Mode | GPU | CPU | CPU / GPU |
|---|---|---|---|---|---|
| arXiv | BART | single pass | 0.89 | 5.57 | 6.2x |
| arXiv | T5 | single pass | 2.18 | 8.90 | 4.1x |
| OpenStax | BART | chunk-and-merge | 3.94 | 23.65 | 6.0x |
| OpenStax | T5 | chunk-and-merge | 9.39 | 38.87 | 4.1x |
| OpenStax | BART | single pass | 0.69 | 4.46 | 6.5x |
| OpenStax | T5 | single pass | 1.18 | 4.91 | 4.2x |

Lead-k and TextRank run on CPU only and take at most 0.03 s per document.

### Memory for deployment (CPU runs)

Maximum extra RAM over any single item in the CPU run (MiB), plus model loading on CPU.

| Model | arXiv | OpenStax chunk-and-merge | OpenStax single pass | CPU load time |
|---|---|---|---|---|
| BART | 780 | 783 | 771 | 2.4 to 2.5 s |
| T5 | 1,130 | 1,109 | 1,124 | 2.4 to 2.8 s |
| Lead-k | 26 | 12 | | |
| TextRank | 29 | 15 | | |

GPU peak memory: BART about 637 MiB, T5 about 958 MiB.

## Findings

1. **BART and T5 are about level on arXiv.** ROUGE-1 and ROUGE-L are tied (0.374 and 0.373; 0.212 each). BART is ahead on ROUGE-2 (0.128 against 0.112) and slightly on BERTScore. Both beat Lead-k by about 0.045 ROUGE-1.
2. **The fine-tuned models write short, precise summaries on arXiv.** BART's ROUGE-1 precision is 0.543 against a recall of 0.315. Their summaries (82 and 89 words) are shorter than the Lead-k and TextRank budget, so they cover less of the reference.
3. **TextRank is the best model on OpenStax**, ahead on every metric except precision. Both fine-tuned models lose to it in both modes. They were trained only on arXiv papers, and textbook sections are a different kind of text (domain shift). This is a main point for the report.
4. **Chunk-and-merge helps BART on OpenStax; it does not help T5.**
   - BART: 0.369 ROUGE-1 with chunk-and-merge against 0.325 in one pass. The gain is recall (0.382 against 0.274): reading the whole section covers more of the reference.
   - T5: 0.282 in one pass against 0.269 with chunk-and-merge, and BERTScore 0.780 against 0.773. Its merged summaries stay short (56 words) and recall is low in both modes (about 0.21). With 512 input tokens, a section needs several merge rounds, and each round summarizes a summary.
   - So T5's weak OpenStax result is not just a merge artefact: it is also low in a single pass.
5. **Summary length differs between models**, and ROUGE is an F-score, so length affects it. The precision and recall columns now show this directly; mention it in the comparison.
6. **The GPU is faster than the CPU on the same items:** about 6x for BART and about 4x for T5, in every dataset and mode.
7. **For the deployed app (Streamlit Cloud, CPU only):**
   - BART takes about 5.6 s for a paper-length input and about 24 s for a textbook section with chunk-and-merge (now the app default), or about 4.5 s in one pass.
   - Its CPU run never added more than 783 MiB of RAM. That fits the 1 to 2.7 GB limit, but only one neural model at a time, as planned.
   - T5 would need up to 1,130 MiB and is slower on CPU, which supports deploying BART only.

## Open questions for the team

- Is losing to TextRank on OpenStax acceptable as a finding, or should OpenStax-style data be added to training? (The plan says OpenStax is test only.)
- Which OpenStax mode should the report lead with? Chunk-and-merge (the app default, best for BART) is the natural choice, with the single-pass rows as a check.
- Human evaluation (`scripts/human_eval.py`, 30 OpenStax sections) still has to be run by the raters.
- Next steps outside the code: upload `models/bart-summary` (whole folder, including `study_checkpoint.json`) to the private Hugging Face repo, then deploy to Streamlit Cloud with `STUDY_BART_REPO` and `HF_TOKEN` as secrets.

## Files

- Training logs: `training-runs/bart-train.log`, `training-runs/t5-train.log`
- Benchmark logs: `training-runs/benchmark-full.log`, `training-runs/benchmark-single-pass.log`
- Results: `metrics.csv`, `outputs.csv`, `run.json` in `results/full-default/` and `results/openstax-single-pass/`
- Older run folders (`results/20261213T124606.496533Z/`, `results/20261213T151417.540817Z/`) came before `94271ee` and the OpenStax data rebuild; they are not used here.

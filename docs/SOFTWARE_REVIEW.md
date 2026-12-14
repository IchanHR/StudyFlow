# StudyFlow: software summary and review

Report written by Claude Code on 2026-12-13, for use in a Claude chat. Reviewed state: `main` at commit `7d2b3fe` ("Check for neural models once and count document words once"). Local file only (gitignored).

## Context

- Team NLP final project, BINUS COMP6885001: "Automated Summarization and Study-Question Generation from Academic Material".
- The team narrowed the scope to **summarization only**. Concepts, question generation, answer checking, flashcards, the zero-shot LLM, SQuAD, the React app and the FastAPI backend were all removed. The trim followed `docs/TRIM_PLAN.md`, and every phase is marked done.
- About 2,200 lines of Python, config and docs in total.

## What the software does

### 1. The app (Streamlit, deployed to Streamlit Community Cloud, CPU only)

Files: `app.py`, `study_ui/study.py`.

- **Document Upload page:** `src/preprocessing.py` reads a PDF (PyMuPDF), PPTX (python-pptx) or TXT file, up to 25 MB.
  - It cleans the text: removes repeated page headers and footers, page numbers and bullet marks.
  - It splits the text into "source units" (one per page, slide or paragraph), each with a label such as "Page 3".
  - It guards against bad input: password-protected PDFs, PPTX zip bombs (250 MB expanded limit), binary text files and wrong encodings.
- **Summarization page:** three summarizers from `src/summarization.py`.
  - **Lead-k:** the first k sentences of each source unit.
  - **TextRank:** a TF-IDF cosine similarity graph, keeping the 12 strongest neighbours per sentence, then PageRank. It returns the top k sentences in their original order.
  - **Fine-tuned BART-base:** sentences are packed greedily into chunks that fit the token budget (`chunk_sentences`, which also splits sentences that are too long). Each chunk is summarized. The merged draft can optionally be summarized again.
  - Every summary part keeps its source labels, so users can check generated text against the source.
- **Model loading:** BART is downloaded once from a private Hugging Face repo (`STUDY_BART_REPO`, `HF_TOKEN` from Streamlit secrets) with `snapshot_download`. It is cached with `st.cache_resource`, so it loads once per server.
  - Documents over 20,000 words are blocked from BART so they don't tie up the shared CPU.
  - T5 is only in the benchmark, not in the app.

### 2. The research (laptop with an RTX 5050 8 GB, not deployed)

- `scripts/prepare_data.py`
  - `arxiv`: a seeded, streamed sample from `ccdv/arxiv-summarization` (default 1,200 train, 150 validation and 150 test articles). The dataset revision is pinned, IDs are SHA-256 hashes of the article text, and the script checks that no article is in two splits.
  - `openstax`: Biology 2e and Psychology 2e from pinned GitHub revisions. It checks the CC BY 4.0 licence, then pairs section prose with the publisher's section summaries (test only).
- `training/runner.py` (`train_bart.py`, `train_t5_summary.py`) fine-tunes with the Hugging Face `Seq2SeqTrainer`.
  - Batch size 1 with 16 accumulation steps, Adafactor, gradient checkpointing, bf16 on CUDA when supported, 3 epochs, early stopping on validation loss.
  - BART uses a 768-token input and T5 512. Targets are up to 160 tokens.
  - It writes `study_checkpoint.json` with the data hashes, settings, training article IDs and step count. The app and benchmark refuse a checkpoint without it.
- `scripts/benchmark.py` runs Lead-k, TextRank, BART and T5 on the arXiv and OpenStax test sets.
  - Metrics: ROUGE-1/2/L, BERTScore (DistilBERT, 5 layers, run on CPU), time, CPU RSS and peak CUDA memory.
  - It refuses to evaluate a model that was trained on any arXiv test article.
  - Output: `run.json`, `metrics.csv` and `outputs.csv`.
- `scripts/human_eval.py` makes blinded rating forms (faithfulness, coverage and readability, 1 to 5, on 30 OpenStax sections) and averages the completed ratings.

### Shared library

- `src/models.py`: model paths, checkpoint checks, device choice, and a `Generator` wrapper (beam search with 2 beams, `max_new = 112` tokens).
- `src/evaluation.py`: metrics, results aggregation, CSV export with spreadsheet formula escaping, and rating checks.
- `src/records.py`: JSONL reading, atomic file writes, hashing and the split overlap check.

### Tests

There are 12 tests: the app pages (with Streamlit AppTest), file extraction, chunking, Lead-k and TextRank order, metrics, the OpenStax parser, the split overlap check, human review blinding, the benchmark's training and test overlap check, and a tiny T5 training smoke test.

## Review findings

Assumed load: a handful of users on free Streamlit Cloud, plus one person running the research on a laptop. Overall the code is careful: inputs are validated, writes are atomic and data provenance is tracked. No security problems were found.

### Must fix

1. **BART and T5 output is cut off before the length they were trained for** (`src/models.py:90`, `config/training.yaml:16,22`)
   - Training targets go up to 160 tokens (`max_target: 160`), but generation stops at `max_new = 112` tokens.
   - Long abstracts get cut mid-sentence. That lowers BART and T5 ROUGE compared with the baselines, and the app sometimes shows unfinished sentences.
   - Fix (one line): `self.max_new = checkpoint_metadata(path).get("training_settings", {}).get("max_target", 112)`.
   - This affects generation and the benchmark only, not training.

### Should fix

2. **Benchmark memory numbers depend on the order the models run in** (`scripts/benchmark.py:38`, `README.md:104`)
   - `cpu_rss_mib` is the memory of the whole Python process. Python rarely gives freed memory back to the system.
   - So models that run after BART and T5 (for example Lead-k on OpenStax) inherit their memory and look much heavier.
   - Fix: no code change. In the README, tell the team to run one model per run for memory numbers (`--summary-models bart`, and so on).

### Nice to have

3. **Early stopping never triggers in the default run** (`config/training.yaml:10`, `training/runner.py:121`)
   - The model is checked once per epoch over 3 epochs, with `patience: 3`, so training can never stop early.
   - `load_best_model_at_end` already keeps the best epoch. Set `patience: 1` or remove the callback.

**Verdict:** fix 1 before running the benchmark. About -3 lines possible.

**Not checked:** the tests were not run, because the clone has no `.venv` yet. I also didn't check that `st.secrets.load_if_toml_exists()` exists in the installed Streamlit version.

## Is it ready to train?

**The code is ready.** Nothing in the code blocks training. Finding 1 only affects generation, so it can be fixed after training and before the benchmark. What's missing is the setup on this laptop:

| Step | State on 2026-12-13 |
|---|---|
| Python 3.11 | Missing. Base Python is 3.13 and the `nlp` conda env is 3.12. The `py` launcher the README uses is not installed. |
| `.venv` with GPU PyTorch (cu128) and `requirements-research.txt` | Not created |
| `torch.cuda.is_available()` is `True` | Not checked. The GPU is present: RTX 5050 Laptop, driver 616.92, 8 GB. |
| `python -m pytest -q` passes on this clone | Not run |
| `data/arxiv/{train,validation,test}.jsonl` | Missing (`data/` is empty) |
| `data/openstax/test.jsonl` | Missing (needed for the benchmark, not for training) |
| Quick smoke training run | Not run |

Checked: the arXiv dataset on the Hugging Face Hub is stored as Parquet (`document` and `section` configs, `section` is the default). So `datasets` 4.x can load it without a loading script.

Steps before the full training run, in order:

1. Create a Python 3.11 environment, for example `conda create -p .venv python=3.11`, or install Python 3.11 and use `py -3.11 -m venv .venv`.
2. `pip install torch --index-url https://download.pytorch.org/whl/cu128`, then `pip install -r requirements-research.txt`. Check that CUDA prints `True`.
3. `python -m pytest -q`.
4. `python -m scripts.prepare_data arxiv --train-size 1200 --validation-size 150 --test-size 150 --seed 42`.
5. A smoke run: `python -m training.train_bart --train-limit 8 --validation-limit 4 --max-steps 1 --max-input 128 --output models\bart-smoke --work-dir training-runs\bart-smoke`.
6. Full runs: `python -m training.train_bart`, then `python -m training.train_t5_summary`.

Note: CLAUDE.md says to work on the `trim-summarizer` branch, but this clone is on `main`. The trim commits are already on `main`.

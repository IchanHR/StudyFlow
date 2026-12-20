# StudyFlow: Automated Summarization of Academic Material

StudyFlow summarizes academic documents and compares simple and fine-tuned summarizers on research papers and textbooks.

**Live app:** https://studyflow-nlp.streamlit.app/

Final project for COMP6885001 Natural Language Processing, BINUS University.

## What it does

1. Upload a PDF, PPTX or TXT file.
2. Pick **Research paper** or **Textbook or lecture notes**.
3. Get a summary of each chunk of the document, each linked to the pages, slides or paragraphs it came from.

## Results at a glance

- On arXiv papers, the fine-tuned BART-base beats the Lead-k baseline (ROUGE-1 0.361 against 0.329, difference +0.032 [+0.015, +0.049]) and T5-base.
- On OpenStax textbook sections, the simple TextRank baseline beats every fine-tuned model (0.411 against 0.374 for BART). The models were trained on papers only.
- Merging chunk summaries raises ROUGE on long papers, but on real papers the merge drops the main findings. So the app shows per-chunk summaries by default.

Full method, tables and limitations: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

1. **Extract and clean**: read the text of each page, slide or paragraph, read tables row by row, and drop headers, footers and the reference list.
2. **Split**: split the text into sentences, then pack the sentences into chunks that fit the model's input.
3. **Summarize**: Lead-k or TextRank pick sentences, or BART-base writes a summary of each chunk.
4. **Show sources**: each summary part links back to the passage it came from.

## Project structure

```
app.py              Streamlit entry point (two pages)
study_ui/           Upload and Summarization pages
src/                extraction, sentence splitting, summarizers, model loading, metrics
scripts/            data preparation, benchmark, paired bootstrap (compare.py), human evaluation
training/           fine-tuning of BART-base, T5-base and DistilBART
config/             training settings
tests/              pytest suite
fixtures/           sample notes used by the app and the tests
docs/RESULTS.md     results report
data/, models/, results/   local only, not committed (see the README in each)
```

## The two parts

The project has two parts:

- **The app** (Streamlit, deployed on Streamlit Community Cloud). It offers three summarizers: **Lead-k** and **TextRank**, two simple extractive baselines that copy important sentences, and a **fine-tuned BART-base** model that writes its own summary.
- **The research** (run on a laptop with a GPU, not deployed). The team fine-tunes **BART-base** and **T5-base** (plus **DistilBART** as an extra model) on arXiv papers and compares all the summarizers on **arXiv** and **OpenStax** textbook sections using ROUGE-1/2/L, BERTScore, time and memory, plus a human evaluation.

## Run the app locally

Use 64-bit Python 3.11. Run these commands in PowerShell from the project folder.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://localhost:8501).

1. On **Document Upload**, upload a PDF, PPTX or TXT file (up to 25 MB), or click **Load sample notes**. The extracted text is shown per page, slide or paragraph.
2. On **Summarization**, choose the document type (or pick a model yourself under **Advanced**) and click **Generate summary**. You see the summary, word counts, how much shorter it is than the source, and the time taken. Open each **Source** box to read the passage a part came from.
3. Use **Clear document** to remove the upload from the session.

The **Document type** choice picks the summarizer for you. **Research paper** uses BART-base, which was trained on arXiv papers and beats Lead-k and T5 there. **Textbook or lecture notes** uses TextRank, which was the most accurate model on the OpenStax textbook sections in our benchmark (see [the results report](docs/RESULTS.md)). Tick **Choose the model myself** under **Advanced** to use any summarizer instead.

Lead-k and TextRank work right away. BART needs the fine-tuned checkpoint. There are two ways to get it:

- Put the training export in `models/bart-summary`, or
- Copy `.env.example` to `.env` and set `STUDY_BART_REPO` (the team's private Hugging Face repo) and `HF_TOKEN` (a read token). The app downloads the model the first time you pick BART.

Without either, the app shows "not available" for BART and the other two summarizers still work. If port 8501 is busy, add `--server.port 8512` to the last command.

`requirements.txt` installs the CPU version of PyTorch, which is all the app needs.

## Research setup on the laptop

The research steps need an NVIDIA GPU. On the team laptop (RTX 5050, 8 GB) use PyTorch 2.7 or newer built for CUDA 12.8. Install it **before** the research requirements:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command must print `True`. `requirements-research.txt` includes everything in `requirements.txt`, plus training, evaluation and test packages.

### 1. Prepare the datasets

```powershell
$StudyPython = ".\.venv\Scripts\python.exe"
& $StudyPython -m scripts.prepare_data arxiv --train-size 1200 --validation-size 150 --test-size 150 --seed 42
& $StudyPython -m scripts.prepare_data openstax --chapters 6
```

- **arXiv** gives train, validation and test splits of full papers paired with their abstracts. Each split is a seeded sample from the official split, and the script checks that no article appears in two splits.
- **OpenStax** gives test data only: textbook sections paired with the section summaries written by the publisher.

Files go to `data/arxiv` and `data/openstax`, each with a `manifest.json` that records the source revision. The arXiv text is cleaned on the way in: citation markers are removed, formula placeholders become `[math]`, and the extra spaces around punctuation are removed. Use smaller sizes for a quick test. Add `--revision <commit>` to rebuild arXiv from a known dataset version.

### 2. Train BART and T5

```powershell
& $StudyPython -m training.train_bart
& $StudyPython -m training.train_t5_summary
& $StudyPython -m training.train_distilbart
```

DistilBART is an extra research model: [sshleifer/distilbart-cnn-6-6](https://huggingface.co/sshleifer/distilbart-cnn-6-6), a BART model already trained to summarize news, which we fine-tune on arXiv with the same settings as BART-base. It is saved to `models/distilbart-summary`. The app offers it only where that local checkpoint exists; the deployed app uses BART-base.

Training targets (the abstracts) are cut at the last whole sentence that fits in 160 tokens, so the models do not learn to stop mid-sentence.

Settings are in [config/training.yaml](config/training.yaml). Both trainers use batch size 1 with gradient accumulation, Adafactor, gradient checkpointing and early stopping on validation loss. BART is trained with 1,024-token inputs and T5 with 512. If BART needs more than 7 GB of GPU memory, set its `max_input` back to 768. Early stopping ends training after one epoch without improvement.

Finished models are saved to `models/bart-summary` and `models/t5-summary`. Each export includes `study_checkpoint.json`, which records the base model, settings, training article IDs and steps. The app and benchmark use it to check that the model is complete and was not trained on test articles.

For a quick check that training works, add `--train-limit 8 --validation-limit 4 --max-steps 1 --max-input 128` and a separate `--output` and `--work-dir`. Use `--resume <checkpoint-folder>` to continue an interrupted run. If you run out of GPU memory, try a smaller `--max-input`.

### 3. Upload BART to the private Hugging Face repo

The deployed app downloads BART from a private Hugging Face repo. Upload the **whole** `models/bart-summary` folder, including `study_checkpoint.json`, because the app checks that file.

```powershell
& .\.venv\Scripts\huggingface-cli.exe login
& .\.venv\Scripts\huggingface-cli.exe upload your-team/studyflow-bart-arxiv models\bart-summary . --private
```

Replace `your-team/studyflow-bart-arxiv` with the team's repo name. Log in with a **write** token for the upload, and create a separate **read** token for the app. Check on huggingface.co that the repo is **Private**.

### 4. Run the benchmark

```powershell
& $StudyPython -m scripts.download_models bertscore

# Quick check with the two baselines on 8 examples per dataset
& $StudyPython -m scripts.benchmark --summary-models lead textrank --limit 8

# Full run on the arXiv and OpenStax test sets with all five summarizers
& $StudyPython -m scripts.benchmark --output results\final
```

How the models are compared:

- **arXiv:** BART and T5 make one summary per paper from its first tokens (1,024 for BART, 512 for T5), the same way they were trained.
- **OpenStax:** BART and T5 summarize each section chunk by chunk, then merge the chunk summaries into one, in rounds when they do not fit in one input. Add `--no-second-stage` to skip that pass.
- **Lead-k and TextRank** pick sentences until the next one would pass a word budget (`--budget-words`, default 120), so their summaries are about as long as the neural ones. They keep at least one sentence. The app uses the same 120-word budget by default.
- **Devices:** `--devices` chooses `cuda`, `cpu` or both. The default is `cuda cpu` when a GPU is available. Scores come from the first device; the other device only adds timing rows, and on CPU BART and T5 use a sample of `--cpu-limit` items (default 30). `metrics.csv` has a `device` column.
- Each model runs in its own fresh process, so memory numbers do not depend on which model ran first.

Each run writes `run.json`, `metrics.csv` and `outputs.csv` into its folder. The benchmark measures:

- **ROUGE-1, ROUGE-2 and ROUGE-L**: word overlap with the reference summary (F1, with stemming, averaged over examples).
- **BERTScore**: meaning-based similarity with the reference, using five DistilBERT layers. It needs the `bertscore` download above.
- **Time**: seconds per example. The first example of each model is a warm-up and model loading is measured separately.
- **Memory**: the growth in process memory (CPU RSS) since that model's process started (`cpu_rss_delta_mib`), and peak GPU memory when running on CUDA.

To check whether one model really beats another, compare them item by item with a paired bootstrap (10,000 resamples, seed 42, 95% interval of the mean difference A minus B):

```powershell
& $StudyPython -m scripts.compare --a results\final bart --b results\final lead --dataset arxiv
```

The same command with other run folders and models gives every interval in the report, for example `--a results\final textrank --b results\final bart --dataset openstax`, or `--a results\final-arxiv-merge bart --b results\final bart --dataset arxiv`. Add `--metric bertscore_f1` for BERTScore.

The benchmark refuses to use a fine-tuned model if its training articles overlap the arXiv test set. Models or data that are missing are listed under `skipped` in `run.json`.

### 5. Human evaluation

```powershell
# Make a blinded rating form from 30 OpenStax sections
& $StudyPython -m scripts.human_eval results\final

# After reviewers fill in the form, combine their ratings
& $StudyPython -m scripts.human_eval results\final --ratings results\completed_ratings.csv
```

The form, `human_forms.csv`, shows every summarizer's output for 30 randomly chosen OpenStax sections (change with `--sections`; the choice is seeded with `--seed`, default 42), in random order and without model names. Reviewers use anonymous codes and rate each summary from 1 to 5 on:

- **Faithfulness**: does it only say what the source says?
- **Coverage**: does it include the main points?
- **Readability**: is it clear and easy to read?

| Rating | Meaning |
| --- | --- |
| 1 | Unacceptable |
| 2 | Major problems |
| 3 | Adequate, with noticeable issues |
| 4 | Good, with minor issues |
| 5 | Excellent |

The coordinator keeps `human_key.json`, which links each form row to its model. Aggregation averages reviewers per item first, then averages items per model, and writes `human_scores.csv`.

### Tests

```powershell
& $StudyPython -m pytest -q
```

## Deploy to Streamlit Community Cloud

1. Push this project to the team's GitHub repository.
2. On [Streamlit Community Cloud](https://share.streamlit.io), create a new app from that repository. Set the main file to `app.py`.
3. Under **Advanced settings**, choose **Python 3.11**.
4. Paste these secrets (see `.streamlit/secrets.toml.example`), with the team's real values:

   ```toml
   STUDY_BART_REPO = "your-team/studyflow-bart-arxiv"
   HF_TOKEN = "hf_your_read_token"
   ```

   Keep them at the top level, not under a `[section]`, so the app can read them. Use the read token, never the write token. If you change the secrets later, use **Reboot app** so the app reads them again.
5. Deploy. Streamlit Cloud installs `requirements.txt`, which uses CPU-only PyTorch to stay within the free memory limit. The first person to choose BART waits while the model downloads (about 560 MB). After that it stays loaded until the app restarts. The app downloads a fixed version of the model (`BART_REVISION` in `study_ui/study.py`). To update the model, upload it to the same Hugging Face repo and change `BART_REVISION` to the new commit.

Never commit a real token. Locally the token lives only in `.env` or `.streamlit/secrets.toml`, which are both ignored by git.

## Datasets, licences and credits

| Source | Use | Licence and credit |
| --- | --- | --- |
| arXiv summarization dataset | Training, validation and test | [ccdv/arxiv-summarization](https://huggingface.co/datasets/ccdv/arxiv-summarization), from Cohan et al., [A Discourse-Aware Attention Model for Abstractive Summarization of Long Documents](https://aclanthology.org/N18-2097/) (2018). Used for research. Individual papers keep their own rights, so check them before redistributing any text. |
| OpenStax *Biology 2e* | Test only | Mary Ann Clark, Matthew Douglas and Jung Choi, OpenStax, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Archived source](https://github.com/openstax/osbooks-biology-bundle/tree/d2779c2edf). |
| OpenStax *Psychology 2e* | Test only | Rose M. Spielman, William J. Jenkins and Marilyn D. Lovett, OpenStax, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Archived source](https://github.com/openstax/osbooks-psychology/tree/e061043bf2). |
| BART-base | Base model for fine-tuning | [facebook/bart-base](https://huggingface.co/facebook/bart-base), Lewis et al. (2020), Apache 2.0. |
| T5-base | Base model for fine-tuning | [google-t5/t5-base](https://huggingface.co/google-t5/t5-base), Raffel et al. (2020), Apache 2.0. |
| DistilBART (CNN 6-6) | Base model for fine-tuning (extra research model) | [sshleifer/distilbart-cnn-6-6](https://huggingface.co/sshleifer/distilbart-cnn-6-6), Shleifer and Rush (2020), Apache 2.0. |
| DistilBERT | BERTScore encoder | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased), Sanh et al. (2019), Apache 2.0. |

Every prepared record carries its own attribution text. StudyFlow extracts the OpenStax module text and reformats the section summaries.

Parts of the code and documentation were written with the help of an AI assistant (Claude). The experiments, results and decisions were checked by the team.

## How the summarizers work

- **Lead-k** keeps the first sentences of the document until the next one would pass a word budget (120 words by default).
- **TextRank** turns each sentence into a TF-IDF vector, links each sentence to its 12 most similar sentences, runs PageRank and keeps the highest-ranked sentences within the same word budget, in their original order.
- **BART and T5** read the document in order, packed into chunks that fit the input length the model was trained with: 1,024 tokens for our BART and 512 for T5. Each chunk gets its own summary. An optional merge step combines the chunk summaries into one: it packs them into inputs that fit, summarizes each, and repeats until one summary is left.

## Changes from the proposal

- Scope narrowed to summarization: concept selection, question generation, answer verification and flashcards were removed.
- The zero-shot LLM upper reference was dropped.
- SQuAD and team materials were dropped; arXiv and OpenStax remain.
- BART is trained and run with its full 1,024-token input, as in the proposal.
- The arXiv text is cleaned before use: citation markers are removed, formula placeholders become `[math]`, and spacing around punctuation is fixed.
- Benchmark protocol: on arXiv, BART and T5 summarize the first tokens of each paper in one pass, as in training; on OpenStax they work chunk by chunk with a merge pass. Lead-k and TextRank use a 120-word budget so all summaries have similar lengths.
- The benchmark reports separate GPU and CPU rows for BART and T5, and measures each model's memory in its own process.
- The deployed app runs on CPU on Streamlit Community Cloud with a privately hosted fine-tuned BART.
- Added a summarization-pretrained DistilBART (trained on news) as a third model, to test whether it writes more faithful summaries than our fine-tuned bart-base.

## Limitations

- English only. Scanned PDFs have no text layer and need OCR first. Complex layouts, diagrams and formulas may extract poorly, so check the extracted text and any warnings.
- Sentence splitting and PDF header and footer removal use simple rules and can make mistakes.
- BART and T5 can write statements that are not in the source. Always check a generated summary against the linked source passages.
- ROUGE and BERTScore measure agreement with one reference summary, not correctness.
- Formulas in the arXiv text appear only as `[math]` placeholders. The models learn from abstracts of whole papers but summarize documents chunk by chunk, which can hurt coverage.
- On Streamlit Cloud, BART runs on a shared CPU, so long documents take a while to summarize.

# Trim plan: StudyFlow to a summarization-only Streamlit project

Written from a planning discussion with the team lead (Ihsan). Phases run in order. ✅ marks a finished step. Each phase ends with passing tests, the "Done when" checks, and one commit on `trim-summarizer`.

## Decisions

| Topic | Decision |
|---|---|
| Interface | Streamlit only (`app.py`, `study_ui/`). Delete React `web/` and FastAPI `studyflow/`. |
| Project scope | Summarization only, for both the app and the research. Pending lecturer approval; the original code stays on `main` and the friend's repo (`upstream`). |
| App pages | Upload and Summarization only. No dashboard, no research pages, no methodology page. |
| App models | Lead-k, TextRank, fine-tuned BART-base. |
| Research models | Lead-k, TextRank, BART-base and T5-base, both fine-tuned by the team on arXiv. No zero-shot LLM. |
| Datasets | arXiv (train, validation, test) and OpenStax (test only). No SQuAD, no team materials. |
| Metrics | ROUGE-1/2/L, BERTScore, time and memory. |
| Human evaluation | Keep `scripts/human_eval.py` as a CLI, summaries only (faithfulness, coverage, readability on 30 OpenStax sections). |
| Deployment | Streamlit Community Cloud, CPU only. Fine-tuned BART is downloaded from a **private Hugging Face repo** using a token from Streamlit secrets. |
| Removed code | Deleted on the working branch; the original stays on `main` and the friend's repo (`upstream`). |
| Git hosting | The team will use its own fork or new repo; the friend's original repo stays untouched. Claude Code does not push or change remotes. |

## Phase 0: Safety net ✅

The folder is a clone of the friend's repo. The user renames that remote to `upstream` and adds the team's own repo as `origin`; do not touch remotes yourself.

1. ✅ Run `git status`. Expected untracked files: `CLAUDE.md`, `docs/`, `run_studyflow.bat`. Anything else modified or untracked: **ASK** before doing anything.
2. ✅ Create and switch to the working branch: `git switch -c trim-summarizer`.
3. ✅ Commit `CLAUDE.md` and `docs/` as the first commit on `trim-summarizer` ("Add Claude Code context and trim plan"). Leave `run_studyflow.bat` uncommitted; Phase 1 deletes it.
4. ✅ Install the current requirements and run `python -m pytest -q` once to record the baseline (it was 17 passed, 1 skipped). Recorded baseline: 18 passed, because the transformer smoke test runs once PyTorch is installed.

✅ Done when: you are on `trim-summarizer`.

## Phase 1: Delete what is out of scope (whole folders and files) ✅

Delete:
- ✅ `web/` (React app, including `web/dist`), `studyflow/` (FastAPI backend)
- ✅ `deploy/`, `compose.oci.yaml`, `Dockerfile.backend`, `Dockerfile.backend.dockerignore`
- ✅ `requirements-web.txt`, `run_studyflow.bat` (a local launcher added during setup)
- ✅ `tests/test_studyflow.py`
- ✅ `study_ui/research.py`
- ✅ `src/concepts.py`, `src/questions.py`, `src/verification.py`
- ✅ `training/train_t5_questions.py`, `training/train_qa_verifier.py`

Then fix every import that breaks (next phases cover each area). `src/evaluation.py` imports `normalize` from `src/verification.py`: move `normalize` into `src/evaluation.py` and keep its behaviour.

✅ Done when: `git grep -n "studyflow\|concepts\|questions\|verification\|keybert\|load_qa\|squad"` only finds text that later phases will change, and nothing imports a deleted module.

## Phase 2: Core library (`src/`) ✅

- ✅ `src/summarization.py`: remove the `zero` model and any zero-shot or chat-template code. `MODELS` becomes `lead`, `textrank`, `bart`, `t5`.
- ✅ `src/models.py`:
  - ✅ `TASKS`: keep `bart` and `t5`; remove `questions` and `qa-research`.
  - ✅ `DOWNLOADS`: keep `bertscore` only.
  - ✅ Remove `load_keybert`, `load_qa`, the `zero`/`qa` branches in `model_path`, and the `lexical`, `cloze`, `entities`, `nouns`, `keybert` branches in `model_status`.
  - ✅ Keep `Generator`, `load_generator`, `device_name`, `checkpoint_metadata`.
- ✅ `src/evaluation.py`: summary only. Remove `concept_scores`, `bleu4` and the `concept` and `question` entries in `RUBRICS` and `METRICS`. Keep ROUGE, BERTScore (`contextual_scores`), aggregation, CSV and rating helpers.
- ✅ `src/preprocessing.py`, `src/records.py`: should need no change.

✅ Done when: `python -c "import src.summarization, src.models, src.evaluation, src.preprocessing"` works.

## Phase 3: Streamlit app ✅

- ✅ `app.py`: two pages, **Upload** and **Summarization**. Remove the Study/Research radio and the other pages. Rename the sidebar title to StudyFlow.
- ✅ `study_ui/study.py`: keep `clear_document`, `install_document`, `upload`, `summarization`, `display_summary` and the helpers they use. Remove `dashboard`, `questions`, `flashcards`, `quiz`, `verified_questions`, `show_answer`, `_reset_study` and the imports for concepts, questions and verification.
- ✅ The summarizer choice in the app shows `lead`, `textrank`, `bart` only. `t5` stays in `MODELS` for the benchmark but is not offered in the app.
- ✅ Keep "Clear document" so uploads can be removed from the session.

✅ Done when: the app starts locally, the sample notes load, and Lead-k and TextRank summaries work without any model files; BART shows a clear "model not available" message when its checkpoint is missing.

## Phase 4: Research scripts and training ✅

- ✅ `scripts/prepare_data.py`: keep the `arxiv` and `openstax` subcommands; remove `squad`, `team` and their helpers.
- ✅ `scripts/download_models.py`: only `bertscore` remains.
- ✅ `scripts/benchmark.py`: summary task only, datasets `arxiv` and `openstax`, models `lead`, `textrank`, `bart`, `t5`. Remove concept, question and QA-screen arguments and code. Keep ROUGE, BERTScore, time and memory, `run.json` and the manifest checks.
- ✅ `scripts/human_eval.py`: summaries only. Default 30 OpenStax sections. Remove question sampling.
- ✅ `training/runner.py`: remove QA and question-generation features (`qa_features` and anything only they use).
- ✅ `config/training.yaml`: keep the `bart` and `t5` tasks only.
- ✅ Training entry points left: `training/train_bart.py`, `training/train_t5_summary.py`.

✅ Done when: `python -m scripts.benchmark --help`, `python -m scripts.human_eval --help` and `python -m scripts.prepare_data --help` all run, and only offer summarization options.

## Phase 5: Tests ✅

- ✅ `tests/test_app.py`: keep the Upload and Summarization page test; remove the flashcard and quiz test.
- ✅ `tests/test_pipeline.py`: keep extraction, chunking, Lead-k/TextRank and metric tests. Remove answer-aware input and verification tests. Update the end-to-end workflow test to summary only.
- ✅ `tests/test_research.py`: keep the OpenStax parser test and the human review test (summaries only). Remove the SQuAD split test.
- ✅ `tests/test_transformer_smoke.py`: it must exercise a summarization task (`t5` summary or `bart`). If it trains the question generator today, switch it to the `t5` summary task.

✅ Done when: `python -m pytest -q` passes with no test referring to removed features.

## Phase 6: Requirements and Streamlit Cloud deployment ✅

Split the requirements by where they run:

- ✅ `requirements.txt` is what **Streamlit Cloud** installs (CPU only): streamlit, spacy, ~~the `en_core_web_sm` model as a wheel URL~~ (left out by team decision: nothing loads it after the trim), scikit-learn, PyMuPDF, python-pptx, python-dotenv, huggingface_hub, transformers, safetensors, and CPU-only PyTorch 2.7 or newer via `--extra-index-url https://download.pytorch.org/whl/cpu`. Drop plotly if nothing uses it after the trim. Check that Streamlit Cloud's installer accepts the extra index line; if not, **ASK** before choosing another approach. Checked: uv resolves it for Linux and Python 3.11 to CPU PyTorch.
- ✅ `requirements-research.txt` is for the **laptop**: `-r requirements.txt` plus accelerate, datasets, sentencepiece, PyYAML, rouge-score, bert-score, psutil, pytest. Document that GPU PyTorch (cu128) must be installed first.
- ✅ Delete `requirements-ml.txt` once its contents are covered.

Model download for the deployed app:
- ✅ New settings: `STUDY_BART_REPO` (Hugging Face repo id, placeholder `your-team/studyflow-bart-arxiv`) and `HF_TOKEN`. Locally they come from `.env`; on Streamlit Cloud from `st.secrets` (Streamlit exposes top-level secrets as environment variables).
- ✅ When the BART checkpoint is missing locally and `STUDY_BART_REPO` is set, download it once with `huggingface_hub.snapshot_download` into `models/bart-summary`, then load it through the existing `load_generator`, cached with `st.cache_resource` so it is loaded once per server.
- ✅ The uploaded repo must contain the whole training export, including `study_checkpoint.json`, because `model_status` checks it. (Documented in the README; the upload itself is the team's step.)
- ✅ Add `.streamlit/secrets.toml` to `.gitignore`. Add a `.streamlit/secrets.toml.example` with placeholder keys only.
- ✅ Update `.env.example`: remove `STUDYFLOW_*`, `STUDY_LLM_PATH`, `STUDY_QA_PATH`; add `STUDY_BART_REPO` and `HF_TOKEN` (empty).
- ✅ Pin the Python version for Streamlit Cloud to 3.11 in the README deploy steps (written in Phase 7).

✅ Done when: a fresh `.venv` with only `requirements.txt` runs the app on CPU; with `STUDY_BART_REPO` and `HF_TOKEN` unset, the app still runs with Lead-k and TextRank.

## Phase 7: README and docs ✅

Rewrite `README.md` for the new scope, in plain language with no em dashes:
1. ✅ What the project does (summarization of academic material; baselines against fine-tuned BART and T5).
2. ✅ Run the app locally.
3. ✅ Research setup on the laptop: GPU PyTorch (cu128), research requirements, `prepare_data arxiv` and `openstax`, train BART and T5, upload BART to the private Hugging Face repo with `huggingface-cli upload`, run the benchmark and human evaluation.
4. ✅ Deploy to Streamlit Community Cloud: repo, main file `app.py`, Python 3.11, secrets `STUDY_BART_REPO` and `HF_TOKEN`.
5. ✅ Datasets and licences (arXiv dataset for research use; OpenStax CC BY 4.0), with credit to the base models.
6. ✅ A short "Changes from the proposal" section (list below).

Update `data/README.md`, `models/README.md`, `results/README.md` to the new scope.

## Changes from the proposal (for the README and the team's report)

- Scope narrowed to summarization: concept selection, question generation, answer verification and flashcards were removed.
- The zero-shot LLM upper reference was dropped.
- SQuAD and team materials were dropped; arXiv and OpenStax remain.
- BART is trained and run with 768-token inputs (instead of its 1,024-token maximum) to fit an 8 GB GPU.
- The deployed app runs on CPU on Streamlit Community Cloud with a privately hosted fine-tuned BART.

## Out of scope for Claude Code

- Running the full training, the full benchmark or the human ratings (the team does these on the laptop).
- Creating the Hugging Face repo, uploading weights, creating the GitHub fork, pushing, or deploying.
- Changing the proposal or report documents.

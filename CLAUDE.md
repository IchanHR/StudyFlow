# StudyFlow: summarization-only NLP final project

Team NLP final project (BINUS COMP6885001, "Automated Summarization and Study-Question Generation from Academic Material").
The original code by a teammate covered summarization, concept extraction, question generation, answer verification, a React + FastAPI app and hosting setups.
The team decided to **narrow the project to academic summarization only** and to ship a **Streamlit app** that is deployable to **Streamlit Community Cloud**.

The full plan, decisions and step checklist live in @docs/TRIM_PLAN.md. Read it before changing anything and follow its phases in order.

## Scope after the trim

- App (Streamlit, deployed): upload a PDF, PPTX or TXT, then summarize with **Lead-k**, **TextRank** or **fine-tuned BART-base**. Two pages only: Upload and Summarization.
- Research (laptop only, not deployed): fine-tune **BART-base** and **T5-base** on arXiv (plus **DistilBART**, `sshleifer/distilbart-cnn-6-6`, Apache 2.0, as an extra third model next to BART-base, never instead of it), benchmark Lead-k, TextRank, BART, T5 and DistilBART on **arXiv** and **OpenStax** with **ROUGE-1/2/L, BERTScore, time and memory**, and run **human evaluation** of summaries through a CLI script.
- Removed: concepts, KeyBERT, question generation (cloze and T5), QA verification, flashcards, quiz, the zero-shot LLM (Qwen), SQuAD, team-material datasets, research pages in the app, React `web/`, FastAPI `studyflow/`, Docker, Oracle and Vercel hosting.

## Rules for working in this repo

- Follow the ponytail plugin: smallest complete change, reuse what exists, delete rather than add, no new dependencies unless the plan names them.
- Keep the existing structure and style of `src/`, `study_ui/`, `scripts/`, `training/`. Do not rewrite working pipeline code; remove the parts that are out of scope and fix what breaks.
- Work on `main`. The trim was done on `trim-summarizer` and merged back into `main`, so that branch is finished. Commit once per plan phase with a clear message. Never add Claude or Claude Code as a co-author: no `Co-Authored-By` trailer or other attribution lines in commits or pull requests. Do not push, add remotes or change remotes unless the user asks.
- Run `python -m pytest -q` after each phase. A phase is done only when tests pass and its "Done when" checks in the plan hold.
- If a removal breaks an import, move the small helper that is still needed (for example `normalize`) into the module that uses it instead of keeping a whole removed module.
- Never commit secrets. The Hugging Face token lives only in `.env` locally and in Streamlit Cloud secrets.
- User-facing docs (README, comments shown in the app): plain language, no em dashes.
- Ask the user before any step the plan marks **ASK**, and when something in the code contradicts the plan.

## Environment

- Windows, PowerShell, 64-bit Python 3.11 in the conda env `studyflow` (`C:\Kenneth\Code\conda-envs\studyflow`). The README's `.venv` steps are the team's generic setup; on this laptop use the conda env.
- Laptop GPU: NVIDIA RTX 5050 Laptop (Blackwell, 8 GB). Training needs PyTorch 2.7 or newer built for CUDA 12.8: install with `pip install torch --index-url https://download.pytorch.org/whl/cu128` before the research requirements, and check `torch.cuda.is_available()` is `True`.
- Streamlit Cloud runs CPU only with about 1 to 2.7 GB of memory, so the deployed app must load at most one neural model (BART-base) and must use CPU-only PyTorch.

## Commands

```powershell
conda run -n studyflow python -m pytest -q
conda run -n studyflow python -m streamlit run app.py --server.address 127.0.0.1
```

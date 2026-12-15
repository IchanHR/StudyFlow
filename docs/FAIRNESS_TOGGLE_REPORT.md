# Report: fair DistilBART comparison (4a) and document-type choice (4b)

Session of 2026-12-16, done by Claude Code from `docs/FAIRNESS_TOGGLE_PLAN.md`. Full numbers are in `docs/RESULTS_REPORT.md`, section "DistilBART with matched length settings".

## Commits

| Commit | What |
|---|---|
| `401c326` | Docs: deploy guide and the fairness and toggle plan |
| `7581130` | 4a: every model decodes with `min_length=0` and `length_penalty=1.0`, with a test |
| `597a7d9` | 4b: the app chooses the summarizer by document type, with an advanced override |
| `809892c` | 4a: results report section for DistilBART with matched length settings |
| `cfc6f20` | Session summary update |

Tests: 26 passed.

## 4a. Fair DistilBART comparison

**The problem.** DistilBART kept its news-era decoding settings (`min_length` 56, `length_penalty` 2.0), while BART and T5 used the library defaults (0 and 1.0). Longer summaries get higher ROUGE, so the earlier "DistilBART is best on arXiv" result was not like for like.

**The fix.** `generate()` now passes the same length settings for every model. BART and T5 already used them: on 10 arXiv papers all 20 of their summaries are identical to the earlier run.

**Results (ROUGE-1, matched DistilBART against BART, 95% paired bootstrap):**

| Setting | DistilBART | BART | Difference | Reading |
|---|---|---|---|---|
| arXiv, single pass (150) | 0.390 | 0.361 | +0.029 [+0.015, +0.045] | DistilBART better |
| arXiv, chunk-and-merge (50) | 0.390 | 0.416 | -0.026 [-0.046, -0.007] | BART better |
| OpenStax, chunk-and-merge (54) | 0.310 | 0.374 | -0.065 [-0.091, -0.038] | BART better |
| OpenStax, single pass (54) | 0.345 | 0.326 | +0.019 [-0.011, +0.049] | no clear difference |

- Before matching, DistilBART's arXiv lead was +0.040 (ROUGE-1 0.401).
- Its summaries are still longer (89 against 71 words on arXiv). The old settings explained only about a quarter of the length gap, so most of the extra length is learned.
- BERTScore shows no clear difference on arXiv.
- On CPU, DistilBART still needs about 1.2 GB of RAM, against at most 779 MiB for BART.
- Real PDFs (Claude Code's own check, not the human evaluation): the merge step still drops a paper's results and keeps its opening, as before.

**Verdict.** DistilBART beats BART only on arXiv in a single pass, and by less than before. BART is better with chunk-and-merge, the path the app uses for long documents, and it uses less memory. BART stays the model to deploy.

## 4b. Document-type choice in the app

The Summarization page now starts with a **Document type** choice:
- **Research paper** (default) runs BART-base.
- **Textbook or lecture notes** runs TextRank, the most accurate model on the OpenStax textbook sections.

A line under the choice names the model that will run. Under **Advanced**, "Choose the model myself" shows the full model list and overrides the document type. If BART is not available in Research paper mode, the warning suggests switching to Textbook or lecture notes. Everything else is unchanged: the BART download, the merge checkbox (off by default), the sentence slider and the 20,000-word limit.

Checked: tests for each mode, the override and the warning; a browser check of Textbook mode with the sample notes.

## Still to do

- Test the app by hand: BART on a real paper on CPU (`STUDY_DEVICE=cpu`), the advanced override, the missing-BART warning, and how the two options look at your screen width.
- Human evaluation with the raters (`scripts/human_eval.py`).
- Upload `models/bart-summary` to the private Hugging Face repo and deploy to Streamlit Cloud.

Not checked: BART and T5 outputs on CPU after the change (only the GPU was rerun).

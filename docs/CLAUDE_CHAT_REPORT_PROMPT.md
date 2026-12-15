# Prompt for Claude chat: write the report section

Paste the prompt below into Claude chat and attach `docs/FAIRNESS_TOGGLE_REPORT.md` and `docs/RESULTS_REPORT.md`.

```
I am writing the final report for our NLP course project, StudyFlow
(BINUS COMP6885001, "Automated Summarization and Study-Question Generation from
Academic Material"; the scope was narrowed to summarization only). Attached are
our results report and a short report of the latest changes.

Write two sections for the final report, in clear academic English, plain
language, no em dashes:

1. "Fair comparison of decoding settings": explain that DistilBART first decoded
   with its news-era settings (min_length 56, length_penalty 2.0) while BART and
   T5 used the defaults, why that favours DistilBART under ROUGE, what we changed,
   how we checked that BART and T5 did not change, and the new results with the
   95% paired bootstrap intervals. End with the verdict: DistilBART is better only
   on arXiv in a single pass, BART is better with chunk-and-merge and on OpenStax
   with the merge, and BART stays the deployed model because it also needs less
   memory on CPU.

2. "Choosing the summarizer by document type": describe the new choice in the app
   (Research paper uses fine-tuned BART-base, Textbook or lecture notes uses
   TextRank, with a manual override) and justify it with the benchmark: BART is
   best among the neural models on arXiv, TextRank is best on OpenStax textbook
   sections, and the fine-tuned models were trained only on arXiv (domain shift).

Use only numbers from the attached files and do not invent results. Add one small
table per section. Mention that the real-PDF checks are our own checks and not
the human evaluation, which is still to be done. About 500 to 700 words in total.
```

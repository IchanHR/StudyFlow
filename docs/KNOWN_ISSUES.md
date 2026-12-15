# Known issues: summary quality (noted 2026-12-14)

Found by testing the app's fine-tuned BART on a real one-page project update (a PDF with two tables). No action yet; a retrain is being considered.

## What went wrong in the test summary

- **Negation flipped:** the source says the project "cannot yet state" something; the summary says it "can yet state" it.
- **Hallucination:** the summary says findings are "based on data obtained from Sentinel-2"; the source says that data is not exported yet.
- **Claims merged and distorted:** facts from different sentences were combined into false statements.
- **Repetition:** "extent and extent", "forest-cover-loss loss". The 3-gram block does not catch repeated single words or word pairs.
- **PDF artifacts:** section and table numbers ("2.", "1.", "2,3.") copied into the text; tables are flattened into fragments.
- **Ends mid-sentence:** "...and in".
- **Numbers dropped:** none of the page's figures appear.

## Likely causes

1. Small model (BART-base) with little training: 1,200 arXiv papers, 225 optimizer steps.
2. Domain shift: trained on arXiv prose, tested on reports, slides and tables (also visible in the benchmark: TextRank beats BART on OpenStax).
3. Training targets are cut at 160 tokens mid-sentence, so the model learned that stopping mid-sentence is normal.
4. Training pairs are "first 1,024 tokens of a paper -> abstract", so the model learned to summarize from the opening of a text.
5. Chunk-and-merge summarizes summaries, so errors compound.

## Possible fixes

- No retrain: trim each output to its last complete sentence; merge on by default; demo on prose input.
- Overnight retrain: cut training targets at a sentence boundary; optionally add OpenStax chapters outside the test set (domain adaptation).
- Presentation: use this example in the error analysis, next to its ROUGE score, to show why human faithfulness ratings are needed.

## Diagnosis of the test page (2026-12-14)

- The page is 1,221 BART tokens. Chunking gave **chunk 1 = 1,009 tokens (sections 1 to 6)** and **chunk 2 = 167 tokens (the tail)**. The test ran with the merge checkbox unticked (on by default at the time; off by default since 2026-12-15, because merging dropped the conclusion of a research paper in a later test), so the app shows the two chunk summaries separately, so the summary seen was chunk 1's.
- Chunk 1 asks the model to fit about 1,000 tokens into at most 160. It wrote about sections 1 and 4 and hit the 160-token cap mid-sentence before reaching the rest. Training ("opening of a paper -> abstract") taught it to lean on the start of its input.
- `_pdf()` uses `page.get_text(sort=True)`, which sorts text by position and interleaves table columns, for example: "Tree cover 2000 and annual loss Annual area statistics are available in uploaded files; raster loss-year layer still needed for GFW / UMD Hansen 2001-2025 (incl. primary forest) pixel-level analysis."
- Without `sort=True`, PyMuPDF returns the table cells in reading order, and `page.find_tables()` returns clean rows (the PPTX path already writes table rows as "cell | cell").
- Section headings are glued onto the next sentence ("1. Project topic and problem Bangka Belitung is..."), which is where the stray "1." and "2." come from.
- The benchmark reads `data/*.jsonl`, not PDFs, so extraction fixes do not change benchmark numbers.

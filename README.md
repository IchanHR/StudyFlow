# Automated Summarization and Study-Question Generation from Academic Material

StudyFlow is a local study application and reproducible NLP research project. It prioritizes summarizing academic documents. Concept extraction, source-grounded question generation, flashcards, and a short-answer quiz support the study workflow. The React application and the original Streamlit interface use the same Python NLP pipeline.

## Launch StudyFlow on Windows

Use 64-bit Python 3.11 and Node.js 22.12 or newer. Run these commands from the project folder. Start with the second command if you already have a working virtual environment.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm --prefix web ci
npm --prefix web run build
& .\.venv\Scripts\python.exe -m uvicorn studyflow.api:app --host 127.0.0.1 --port 8754
```

Open [StudyFlow](http://127.0.0.1:8754). Follow **New Study Session** to upload material or try the sample notes. Lead-k, TextRank, TF-IDF keyphrases, and cloze generation work with the base requirements. To verify questions and unlock Flashcards and Practice Quiz, install the optional packages and download the app verifier.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
& .\.venv\Scripts\python.exe -m scripts.download_models qa
```

Restart the server or refresh the model list in **Settings** after adding checkpoint files. The remaining model and dataset instructions in this README apply to both interfaces.

StudyFlow serves the React build and API from one loopback server. The library stores extracted text, generated content, and completed-session counts in a local SQLite file at `.runtime/studyflow/library.sqlite3`. The browser remembers the theme, sidebar, library view, and last open document. In-progress cards and quizzes are kept for the current browser tab. Set `STUDYFLOW_NAME` or `STUDYFLOW_LIBRARY_PATH` in `.env` to change the name or library location.

For frontend development, run the API on port 8754 and run `npm --prefix web run dev` in a second terminal. Vite proxies `/api` requests to the local FastAPI server. If the API uses another port, set `STUDYFLOW_API_PORT` before starting Vite. To run the regression suite after installing the web requirements, run `& .\.venv\Scripts\python.exe -m pytest -q`. The optional transformer smoke test also needs the ML requirements.

## Vercel and a private hosted workspace

Deploy the Vite frontend from **`web`**. Its Vercel configuration builds the site, serves React routes such as `/library`, and forwards `/api/` requests to a separate FastAPI server. This setup uses one shared library for everyone who has access to the deployment.

1. Run one StudyFlow API process on a Python 3.11 host that provides HTTPS and persistent storage. Install `requirements-web.txt`, then use the setup below. For verified flashcards and quizzes, also install `requirements-ml.txt` and download the `qa` checkpoint using the instructions above. Checkpoint files also belong on persistent storage.
2. Start with a fresh database on the host’s persistent disk. Set `STUDYFLOW_LIBRARY_PATH` to its absolute path, `STUDYFLOW_ALLOWED_HOSTS` to the hostname of the HTTPS API origin, and `STUDYFLOW_PROXY_TOKEN` to a secret generated with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Add exact hostnames separated by commas if your platform uses multiple hostnames. Use `/healthz` for health checks.
3. In Vercel, set **Root Directory** to `web` for a Git import, or link that folder from the CLI. Select **Vercel Authentication → All Deployments** before connecting the API. Set `STUDYFLOW_BACKEND_URL` to the external API's HTTPS origin without a trailing slash, and set `STUDYFLOW_PROXY_TOKEN` to the same secret in the target deployment environment.
4. For a new Vercel project, release the first deployment after confirming **All Deployments** protection and connecting the backend. The Vercel CLI requires `npx vercel deploy --prod --cwd web` for that first release. Use `npx vercel deploy --environment preview --cwd web` for later previews. Set connection variables for each environment you deploy to. Verify that a signed-out visitor is asked to authenticate and a direct request to the API origin's `/api/documents` is denied. Sign in with an authorized account and test uploads, generation, and library persistence with sample notes.

```sh
python -m pip install -r requirements-web.txt
python -m uvicorn studyflow.api:app --host 0.0.0.0 --port 8000
```

Use the port assigned by your backend host if it differs. Without a Git remote, run `npx vercel login` and `npx vercel link --cwd web` to set up a CLI deployment. Keep the proxy token in the two hosting environments. The Vercel route sends it to the origin as a server-side header.

For a container host, build `Dockerfile.backend` from the repository root and mount a writable persistent volume at `/var/lib/studyflow`. The container runs as UID `10001` by default. Use one replica so the library and in-memory processing jobs stay on the same instance. The image downloads the QA verifier and the spaCy English pipeline. To include other pretrained checkpoints, set the `STUDYFLOW_DOWNLOAD_MODELS` build argument to a space-separated list such as `qa keybert bertscore zero`. Allow for the extra disk and memory when adding a model. The container build leaves out the local library, checkpoint files, and experiment artifacts. Put any benchmark runs you want to share with invited users in the mounted `results` folder.

### Host the API on Oracle Always Free

Create an Always Free **VM.Standard.A1.Flex** instance in the account’s home region. Start with 1 OCPU, 6 GB of RAM, and the default boot volume, after checking that these fit your account’s remaining Always Free allowance. Choose a standard Ubuntu Arm image and an assigned public IPv4 address. Availability is region-dependent, and Oracle can reclaim idle free instances. [Oracle Always Free terms and limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

Authorize your SSH public key during instance creation. In the OCI network rules and the VM firewall, allow TCP 22 from your management IP. Allow TCP 80 and 443 for HTTPS and certificate issuance. The Compose configuration publishes only Caddy’s ports and keeps the Python API on its container network.

Use [Docker Engine and its Compose plugin for Ubuntu](https://docs.docker.com/engine/install/ubuntu/) on the VM. In the uploaded backend folder, make a private `.env` file containing `STUDYFLOW_PUBLIC_IP` and the generated `STUDYFLOW_PROXY_TOKEN`. Run these on the VM:

```sh
chmod 600 .env
sudo docker compose -f compose.oci.yaml up --build -d
```

The library and Caddy certificates use separate Docker volumes. Caddy requests and renews a publicly trusted Let's Encrypt certificate for the public IP, so a purchased domain is unnecessary. Wait for HTTPS to work before setting `STUDYFLOW_BACKEND_URL=https://<vm-public-ip>` on Vercel. If the assigned IP changes, update both the VM’s settings and Vercel’s origin. [Let’s Encrypt IP certificates](https://letsencrypt.org/2026/01/15/6day-and-ip-general-availability) · [Caddy TLS settings](https://caddyserver.com/docs/caddyfile/directives/tls)

### Self-host the API on Windows

You can run the backend on an existing PC and use [Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel) to give Vercel an HTTPS origin. [Tailscale Personal](https://tailscale.com/pricing) is free for eligible non-commercial use. Install and sign in to [Tailscale for Windows](https://tailscale.com/docs/install/windows) and enable Funnel if prompted. The PC, API, and Funnel must stay online while people use the app.

1. In the backend PowerShell session, set `STUDYFLOW_ALLOWED_HOSTS` to the machine’s exact Tailscale DNS name and `127.0.0.1`, separated by a comma. Set the proxy secret described above and set `STUDYFLOW_LIBRARY_PATH` to a separate SQLite file such as `.runtime/studyflow-hosted/library.sqlite3`. Set `STUDY_RESULTS_DIR` to the results folder intended for this deployment.
2. Keep the backend bound to loopback on a dedicated port. Verify that `GET /healthz` returns 200, `GET /` returns 404, and `GET /api/documents` without the proxy token returns 403 before opening the tunnel.
3. Run `tailscale funnel 127.0.0.1:8761` in a separate terminal. Use the resulting `https://…ts.net` origin as `STUDYFLOW_BACKEND_URL` on Vercel. Verify the same origin access checks over HTTPS before releasing the app.

```powershell
& .\.venv\Scripts\python.exe -m uvicorn studyflow.api:app --host 127.0.0.1 --port 8761 --workers 1
```

## Original Streamlit interface

Use 64-bit Python 3.11. The student application and extractive baselines run on CPU. Transformer inference also supports CUDA. The research requirements add PyTorch, Hugging Face, KeyBERT and BERTScore.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://localhost:8501). Choose **Document Upload**, load the labeled sample notes or extract a PDF, PPTX, or TXT file, and inspect the text by source unit. In **Summarization**, pick Lead-k or TextRank and generate a summary. Extract concepts there, then generate candidates in **Question Generation**. Compare summaries under **Research → Model Comparison**.

If another service is using port 8501, append `--server.port 8512` and open [the alternate local address](http://localhost:8512).

To install the ML environment and local student verifier, stop the app, then run the following commands. If using an NVIDIA GPU, install the appropriate PyTorch CUDA wheel following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing the ML requirements.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
& .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
& .\.venv\Scripts\python.exe -m scripts.download_models qa keybert bertscore
& .\.venv\Scripts\python.exe -m scripts.download_models zero
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The zero-shot checkpoint is optional. Its default is Qwen2.5-0.5B-Instruct. You can set `STUDY_LLM_PATH` to a compatible local causal instruction model with a chat template and SafeTensor weights. Copy `.env.example` to `.env` to configure paths and the default device. Dependency files declare supported version ranges. Archive `python -m pip freeze` with final experiments, particularly the PyTorch build and spaCy model version.

## Study workflow

1. **Extract.** PDF page numbers and PowerPoint slide numbers follow the original file, including gaps caused by empty units. PDF margin removal is reported and uses a repeated-edge heuristic. TXT uses paragraph numbers. Archive the original document when source layout matters.
2. **Summarize.** Choose how many source sentences to retain or select a trained model. Read the summary beside the source units and inspect the word counts, source-to-summary ratio, and elapsed time.
3. **Extract concepts.** Compare spaCy named entities, TF-IDF noun phrases, and KeyBERT. The lightweight TF-IDF keyphrase method works without a trained linguistic model.
4. **Generate and verify.** Generate cloze or answer-aware T5 candidates. Run independent verification against the extracted original passage. Inspect predicted spans and reasons in the candidate list. Change the matching thresholds and rerun verification as needed.
5. **Study.** The flashcard and quiz pages use verified questions. Flashcards support reveal, shuffle, navigation, and self-marking. The quiz shows expected answers, passage evidence, automatic overlap grades, and a session score.

Both interfaces run document extraction and model inference locally. In StudyFlow, use **My Library** to delete extracted text and associated study material. The original Streamlit interface keeps uploads in session memory and offers **Clear document and study data**. Model downloads and dataset preparation use public internet sources through separate commands.

## Architecture and research objectives

```text
PDF / PPTX / TXT → ordered source units → spaCy sentences
                     ├─ Lead-k / TextRank / BART / T5 / zero-shot → summary + source ranges
                     └─ NER / TF-IDF / KeyBERT → concepts → cloze / T5 questions
                         → original passage + extractive QA → verification → study / quiz

Public dataset preparation → train and validation → local checkpoints
Held-out datasets + checkpoints → benchmark artifacts → Streamlit research pages
```

- **Lead-k** takes the first *k* sentences per source unit. Benchmarked arXiv articles and OpenStax sections each use one source unit. **TextRank** uses L2-normalized sentence TF-IDF vectors. It connects up to 12 cosine neighbors per sentence, symmetrizes the retained graph, and runs PageRank with damping 0.85. It presents the top *k* sentences in source order.
- **BART-base and T5-base** learn academic summarization from full papers paired with their abstracts. Training uses article prefixes because the corpus supplies article-level targets. Inference packs all source sentences in order using the actual tokenizer and prompt, with ceilings of 1,024 tokens for BART and 512 for T5. Inference respects shorter training budgets recorded in the checkpoint. It splits oversized sentences when necessary. Optional second-stage generation applies if the merged drafts fit the input budget.
- **Zero-shot** uses a local instruction model and a fixed source-only summary prompt. Neural source ranges document supplied inputs. Review generated claims using the original text.
- **NER** ranks retained named entities by frequency. **Noun phrases** use spaCy spans ranked by aggregate sentence-level TF-IDF. **KeyBERT** embeds token-budgeted windows in batches of eight and ranks up to 192 frequent one- to three-word candidates per batch by semantic relevance. Sharing candidate embeddings keeps CPU inference practical. All methods retain source sentences, filter weak candidates, and deduplicate by case.
- **Cloze** masks an eligible concept in a source sentence. **T5 QG** conditions on an exact answer span marked with `<hl>` in the original passage. The training and app input use the same answer-aware format and crop around the marked answer if necessary.
- **QA verification** asks an extractive model for offsets in the original passage. The app defaults to a separately downloaded DistilBERT checkpoint. Research SQuAD runs use a separate DistilBERT QA head trained using only the Du training articles, with Du validation articles for checkpoint selection. The benchmark checks both groups against the entire held-out test article set. This audit covers supervised article exposure. General language-model pretraining may have included Wikipedia material.
- **Answer matching** applies Unicode NFKC, case folding, punctuation-to-space, optional English article removal, and whitespace normalization. Exact match requires a nonempty identical normalized span. Token F1 uses multiset overlap. The default acceptance rule is exact match or F1 of at least 0.80, with a QA score floor of 0.00. QA scores are model-dependent. Cloze questions are phrased as a blank-completion request for the verifier, which may favor natural questions. Quiz grades use the same match policy without model confidence.

## Prepare the datasets

```powershell
$StudyPython = ".\.venv\Scripts\python.exe"
& $StudyPython -m scripts.prepare_data arxiv --train-size 1200 --validation-size 150 --test-size 150 --seed 42
& $StudyPython -m scripts.prepare_data openstax --chapters 6
& $StudyPython -m scripts.prepare_data squad
& $StudyPython -m scripts.prepare_data team --manifest "data\team-input\manifest.json"
```

The last command is optional. Put only consented, privacy-reviewed team material beside its manifest. Each entry in the `materials` array needs a relative `path`, `consent: true`, and `reviewed_for_personal_information: true`. Include `reference_summary` and `reference_concepts` only when genuine human annotations exist. Unannotated team summaries can still be inspected and timed. Keep private datasets and outputs off public repositories.

| Dataset | Use and provenance |
| --- | --- |
| arXiv | Official split membership via the Parquet distribution. Seeded streaming samples are taken independently from each split and checked for exact normalized-source duplication. Articles are paired with abstracts. Record the resolved Hub revision and review source-paper rights before redistribution. [Dataset card](https://huggingface.co/datasets/ccdv/arxiv-summarization) · [Cohan et al., 2018](https://aclanthology.org/N18-2097/) |
| OpenStax | Archived CC BY 4.0 versions of *Biology 2e* by Mary Ann Clark, Matthew Douglas, and Jung Choi and *Psychology 2e* by Rose M. Spielman, William J. Jenkins, and Marilyn D. Lovett. Study Lab extracts module prose and reformats publisher section summaries and glossary terms. Each record carries attribution and an archived module URL. [Biology 2e archive](https://github.com/openstax/osbooks-biology-bundle/tree/d2779c2edf) · [Psychology 2e archive](https://github.com/openstax/osbooks-psychology/tree/e061043bf2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SQuAD 1.1 | The original context, question, answer offsets, and article title are joined to the article lists released by Du et al. The preparation script checks coverage and disjointness. Preserve CC BY-SA attribution for redistributed source passages. [SQuAD dataset card](https://huggingface.co/datasets/rajpurkar/squad) · [Du et al., 2017](https://aclanthology.org/P17-1123/) · [Published split lists](https://github.com/xinyadu/nqg/tree/8211129a3e97d29f3e4563e35f65e4a892f70ef0/data) |

Keep the generated manifests and data digests with each experiment. Use `--revision` to regenerate from a known Hub commit. A manageable arXiv preparation run streams Parquet data and can still transfer hundreds of megabytes. Use smaller split sizes for smoke tests. For concept extraction, glossary matches are limited to terms present in each section. This misses valid concepts absent from the glossary. SQuAD gives partial coverage of salient concepts through the reference answer spans in each sampled passage.

## Fine-tune and load the checkpoints

```powershell
& $StudyPython -m training.train_bart
& $StudyPython -m training.train_t5_summary
& $StudyPython -m training.train_t5_questions
& $StudyPython -m training.train_qa_verifier
```

Defaults are in [config/training.yaml](config/training.yaml). All four trainers use PyTorch, dynamic padding, batch size 1, gradient accumulation, validation loss, early stopping, SafeTensor exports, and checkpoint retention. They read train and validation only. BART and T5 use Adafactor and gradient checkpointing for lower memory. Automatic CUDA precision uses BF16 where available, FP16 for BART on older GPUs, and FP32 for other tasks on that hardware. Adjust `precision` and the input length to match your device.

An 8 GB GPU should start with batch size 1. If memory is constrained, try `--max-input 256` on a new run, lower the output target budget in YAML, or use Colab. A one-step smoke test uses `--train-limit 8 --validation-limit 4 --max-steps 1 --max-input 128` and a separate `--output` and `--work-dir`. One-step models are for plumbing checks. Full runs require the planned data, validation, and final evaluation. Specify `--base-revision` to pin the starting checkpoint, or `--resume <checkpoint-folder>` with the original run configuration to continue.

Completed exports land in `models/bart-summary`, `models/t5-summary`, `models/t5-questions`, and `models/qa-research`. Copy new exports into those folders or set `STUDY_MODEL_DIR`. Each export includes tokenizer assets, weights, and `study_checkpoint.json` with task, original model revision, training settings, training article IDs, data digests, and actual optimizer steps. Reopen or rerun the app to refresh model availability. The app identifies training exports and reports missing checkpoints.

### Google Colab

1. Upload the project or clone your own repository into Colab. Enable a GPU under **Runtime → Change runtime type**.
2. In a notebook, run the following cell after setting the working directory to the project root.

```python
!python -m pip install -r requirements-ml.txt
!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
!python -m scripts.prepare_data arxiv --train-size 1200 --validation-size 150 --test-size 150
!python -m scripts.prepare_data squad
!python -m training.train_bart
!python -m training.train_t5_summary
!python -m training.train_t5_questions
!python -m training.train_qa_verifier
```

3. Run one training job at a time. Archive finished model directories and your prepared-data manifests to persistent storage before the runtime ends. Copy the exports into the Windows project's `models` directory for local inference.

## Benchmark and reproduce the experiments

```powershell
# Quick benchmark of the installed extractive baselines on real prepared references
& $StudyPython -m scripts.benchmark --datasets arxiv openstax --tasks summary --summary-models lead textrank --limit 8

# Planned evaluation after all relevant models are installed and trained
& $StudyPython -m scripts.benchmark --output results\final
& $StudyPython -m scripts.human_eval results\final

# Aggregation after reviewers complete the form
& $StudyPython -m scripts.human_eval results\final --ratings results\completed_ratings.csv

& $StudyPython -m pytest -q
```

The full benchmark uses the prepared test splits. Run it after validation-based configuration selection. Control the exact run with the seed, model list, limit, extraction budget, second-pass policy, QA rules, data digests, and checkpoint manifests in `run.json`. Compare results within the same task, dataset, and sampled items. Populate all planned arms before drawing cross-model conclusions.

- **Summary.** ROUGE-1, ROUGE-2, and ROUGE-L are macro F1 with stemming. The optional BERTScore uses five DistilBERT encoder layers without IDF or baseline rescaling. Thresholds and preprocessor choices have no access to reference summaries at inference.
- **Concepts.** Macro precision, recall, and F1 compare normalized phrase sets with the available references.
- **Questions.** Both methods receive the same SQuAD answer span for a controlled comparison. Report corpus SacreBLEU BLEU-4 (13a tokenization, exponential smoothing, 0–100), ROUGE-L, BERTScore, and the share of assessed questions verified. Cloze phrasing differs from SQuAD natural questions and the automatic reference scores reflect that difference. The app's end-to-end question generation starts from automatically ranked concepts.
- **Time and memory.** Each benchmark arm warms up on its first example before timing. Per-example latency excludes cold model loading. Loading measurements are stored separately in the run. CPU RSS is process memory immediately after each call and includes resident libraries and models. CUDA peak allocated memory includes the warm model and is reported only on CUDA. Timing includes CPU-side segmentation or generation preparation for each task. Record hardware and use the same device for like-for-like comparisons. The QA screen runs on CPU in the benchmark, with its own elapsed time.

The evaluation pages load measured rows from `results/<run>/run.json` and export CSV. Missing models, absent data and failed measurements appear in the run diagnostics. The output inspector shows the source, reference, and actual result. Full metrics and human ratings depend on completed experiments.

### Human review

The form samples outputs for 30 unique OpenStax sections, using the available models on each selected section. It samples up to 100 QA-checked SQuAD flashcards across verified and rejected groups, balancing verification status and rotating methods when data allow. Reviewer forms omit model identity and QA status. Use anonymous reviewer codes. Keep `human_key.json` with the coordinator.

| Rating | Anchor |
| --- | --- |
| 1 | Unacceptable. The material is substantially incorrect, unusable, or unclear for the criterion. |
| 2 | Major problems. Extensive repair or missing support. |
| 3 | Adequate. The main requirement is met with noticeable issues. |
| 4 | Good. Minor issues with the criterion. |
| 5 | Excellent. Consistently meets the criterion, with no material defect observed. |

For summaries, rate **faithfulness** against the source, **coverage** of central details, and **readability**. For questions, rate **fluency**, **answerability** given the source and expected answer, and **usefulness** for learning. Aggregate reviewer scores per item first, then average across items. Use the proportion of verified items whose mean usefulness is at least 4 for the 70% target. Compare answerability across verification groups and report group sample sizes. Forms and CLI aggregation both work with the Evaluation Results page. Human ratings require actual reviewers.

Research targets are higher ROUGE-L and BERTScore than both extractive baselines on both summary corpora, mean faithfulness at least 4.0, better automatic QG metrics for T5, higher human answerability for verified questions, and a verified usefulness proportion of at least 70%. Report actual measurements and discuss quality, speed, and memory against the zero-shot comparison, including when the targets are missed.

## Troubleshooting and limitations

- Use UTF-8 or BOM-marked UTF-16 TXT files. If a PDF has scanned or blank pages, inspect extraction warnings and run local OCR separately if needed. Complex layouts, diagrams, charts, and formulas may need manual review. The application targets English.
- Check missing-model status in the dashboard. The base-weight training download and the model export have different purposes. Downloaded base checkpoints need actual training and a complete export to appear as trained models. Optional KeyBERT and BERTScore require their own local weights.
- If inference runs out of GPU memory, set `$env:STUDY_DEVICE = "cpu"` and restart Streamlit. On the training side, reduce input length or use a compatible GPU. CPU training of full BART/T5 is slow.
- spaCy sentence boundaries and PDF margin detection are heuristic. On very large documents, TextRank can take time because it compares sentence pairs. Source-grounding helps inspection, and generated summaries can still contain factual errors. ROUGE and BERTScore measure reference agreement. Automatic QA and quiz matching can over-accept or reject answers, especially paraphrases and numerical variations.
- The arXiv representation includes corpus placeholders for mathematical and citation material. Article-prefix supervision and multi-chunk inference operate at different levels, which can hurt coverage and concision. A merged draft may exceed the second-pass budget. Large BERTScore inputs are subject to the embedding encoder's context limit.
- If no questions pass verification, review the extracted text, source concept choices, QA predictions, and task suitability. Adjust thresholds on validation examples before finalizing experiments.

# Deploy guide: Hugging Face and Streamlit Community Cloud

Written 2026-12-15 for Kenneth's laptop (Windows, PowerShell, conda env `studyflow`). The README has the short version; this is the step by step one. Budget about one hour the first time.

The deployed app has no GPU and very little memory, so it does not carry the model inside the GitHub repo. Instead:

1. The fine-tuned BART lives in a **private Hugging Face repo**.
2. The Streamlit app downloads it the first time someone picks BART, using a **read token** stored in the app's secrets.

## Before you start

- A Hugging Face account (huggingface.co).
- A Streamlit Community Cloud account (share.streamlit.io), signed in with GitHub.
- **Admin rights on the GitHub repo.** Streamlit Community Cloud only deploys repos where you have admin permission. The repo is `IchanHR/StudyFlow`, so either IchanHR deploys it, IchanHR gives your GitHub account admin access, or you fork the repo and deploy your fork. Decide this with the team first.
- The latest code is pushed to `main` (Streamlit deploys from GitHub, not from your laptop).

## Part 1: Put BART on Hugging Face

### 1.1 Create two tokens

On huggingface.co, open **Settings > Access Tokens**:

1. A **write** token, for uploading from your laptop. Name it `studyflow-upload`.
2. A **read** token, for the app. Name it `studyflow-app`. If you use a fine-grained token, give it read access to the repo you create in step 1.3 only.

Copy each token somewhere safe right away; Hugging Face shows it only once. Never paste a token into a file that git tracks.

### 1.2 Log in from the laptop

```powershell
cd "C:\Kenneth\BINUS\Semester 5\NLP\AOL\StudyFlow"
conda activate studyflow
huggingface-cli login
```

Paste the **write** token when asked. Answer `n` to adding it as a git credential.

If `huggingface-cli` is not found, use the env's copy directly:
`& "C:\Kenneth\Code\conda-envs\studyflow\Scripts\huggingface-cli.exe" login`.

### 1.3 Upload the model folder

Pick the repo name. Below it is `YOUR-HF-NAME/studyflow-bart-arxiv`; replace `YOUR-HF-NAME` with your Hugging Face username (or the team's organization).

```powershell
huggingface-cli upload YOUR-HF-NAME/studyflow-bart-arxiv models\bart-summary . --private
```

- Upload the **whole** `models\bart-summary` folder. The app checks `study_checkpoint.json`; without it, BART shows as "not available".
- `model.safetensors` is about 560 MB, so this takes a few minutes.
- Check on huggingface.co that the repo is **Private** and lists `model.safetensors`, `config.json`, `generation_config.json`, the tokenizer files and `study_checkpoint.json`.

### 1.4 Test the download on the laptop (do not skip)

This proves the app can fetch the model before you try it on the cloud.

1. Rename your local model so the app cannot use it:
   `Rename-Item models\bart-summary bart-summary-local`
2. Create `.env` from the example if you do not have one (`Copy-Item .env.example .env`), then set:
   ```
   STUDY_BART_REPO=YOUR-HF-NAME/studyflow-bart-arxiv
   HF_TOKEN=hf_your_READ_token
   ```
3. Run the app:
   ```powershell
   & "C:\Kenneth\Code\conda-envs\studyflow\python.exe" -m streamlit run app.py --server.address 127.0.0.1
   ```
4. Upload `fixtures\study_sample.txt`, open **Summarization** and pick BART. It should download (about a minute) and then summarize.
5. If it works, a fresh `models\bart-summary` now exists (downloaded). Delete `models\bart-summary-local` when you are happy, or keep it as a backup.

Common problems:
- **401 or "Repository not found":** wrong repo name, or the read token has no access to that repo.
- **"A completed bart training manifest is missing":** `study_checkpoint.json` was not uploaded.

## Part 2: Deploy on Streamlit Community Cloud

### 2.1 Create the app

1. Go to share.streamlit.io and click **Create app** (upper right).
2. Choose **Yup, I have an app**.
3. Repository: the StudyFlow repo (or your fork). Branch: `main`. Main file path: `app.py`.
4. App URL: pick a short subdomain, for example `studyflow-binus`.

### 2.2 Advanced settings (before deploying)

Click **Advanced settings**:

1. **Python version: 3.11.** The default is newer; the project is tested on 3.11.
2. **Secrets:** paste, with your real values, at the top level (no `[section]` line):
   ```toml
   STUDY_BART_REPO = "YOUR-HF-NAME/studyflow-bart-arxiv"
   HF_TOKEN = "hf_your_READ_token"
   ```
   Use the **read** token here, never the write token.
3. Click **Save**, then deploy.

### 2.3 Wait for the first build

The first build installs `requirements.txt`, including CPU-only PyTorch, and can take several minutes. Watch the log panel. When the app opens:

1. Upload `fixtures\study_sample.txt` and try **Lead-k** and **TextRank** first (instant, no model).
2. Then pick **BART**. The first BART use downloads the model (about 560 MB), so the first summary is slow. After that BART stays loaded until the app restarts.
3. Try a short real PDF last.

### 2.4 If something goes wrong

- **Build fails on a package:** read the last red lines of the log; most often a version pin. Fix in `requirements.txt`, push, and the app rebuilds.
- **App crashes or restarts during BART:** the memory limit (about 1 to 2.7 GB). Make sure only BART is used (DistilBART and T5 are research models and are not offered on the cloud), and avoid very long documents.
- **BART "not available":** check the secrets (top level, read token, exact repo name), then use **Reboot app** from the app menu so it reads them again.

### 2.5 Updating later

- Every push to `main` redeploys the app automatically.
- If you retrain BART, upload the new `models\bart-summary` to the same Hugging Face repo (step 1.3), then **Reboot app** so it downloads the new version.

## Safety checklist

- Tokens only in `.env` (ignored by git) and in Streamlit secrets. Never in code, README or commits.
- The Hugging Face repo stays **Private**.
- Uploaded documents are processed on Streamlit's servers; mention this in the presentation's ethics and privacy point.

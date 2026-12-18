# Clickbait vs. Reality — Streamlit App

Interactive NLP dashboard that evaluates a news headline and article body using:
1. **Clickbait proxy** — Fine-tuned `bert-base-uncased` regressor (`models/bert_teaser`).
2. **Content gap heuristic** — Top-5 sentence retrieval (`all-MiniLM-L6-v2`) scored with `cross-encoder/nli-deberta-v3-small`.
3. **Combined experimental score** — `40% clickbait proxy + 60% content gap heuristic`.

## Run Locally

```powershell
C:\Users\sunda\anaconda3\python.exe -m streamlit run d:\cap2\app.py
```

## Deploy to Streamlit Community Cloud

Because `models/bert_teaser/model.safetensors` is ~418 MB (above GitHub's 100 MB per-file limit), host the model weights on Hugging Face Hub and push only the lightweight app code to GitHub:

### 1. Upload `models/bert_teaser` to Hugging Face Hub
Run the helper script:

```powershell
C:\Users\sunda\anaconda3\python.exe d:\cap2\upload_model_to_hf.py
```

This creates a model repo (e.g. `<your-username>/clickbait-bert-teaser`) and uploads the tokenizer and `model.safetensors`.

### 2. Push App Files to GitHub
Create a GitHub repository containing:
- `app.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `.gitignore`
- `README.md`

*(You can push via Git after installing [Git for Windows](https://git-scm.com/download/win), or upload those files directly on GitHub.com.)*

### 3. Connect to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
2. Select your GitHub repository, branch, and main file path `app.py`.
3. Open **Advanced settings** and choose **Python 3.11** (or **3.12**).
4. In **App settings -> Secrets**, add:
   ```toml
   CLICKBAIT_MODEL_PATH = "<your-username>/clickbait-bert-teaser"
   ```
5. Click **Deploy**.

> **Note on cloud memory:** Loading `bert-base-uncased`, `all-MiniLM-L6-v2`, and `nli-deberta-v3-small` simultaneously uses roughly 1.2–1.5 GB RAM. If Streamlit Community Cloud's free tier hits memory limits, you can deploy the exact same `app.py` on **Hugging Face Spaces** (Docker/Streamlit SDK, 16 GB free RAM).

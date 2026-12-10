# Final Fake News Detection (Transformer + ONNX + Render)

Binary **Real vs. Fake** news classification framework comparing **DistilBERT**, **BERT**, and **RoBERTa**, paired with a lightweight **ONNX INT8 FastAPI** web application configured for **Render Free Tier (512 MB RAM)** deployment.

---

## Folder Structure

```text
Final-Fake-News-Detection/
├── app/
│   ├── __init__.py
│   ├── inference.py          # Lightweight ONNX Runtime + tokenizers predictor (no PyTorch)
│   ├── main.py               # FastAPI server & API routes
│   └── static/index.html     # Paper-themed web UI (Submit Article, Verdict, Benchmark)
├── src/
│   ├── __init__.py
│   ├── text_utils.py         # Shared cleaning & title+text formatting (strips Reuters tags)
│   ├── preprocess.py         # Cleans data/raw/Fake.csv & True.csv into stratified splits
│   ├── train_compare.py      # Fine-tunes & compares DistilBERT, BERT, RoBERTa
│   └── export_onnx.py        # Exports & INT8-quantizes model (~64 MB) for Render
├── data/
│   ├── raw/                  # Fake.csv & True.csv (local only, gitignored)
│   └── processed/            # train.csv, val.csv, test.csv, dataset_stats.json (gitignored)
├── artifacts/
│   ├── deploy/               # Quantized model_int8.onnx + tokenizer.json (committed for Render)
│   ├── models/               # Full PyTorch checkpoints (local only, gitignored)
│   └── results/              # model_comparison.json & comparison_table.md (committed)
├── requirements.txt          # Render lightweight runtime dependencies
├── requirements-train.txt    # Local training & ONNX export dependencies
├── render.yaml               # Render Web Service blueprint
└── .gitignore
```

---

## 1. Local Setup

```bash
cd Final-Fake-News-Detection
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
```

*(If you only want to run the web app with the already-exported ONNX model, `pip install -r requirements.txt` is enough.)*

---

## 2. How to Run Locally

### A. Start the Web App right away (uses `artifacts/deploy/model_int8.onnx`)
```bash
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### B. Re-run Preprocessing + Full 3-Model Training + ONNX Export
1. **Preprocess `data/raw/Fake.csv` & `data/raw/True.csv`:**
   ```bash
   python -m src.preprocess
   ```
2. **Train & compare DistilBERT, BERT, and RoBERTa** (uses Apple Silicon MPS / CUDA automatically):
   ```bash
   python -m src.train_compare --models distilbert bert roberta --epochs 2 --batch-size 16 --max-length 256
   ```
   *(Quick smoke test option: add `--max-train-samples 1000 --max-eval-samples 300`.)*
3. **Export quantized ONNX model for Render:**
   ```bash
   python -m src.export_onnx --checkpoint-dir artifacts/models/distilbert --deploy-dir artifacts/deploy
   ```

---

## 3. How to Upload to GitHub

`artifacts/deploy/model_int8.onnx` (~64 MB) and `artifacts/results/` are tracked so Render can serve immediately, while `.venv/`, `data/raw/`, `data/processed/`, and `artifacts/models/` are excluded in `.gitignore`.

```bash
cd Final-Fake-News-Detection
git init
git branch -M main
git add .
git status   # verify only code, deploy/, results/, render.yaml, requirements* are staged
git commit -m "Initial commit: Transformer Fake News Detection + ONNX Render app"
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

---

## 4. How to Deploy on Render

1. Push the `Final-Fake-News-Detection` folder as the repository root on GitHub.
2. Log in to [Render](https://render.com) → **New +** → **Blueprint** (or **Web Service**).
3. Connect your GitHub repository:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
   - **Plan:** `Free` (512 MB RAM works out of the box with `onnxruntime` + `model_int8.onnx`).
4. Once live, open your Render URL (`https://<service-name>.onrender.com`).

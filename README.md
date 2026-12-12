# NeuralTrace
## Interactive Neural Network Visualization, Prediction Analysis & Explainable AI Platform

**NeuralTrace — See How AI Processes, Predicts, and Generates.**

NeuralTrace is an offline-first AI research and model inspection laboratory built with **FastAPI + PyTorch + Hugging Face Transformers** on the backend and **React + React Flow + Recharts** on the frontend. It runs real local language models (`Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct`), streams token-by-token generation, extracts real hidden states, attention matrices, logits, and gradient-based input attributions, and supports multi-model comparisons.

---

## Project Structure

```
neuraltrace/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint & lifespan model auto-load
│   │   ├── config.py                # Environment-driven configuration & model registry
│   │   ├── api/                     # REST & SSE endpoints (models, chat, inference, analysis, comparison)
│   │   ├── engine/                  # ModelManager, PredictionEngine, Activation/Attention/Comparison engines
│   │   ├── analysis/                # Probability, Layer, Token, Attribution & Metrics analyzers
│   │   ├── schemas/                 # Pydantic request/response schemas
│   │   ├── training/                # Separated LoRA/QLoRA fine-tuning schema scaffold
│   │   └── utils/                   # Offline model loader & RAM/VRAM monitor
│   ├── download_models.py           # Offline model weight downloader
│   ├── verify_model.py              # 10-point offline model & tensor verification suite
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/              # Navbar, Left Controls, Chat, React Flow NN, Recharts Predictions, Heatmap, Explainability
│   │   ├── pages/                   # Dashboard, ModelLab, Comparison, Settings
│   │   ├── services/                # REST + SSE client
│   │   └── styles/                  # Clean light-theme AI research UI CSS
│   ├── package.json
│   └── vite.config.js
└── models/                          # Locally persisted pretrained model weights & tokenizers
```

---

## Setup & Installation

### 1. Backend Setup (Python 3.11+)

```powershell
cd backend
python -m venv --system-site-packages .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download Local Offline Models (One-Time Setup)

```powershell
.\.venv\Scripts\python.exe download_models.py Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct
```

### 3. Verify Offline Model & Tensor Extraction

```powershell
.\.venv\Scripts\python.exe verify_model.py --model Qwen/Qwen2.5-1.5B-Instruct
```

### 4. Frontend Setup (Node.js 18+)

```powershell
cd ..\frontend
npm install
```

---

## Running NeuralTrace

### Start Backend API Server

```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

### Start Frontend Dashboard

```powershell
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser.

---

## Optional Ollama Integration

If an Ollama daemon is running locally at `http://127.0.0.1:11434`, NeuralTrace automatically lists its models alongside Transformers models. Because Ollama's standard `/api/chat` endpoint does not expose hidden states, attention weights, or full vocabulary logits, NeuralTrace explicitly marks internal tensor panels as unavailable for Ollama models and directs users to the PyTorch/Transformers runtime for deep inspection.

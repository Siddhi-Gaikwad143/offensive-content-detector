# 🛡️ Real-Time Offensive Content Detection System

A full-stack system that analyses text for offensive content using two methods:
1. **Keyword filtering** – instant, rule-based
2. **`unitary/toxic-bert`** – HuggingFace transformer model for nuanced detection

---

## 📁 Folder Structure

```
offensive-content-detector/
├── backend/
│   ├── __init__.py
│   ├── main.py          # FastAPI app & routes
│   ├── detector.py      # Keyword + transformer detection logic
│   └── logger.py        # JSON-based request logger
├── frontend/
│   └── app.py           # Streamlit dashboard
├── data/
│   └── logs.json        # Auto-created; stores all detection logs
├── models/
│   └── README.md        # Notes on model caching
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1 · Prerequisites

- Python **3.10 or 3.11** recommended
- `pip` up to date: `pip install --upgrade pip`
- Internet connection (first run downloads the ~440 MB toxic-bert model)

### 2 · Clone / copy the project

```bash
cd your-workspace
# (place the project folder here)
cd offensive-content-detector
```

### 3 · (Optional but recommended) Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4 · Install dependencies

```bash
pip install -r requirements.txt
```

> **CPU-only machines:** the default `torch` in `requirements.txt` is the standard
> pip build which works on CPU. Inference will be a few seconds per request.
>
> **GPU machines:** replace the torch line with the appropriate CUDA wheel from
> https://pytorch.org/get-started/locally/

---

## 🚀 Running the Project

Open **two terminals** (both with the virtual environment activated).

### Terminal 1 – Start the Backend

```bash
cd offensive-content-detector/backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

The first `/detect` call that reaches the transformer path will print:
```
[detector] Loading transformer model (first call – may take a moment)…
[detector] Model loaded.
```

### Terminal 2 – Start the Frontend

```bash
cd offensive-content-detector/frontend
streamlit run app.py
```

Streamlit will open the dashboard automatically at:  
**http://localhost:8501**

---

## 🔌 API Reference

| Method | Endpoint   | Description                      |
|--------|------------|----------------------------------|
| POST   | `/detect`  | Analyse text for offensive content |
| GET    | `/logs`    | Return all logged detections     |
| GET    | `/stats`   | Return summary statistics        |

### POST /detect

**Request body (JSON):**
```json
{ "text": "You are such an idiot!" }
```

**Response:**
```json
{
  "text": "You are such an idiot!",
  "result": "Offensive",
  "method": "keyword",
  "confidence": 0.7088
}
```

---

## 🧪 Quick Test (curl)

```bash
# Safe
curl -X POST http://localhost:8000/detect \
     -H "Content-Type: application/json" \
     -d '{"text": "I love sunny days and coffee."}'

# Offensive
curl -X POST http://localhost:8000/detect \
     -H "Content-Type: application/json" \
     -d '{"text": "You are a complete idiot and I hate you."}'
```

---

## 📝 Notes

- All requests are logged to `data/logs.json` automatically.
- The keyword filter catches obvious cases instantly; the transformer handles subtle ones.
- The Streamlit dashboard auto-refreshes when you toggle "Auto-refresh" at the bottom.
- To reset logs: delete or empty `data/logs.json` (replace contents with `[]`).

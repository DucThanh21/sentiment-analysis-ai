# Deployment Guide

This document provides a complete deployment workflow for both Streamlit UI and FastAPI backend.

## 1. Pre-deployment checklist

- Python version: 3.12
- Install dependencies:

```bash
pip install -r requirements.txt
```

- Verify local run:

```bash
uvicorn api.main:app --reload --port 8011
streamlit run app/streamlit_app.py --server.port 8501
```

- Verify API endpoints:
  - `GET /health`
  - `POST /predict`
  - `POST /explain`

## 2. Deploy Streamlit (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app from your GitHub repository.
4. Configure:
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
5. Deploy and open the generated app URL.

Notes:
- If startup fails due to dependencies, confirm versions in `requirements.txt` are unchanged.
- Replace `assets/demo.gif` with a real demo recording after final UI polish.

## 3. Deploy FastAPI (Render)

1. In Render, create a new Web Service from GitHub.
2. Runtime: Python.
3. Build command:

```bash
pip install -r requirements.txt
```

4. Start command:

```bash
uvicorn api.main:app --host 0.0.0.0 --port $PORT
```

5. Environment variable (recommended):
   - `PYTHONPATH=.`

## 4. Optional: single-platform deployment strategy

If you only need one public URL for demo:
- Deploy Streamlit only and call API logic in-process (already implemented via local imports).

If you need scalable backend:
- Deploy Streamlit and FastAPI separately.
- Point Streamlit requests to the deployed FastAPI endpoint.

## 5. Troubleshooting

- `ModuleNotFoundError` for chart stack (`rpds`, `jsonschema`, `altair`):
  - Reinstall from pinned `requirements.txt`.
- Port already in use (`WinError 10048`):
  - Change local port (for example 8012).
- API import error (`No module named 'api'`):
  - Run commands from project root or set `PYTHONPATH=.`.

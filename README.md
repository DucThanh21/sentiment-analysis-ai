# Sentiment Analysis AI

Production-ready sentiment analysis project built with PyTorch + DistilBERT, including:

- training pipeline on IMDB
- FastAPI prediction/explain endpoints
- Streamlit interactive demo
- Vietnamese input quality validation

## Demo GIF

![Streamlit Demo](assets/demo.gif)

If the GIF does not render on your branch yet, add your demo file at `assets/demo.gif`.

## Project Overview

The project fine-tunes `distilbert-base-uncased` for sentiment classification and exposes two product surfaces:

- Web app: Streamlit UI with highlighted sentiment words, confidence chart, and trend history
- Backend API: FastAPI endpoints for prediction and token-level explainability

## Features

- DistilBERT fine-tuning using PyTorch and Transformers
- IMDB dataset loading from Hugging Face Datasets
- Multi-label output for product UI:
	- Positive 😍
	- Neutral 😐
	- Negative 😡
- Explain endpoint with token-level attribution (mask occlusion)
- Vietnamese quality gate:
	- requires Vietnamese diacritics
	- blocks teen-code and abbreviations
	- asks for complete sentences

## Model

- Base model: `distilbert-base-uncased`
- Tokenizer: `DistilBertTokenizer`
- Classification head: `DistilBertForSequenceClassification(num_labels=2)`

## Dataset

- Source: IMDB Dataset
- Loader: Hugging Face Datasets
- Command path: implemented in `src/dataset/dataset.py`

## Training Pipeline

```text
Raw Text
	-> Preprocessing
	-> Tokenizer (DistilBERT)
	-> Model Training (GPU/CUDA)
	-> Evaluation
	-> Save Model (.pth + HF artifacts)
	-> Inference
	-> Streamlit / API
```

Training config:

- Optimizer: AdamW
- Loss: CrossEntropyLoss
- Device: CUDA (required by current training config)

## Results

- Accuracy: 0.9105
- F1: 0.9108

Example prediction:

```json
{
	"label": "Positive 😍",
	"sentiment": "positive",
	"confidence": 0.9939
}
```

## Project Structure

```text
sentiment-analysis-ai/
├── api/
│   └── main.py
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── logs/
│   └── models/
├── src/
│   ├── dataset/
│   ├── inference/
│   ├── training/
│   └── utils/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run Locally

Train model:

```bash
python -m src.training.train
```

Start API:

```bash
uvicorn api.main:app --reload --port 8011
```

Start Streamlit:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

## API Usage (FastAPI)

Health:

```http
GET /health
```

Predict:

```http
POST /predict
Content-Type: application/json

{
	"text": "This movie was amazing and deeply moving."
}
```

Explain (token-level attribution):

```http
POST /explain
Content-Type: application/json

{
	"text": "This movie is amazing, cool and fantastic."
}
```

## Runnable Checklist

- `pip install -r requirements.txt` runs without dependency conflicts
- `python -m src.training.train` completes and saves model artifacts
- `uvicorn api.main:app --reload --port 8011` starts successfully
- `GET /health` returns 200
- `POST /predict` returns label + confidence + reason
- `POST /explain` returns token attributions
- `streamlit run app/streamlit_app.py --server.port 8501` renders charts and history

## Deployment Guide

### Deploy Streamlit (Community Cloud)

1. Push project to GitHub.
2. Open Streamlit Community Cloud.
3. Create new app from repo.
4. Set entrypoint to `app/streamlit_app.py`.
5. Deploy.

### Deploy FastAPI (Render)

1. Create a new Web Service from your GitHub repo.
2. Runtime: Python.
3. Build command:

```bash
pip install -r requirements.txt
```

4. Start command:

```bash
uvicorn api.main:app --host 0.0.0.0 --port $PORT
```

5. Add environment variable `PYTHONPATH=.` if needed by your platform.

## Repository Metadata Suggestions

- Repository name: `sentiment-analysis-ai`
- Description: `Production-ready Sentiment Analysis AI using PyTorch + DistilBERT with Streamlit demo, FastAPI API, explainability, and Vietnamese input validation.`
- Commit message: `chore: prepare production-ready repo structure, docs, dependencies, and deployment guide`

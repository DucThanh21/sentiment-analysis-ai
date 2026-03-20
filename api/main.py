from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.inference.predict import explain_sentiment, predict_sentiment

app = FastAPI(title="Sentiment Analysis API", version="0.1.0")


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    sentiment: str
    confidence: float
    scores: dict[str, float]
    reason: str
    keyword_hits: list[dict[str, str]]


class ExplainResponse(BaseModel):
    prediction: PredictResponse
    attribution_method: str
    target_class: str
    token_attributions: list[dict[str, object]]
    top_support_tokens: list[dict[str, object]]
    top_oppose_tokens: list[dict[str, object]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        return predict_sentiment(request.text)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


@app.post("/explain", response_model=ExplainResponse)
def explain(request: PredictRequest) -> ExplainResponse:
    try:
        return explain_sentiment(request.text)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

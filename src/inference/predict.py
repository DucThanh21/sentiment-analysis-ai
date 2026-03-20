"""Inference utilities using DistilBERT sentiment classifier."""

from functools import lru_cache
from pathlib import Path
import re
from typing import Dict, List, Tuple

import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

MODEL_NAME = "distilbert-base-uncased"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "distilbert-imdb"
PTH_FILE = MODEL_DIR / "model.pth"
NEUTRAL_GAP_THRESHOLD = 0.15
TEEN_CODE_TOKENS = {
    "ko",
    "k",
    "hok",
    "khum",
    "dc",
    "đc",
    "j",
    "z",
    "ntn",
    "cx",
    "thik",
    "mik",
    "mk",
    "bik",
    "bt",
    "r",
    "vs",
    "vl",
    "vkl",
}

VIETNAMESE_ABBREVIATIONS = {
    "k": "không",
    "ko": "không",
    "khum": "không",
    "hok": "không",
    "dc": "được",
    "đc": "được",
    "ntn": "như thế nào",
    "cx": "cũng",
    "mik": "mình",
    "mk": "mình",
    "bik": "biết",
    "bt": "biết",
    "r": "rồi",
    "vs": "với",
}

VIETNAMESE_MARKERS = {
    "phim",
    "toi",
    "tôi",
    "ban",
    "bạn",
    "rat",
    "rất",
    "khong",
    "không",
    "cam",
    "tuyệt",
    "tệ",
    "hay",
    "dở",
    "cảm",
    "xuc",
    "xúc",
    "noi",
    "nội",
    "dung",
    "dung",
}

POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "beautiful",
    "brilliant",
    "cool",
    "excellent",
    "fantastic",
    "good",
    "great",
    "happy",
    "impressive",
    "love",
    "loved",
    "nice",
    "outstanding",
    "perfect",
    "superb",
    "wonderful",
    "hay",
    "tuyet",
    "tuyệt",
    "tuyệtvời",
    "tuyệt_vời",
    "đỉnh",
    "dinh",
    "xuất",
    "xuat",
    "sắc",
    "sac",
    "ấn",
    "an",
    "tượng",
    "tuong",
}

NEGATIVE_WORDS = {
    "awful",
    "bad",
    "boring",
    "disappointed",
    "disappointing",
    "hate",
    "hated",
    "horrible",
    "poor",
    "terrible",
    "ugly",
    "worst",
    "te",
    "tệ",
    "dở",
    "do",
    "chán",
    "chan",
    "tồi",
    "toi",
    "thất",
    "that",
    "vọng",
    "vong",
}


@lru_cache(maxsize=1)
def _load_artifacts():
    if MODEL_DIR.exists():
        tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
        model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=2)
    else:
        tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
        model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    if PTH_FILE.exists():
        try:
            state_dict = torch.load(PTH_FILE, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(PTH_FILE, map_location="cpu")
        model.load_state_dict(state_dict)

    model.eval()
    return tokenizer, model


def validate_text_quality(text: str) -> Dict[str, object]:
    cleaned = text.strip()
    if not cleaned:
        return {"valid": False, "message": "Vui lòng nhập nội dung văn bản để dự đoán."}

    tokens = re.findall(r"\b[\w']+\b", cleaned.lower())
    teen_hits = sorted({t for t in tokens if t in TEEN_CODE_TOKENS})
    abbreviation_hits = sorted({t for t in tokens if t in VIETNAMESE_ABBREVIATIONS})

    has_vietnamese_char = re.search(r"[ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ]", cleaned.lower()) is not None
    has_vietnamese_marker = any(token in VIETNAMESE_MARKERS for token in tokens)
    likely_vietnamese = has_vietnamese_char or has_vietnamese_marker

    if teen_hits:
        return {
            "valid": False,
            "message": "Vui lòng không dùng teen code (ví dụ: " + ", ".join(teen_hits) + ") và ghi đầy đủ chữ.",
        }

    if abbreviation_hits:
        suggestions = ", ".join(
            f"{abbr} -> {VIETNAMESE_ABBREVIATIONS[abbr]}" for abbr in abbreviation_hits[:5]
        )
        return {
            "valid": False,
            "message": "Vui lòng không viết tắt tiếng Việt. Gợi ý thay thế: " + suggestions + ".",
        }

    if likely_vietnamese and not has_vietnamese_char:
        return {
            "valid": False,
            "message": "Vui lòng nhập tiếng Việt có dấu và ghi đủ chữ để hệ thống nhận diện chính xác.",
        }

    if likely_vietnamese and len(tokens) < 5:
        return {
            "valid": False,
            "message": "Vui lòng nhập câu tiếng Việt đầy đủ hơn (tối thiểu 5 từ) để nhận diện chính xác.",
        }

    short_ratio = 0.0
    if tokens:
        short_ratio = sum(1 for token in tokens if len(token) <= 2) / len(tokens)
    if likely_vietnamese and short_ratio > 0.45:
        return {
            "valid": False,
            "message": "Văn bản có quá nhiều từ viết tắt. Vui lòng ghi đầy đủ chữ, không viết tắt/teen code.",
        }

    return {"valid": True, "message": "ok"}


def _score_binary_sentiment(text: str) -> Tuple[float, float]:
    tokenizer, model = _load_artifacts()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=1)[0]
    return float(probs[1].item()), float(probs[0].item())


def _extract_keyword_hits(text: str) -> List[Dict[str, str]]:
    words = re.findall(r"\b[\w']+\b", text.lower())
    hits: List[Dict[str, str]] = []
    for word in words:
        if word in POSITIVE_WORDS:
            hits.append({"word": word, "polarity": "positive"})
        elif word in NEGATIVE_WORDS:
            hits.append({"word": word, "polarity": "negative"})
    return hits


def _build_reason(hits: List[Dict[str, str]], label: str, confidence: float) -> str:
    pos_words = sorted({h["word"] for h in hits if h["polarity"] == "positive"})
    neg_words = sorted({h["word"] for h in hits if h["polarity"] == "negative"})

    if pos_words and not neg_words:
        sample = ", ".join(f'"{w}"' for w in pos_words[:3])
        return f"Reason: words like {sample} indicate positive sentiment."

    if neg_words and not pos_words:
        sample = ", ".join(f'"{w}"' for w in neg_words[:3])
        return f"Reason: words like {sample} indicate negative sentiment."

    if pos_words and neg_words:
        return "Reason: mixed positive and negative keywords were detected, so sentiment is balanced."

    if label == "neutral":
        return "Reason: no strong sentiment keywords found and model confidence gap is small."

    return f"Reason: model confidence supports {label} sentiment ({confidence:.2%})."


def predict_sentiment(text: str) -> Dict[str, object]:
    """Run sentiment prediction and return tri-label result + explanation."""
    quality = validate_text_quality(text)
    if not quality["valid"]:
        raise ValueError(str(quality["message"]))

    positive_score, negative_score = _score_binary_sentiment(text)
    gap = abs(positive_score - negative_score)
    neutral_score = max(0.0, 1.0 - gap)
    hits = _extract_keyword_hits(text)
    has_pos_hits = any(h["polarity"] == "positive" for h in hits)
    has_neg_hits = any(h["polarity"] == "negative" for h in hits)
    mixed_hits = has_pos_hits and has_neg_hits

    if gap < NEUTRAL_GAP_THRESHOLD or (mixed_hits and gap < 0.40):
        sentiment = "neutral"
        label = "Neutral 😐"
        confidence = neutral_score
    elif positive_score >= negative_score:
        sentiment = "positive"
        label = "Positive 😍"
        confidence = positive_score
    else:
        sentiment = "negative"
        label = "Negative 😡"
        confidence = negative_score

    reason = _build_reason(hits, sentiment, confidence)

    return {
        "label": label,
        "sentiment": sentiment,
        "confidence": confidence,
        "scores": {
            "positive": positive_score,
            "neutral": neutral_score,
            "negative": negative_score,
        },
        "reason": reason,
        "keyword_hits": hits,
    }


def explain_sentiment(text: str, max_tokens: int = 40) -> Dict[str, object]:
    """Return prediction plus token-level attribution scores using mask occlusion."""
    prediction = predict_sentiment(text)
    tokenizer, model = _load_artifacts()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)

    with torch.no_grad():
        baseline_logits = model(**encoded).logits[0]
        baseline_probs = torch.softmax(baseline_logits, dim=0)

    target_class = 1 if prediction["sentiment"] == "positive" else 0
    base_target_prob = float(baseline_probs[target_class].item())

    input_ids = encoded["input_ids"][0]
    attention_mask = encoded["attention_mask"][0]
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    mask_id = tokenizer.mask_token_id

    attributions: List[Dict[str, object]] = []
    upper_bound = min(len(tokens) - 1, max_tokens + 1)

    for idx in range(1, upper_bound):
        if attention_mask[idx].item() == 0:
            break
        token = tokens[idx]
        if token in {"[SEP]", "[PAD]"}:
            break

        perturbed_ids = input_ids.clone()
        perturbed_ids[idx] = mask_id

        with torch.no_grad():
            perturbed_logits = model(
                input_ids=perturbed_ids.unsqueeze(0),
                attention_mask=attention_mask.unsqueeze(0),
            ).logits[0]
            perturbed_probs = torch.softmax(perturbed_logits, dim=0)

        perturbed_target = float(perturbed_probs[target_class].item())
        contribution = base_target_prob - perturbed_target
        attributions.append(
            {
                "token": token,
                "contribution": contribution,
                "impact": "support" if contribution >= 0 else "oppose",
            }
        )

    top_support = sorted(
        [item for item in attributions if item["contribution"] >= 0],
        key=lambda item: float(item["contribution"]),
        reverse=True,
    )[:8]
    top_oppose = sorted(
        [item for item in attributions if item["contribution"] < 0],
        key=lambda item: float(item["contribution"]),
    )[:8]

    return {
        "prediction": prediction,
        "attribution_method": "mask-occlusion",
        "target_class": prediction["sentiment"],
        "token_attributions": attributions,
        "top_support_tokens": top_support,
        "top_oppose_tokens": top_oppose,
    }


if __name__ == "__main__":
    sample = "This movie was excellent and emotional."
    print(f"Input: {sample}")
    print(f"Prediction: {predict_sentiment(sample)}")

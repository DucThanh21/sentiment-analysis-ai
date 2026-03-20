import re

import pandas as pd
import streamlit as st

from src.inference.predict import predict_sentiment, validate_text_quality

st.set_page_config(page_title="Sentiment Analysis AI", page_icon="🧠", layout="centered")
st.title("Sentiment Analysis AI")
st.write("Demo app for sentiment prediction.")
st.caption("Lưu ý tiếng Việt: vui lòng nhập có dấu, ghi đầy đủ chữ và không dùng teen code/từ viết tắt.")


def render_highlighted_text(text: str, keyword_hits: list[dict[str, str]]) -> str:
    polarity_map = {item["word"]: item["polarity"] for item in keyword_hits}
    if not polarity_map:
        return text

    sorted_words = sorted(polarity_map.keys(), key=len, reverse=True)
    pattern = r"\\b(" + "|".join(re.escape(w) for w in sorted_words) + r")\\b"

    def replace_match(match: re.Match[str]) -> str:
        original = match.group(0)
        polarity = polarity_map.get(original.lower(), "neutral")
        if polarity == "positive":
            color = "#16a34a"
        elif polarity == "negative":
            color = "#dc2626"
        else:
            color = "#6b7280"
        return f'<span style="color:{color};font-weight:700;">{original}</span>'

    highlighted = re.sub(pattern, replace_match, text, flags=re.IGNORECASE)
    return highlighted.replace("\n", "<br>")


user_text = st.text_area("Enter text", placeholder="Type your sentence here...")

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if st.button("Predict"):
    if user_text.strip():
        quality = validate_text_quality(user_text)
        if not quality["valid"]:
            st.error(str(quality["message"]))
            st.stop()

        result = predict_sentiment(user_text)
        sentiment = result["sentiment"]
        if sentiment == "positive":
            st.markdown(f"### <span style='color:#16a34a;'>{result['label']}</span>", unsafe_allow_html=True)
        elif sentiment == "negative":
            st.markdown(f"### <span style='color:#dc2626;'>{result['label']}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"### <span style='color:#6b7280;'>{result['label']}</span>", unsafe_allow_html=True)

        st.info(f"Confidence: {result['confidence']:.4f}")
        st.write(result["reason"])

        st.markdown("**Highlighted text**")
        highlighted_html = render_highlighted_text(user_text, result["keyword_hits"])
        st.markdown(highlighted_html, unsafe_allow_html=True)

        scores = result["scores"]
        chart_df = pd.DataFrame(
            {
                "Label": ["Positive 😍", "Neutral 😐", "Negative 😡"],
                "Confidence": [scores["positive"], scores["neutral"], scores["negative"]],
            }
        ).set_index("Label")
        st.markdown("**Confidence by label**")
        st.bar_chart(chart_df)

        history = st.session_state["prediction_history"]
        history.append(
            {
                "step": len(history) + 1,
                "positive": scores["positive"],
                "neutral": scores["neutral"],
                "negative": scores["negative"],
                "label": result["label"],
            }
        )

        history_df = pd.DataFrame(history)
        st.markdown("**Trend history (confidence over predictions)**")
        st.line_chart(history_df.set_index("step")[["positive", "neutral", "negative"]])
        st.dataframe(history_df.tail(10), use_container_width=True)
    else:
        st.warning("Please enter some text.")

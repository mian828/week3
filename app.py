
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
DATA_PATH = ROOT / "data" / "reviews.csv"

st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="💬", layout="wide")
st.title("💬 AI-Powered Sentiment Analysis")
st.caption("Analyze customer reviews with NLP, TF-IDF, and Logistic Regression.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Trained model not found. Run: python -m src.train_model")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()
st.subheader("Analyze a review")
review = st.text_area("Enter a sentence or customer review", height=140,
                      placeholder="Example: I absolutely love this product. The quality is excellent!")
c1, c2 = st.columns([1, 5])
with c1:
    analyze = st.button("Analyze Sentiment", type="primary", use_container_width=True)
with c2:
    if st.button("Clear"):
        st.rerun()

if analyze:
    if not review.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        cleaned = clean_text(review)
        prediction = model.predict([cleaned])[0]
        probabilities = model.predict_proba([cleaned])[0]
        classes = list(model.classes_)
        confidence = float(probabilities[classes.index(prediction)]) * 100
        st.markdown("**Submitted text**")
        st.info(review)
        if prediction == "positive":
            st.success(f"Predicted sentiment: POSITIVE")
            st.write("The review contains language the model has learned to associate with positive feedback.")
        else:
            st.error(f"Predicted sentiment: NEGATIVE")
            st.write("The review contains language the model has learned to associate with negative feedback.")



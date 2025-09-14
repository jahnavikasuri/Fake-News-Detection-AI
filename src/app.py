# src/app.py
import streamlit as st
import joblib
import os
import numpy as np

@st.cache_resource
def load_model(path='models/fake_news_pipeline.joblib'):
    if not os.path.exists(path):
        st.error(f"Model not found at {path}. Run the training script first.")
        return None
    data = joblib.load(path)
    return data['pipeline'], data['label_encoder']

st.title("Fake News Detector (TF-IDF + LogisticRegression)")
st.write("Paste an article or a headline below and press Predict.")

model_data = load_model()
if model_data is None:
    st.stop()

pipeline, le = model_data

text = st.text_area("Article / Headline", height=200)
if st.button("Predict"):
    if not text.strip():
        st.warning("Please paste some text to classify.")
    else:
        pred = pipeline.predict([text])[0]
        label = le.inverse_transform([pred])[0]
        st.write("**Prediction:**", label)
        # show class probabilities if available
        try:
            probs = pipeline.predict_proba([text])[0]
            for cls, p in zip(le.classes_, probs):
                st.write(f"- {cls}: {p:.3f}")
        except Exception:
            st.write("Model doesn't provide probability estimates.")

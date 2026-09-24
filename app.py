import re

import gradio as gr
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "trained_models"

# ---------------- PREPROCESSING (must match training) ----------------
def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------- LOAD MODELS ONCE ----------------
CLASSICAL_MODELS = {
    "Logistic Regression": joblib.load(f"{MODEL_DIR}/model_LogisticRegression.joblib"),
    "Naive Bayes": joblib.load(f"{MODEL_DIR}/model_NaiveBayes.joblib"),
    "SVM": joblib.load(f"{MODEL_DIR}/model_SVM.joblib"),
    "Random Forest": joblib.load(f"{MODEL_DIR}/model_RandomForest.joblib"),
}

NEURAL_NET = None
NN_TFIDF = None
try:
    import tensorflow as tf

    NEURAL_NET = tf.keras.models.load_model(f"{MODEL_DIR}/model_neural_net.keras")
    NN_TFIDF = joblib.load(f"{MODEL_DIR}/tfidf_vectorizer.joblib")
except Exception as exc:  # pragma: no cover - optional dependency
    print(f"Neural Network model unavailable ({exc}); it will be hidden from the dropdown.")

DISTILBERT_TOKENIZER = None
DISTILBERT_MODEL = None
try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    DISTILBERT_TOKENIZER = AutoTokenizer.from_pretrained(f"{MODEL_DIR}/distilbert_fake_news_final")
    DISTILBERT_MODEL = AutoModelForSequenceClassification.from_pretrained(
        f"{MODEL_DIR}/distilbert_fake_news_final"
    )
except Exception as exc:  # pragma: no cover - optional dependency
    print(f"DistilBERT model unavailable ({exc}); it will be hidden from the dropdown.")

AVAILABLE_MODELS = list(CLASSICAL_MODELS.keys())
if NEURAL_NET is not None:
    AVAILABLE_MODELS.append("Neural Network")
if DISTILBERT_MODEL is not None:
    AVAILABLE_MODELS.append("DistilBERT")


# ---------------- PREDICTION FUNCTION ----------------
def predict_news(text, model_name):
    if not text or not text.strip():
        return "Please enter some text to analyze."

    cleaned = clean_text(text)

    if model_name in CLASSICAL_MODELS:
        model = CLASSICAL_MODELS[model_name]
        pred = model.predict([cleaned])[0]
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba([cleaned])[0][pred]

    elif model_name == "Neural Network":
        vec = NN_TFIDF.transform([cleaned]).toarray()
        prob_fake = float(NEURAL_NET.predict(vec, verbose=0).ravel()[0])
        pred = int(prob_fake >= 0.5)
        prob = prob_fake if pred == 1 else 1 - prob_fake

    elif model_name == "DistilBERT":
        import torch

        inputs = DISTILBERT_TOKENIZER(
            text, return_tensors="pt", truncation=True, padding=True, max_length=256
        )
        with torch.no_grad():
            outputs = DISTILBERT_MODEL(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            prob = float(probs[pred].item())

    else:
        return f"Unknown model: {model_name}"

    label = "FAKE NEWS ❌" if pred == 1 else "REAL NEWS ✅"
    if prob is not None:
        return f"Model: {model_name}\n\n{label}\nConfidence: {prob:.2f}"
    return f"Model: {model_name}\n\n{label}"


# ---------------- UI ----------------
demo = gr.Interface(
    fn=predict_news,
    inputs=[
        gr.Textbox(lines=7, placeholder="Paste a news article here..."),
        gr.Dropdown(AVAILABLE_MODELS, value=AVAILABLE_MODELS[0], label="Choose model"),
    ],
    outputs="text",
    title="Fake News Detector (Multiple Models)",
    description="Paste a news article and choose which trained model to use for the prediction.",
)

if __name__ == "__main__":
    demo.launch()

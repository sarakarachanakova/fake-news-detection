# ========================================
# EXTERNAL EVALUATION ON LLMFake (no retraining)
# ========================================
# Loads the already trained models from trained_models/ and evaluates them on
# the LLMFake dataset (Chen & Shu, ICLR 2024,
# https://github.com/llm-misinformation/llm-misinformation), PolitiFact and
# GossipCop paraphrase files. Each story is tested in two versions:
#   human - the original human-written texts (real and fake);
#   ai    - the same set, but every fake story is replaced by its ChatGPT
#           (gpt-3.5-turbo) paraphrase. LLMFake rewrites only the fake news, so the
#           real stories are (near) identical in both versions.
# Nothing is trained or fine-tuned here.
#
# Step 0 re-evaluates every model on the original news.csv test split, so the
# numbers can be checked against the report before the external test.
#
# Run with the evaluation environment (TensorFlow + PyTorch, Python 3.9-3.12),
# see requirements-eval.txt:
#   venv-eval/bin/python evaluate_external.py
# Outputs go to results/.

import math
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
MODELS_DIR = "trained_models"
EXTERNAL_DIR = "data/external/llmfake"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

EXTERNAL_FILES = {
    "PolitiFact": f"{EXTERNAL_DIR}/politifact_paraphrase_chatgpt.csv",
    "GossipCop": f"{EXTERNAL_DIR}/gossipcop_paraphrase_chatgpt.csv",
}


# ---------------- Preprocessing (identical to train.py / app.py) ----------------
def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------- Load models ----------------
def build_neural_net():
    """Rebuild the architecture from train.py and load the saved weights.

    The .keras file was written by a newer Keras whose layer configs contain keys
    (e.g. quantization_config) that the last Keras available for Intel macOS cannot
    parse, so only the weights are read from it. The step 0 check confirms the result.
    """
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.regularizers import l2

    model = Sequential([
        Input(shape=(30000,)),
        Dense(1024, activation="relu", kernel_regularizer=l2(1e-5)), BatchNormalization(), Dropout(0.5),
        Dense(512, activation="relu", kernel_regularizer=l2(1e-5)), BatchNormalization(), Dropout(0.4),
        Dense(256, activation="relu", kernel_regularizer=l2(1e-5)), BatchNormalization(), Dropout(0.3),
        Dense(128, activation="relu"), BatchNormalization(), Dropout(0.3),
        Dense(64, activation="relu"), Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.load_weights(f"{MODELS_DIR}/model_neural_net.keras")
    return model


def load_models():
    models = {}
    for name in ["NaiveBayes", "LogisticRegression", "SVM", "RandomForest"]:
        pipe = joblib.load(f"{MODELS_DIR}/model_{name}.joblib")
        models[name] = lambda texts, p=pipe: p.predict(texts)

    nn = build_neural_net()
    nn_tfidf = joblib.load(f"{MODELS_DIR}/tfidf_vectorizer.joblib")

    def predict_nn(texts):
        probs = []
        for i in range(0, len(texts), 256):
            vec = nn_tfidf.transform(texts[i : i + 256]).toarray().astype(np.float32)
            probs.append(nn.predict(vec, verbose=0).ravel())
        return (np.concatenate(probs) >= 0.5).astype(int)

    models["NeuralNetwork"] = predict_nn

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bert_dir = f"{MODELS_DIR}/distilbert_fake_news_final"
    tokenizer = AutoTokenizer.from_pretrained(bert_dir)
    bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).eval()

    def predict_bert(texts):
        # Same input as during training: cleaned text, max_length = 128.
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tokenizer(list(texts[i : i + 32]), truncation=True, padding=True,
                                max_length=128, return_tensors="pt")
                logits = bert(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
                preds.append(logits.argmax(dim=1).numpy())
        return np.concatenate(preds)

    models["DistilBERT"] = predict_bert
    return models


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


# ---------------- Data ----------------
def load_news_csv():
    df = pd.read_csv("data/news.csv")
    df["content"] = (df["title"].fillna("") + " - " + df["text"].fillna("")).str.strip()
    df["label"] = df["label"].astype(str).str.lower().map(lambda x: 1 if x in ["fake", "false", "1"] else 0)
    df["content_clean"] = df["content"].apply(clean_text)
    return df


def news_csv_test_splits(df):
    """The two test splits used in train.py (sklearn for classical/NN, HF datasets for DistilBERT)."""
    X, y = df["content_clean"].values, df["label"].values
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    # datasets.Dataset.train_test_split(test_size=0.2, seed=42): permutation with
    # np.random.default_rng(seed); the first ceil(0.2 * n) indices form the test set.
    n_test = math.ceil(0.2 * len(df))
    perm = np.random.default_rng(RANDOM_STATE).permutation(len(df))
    hf_test = df.iloc[perm[:n_test]]
    return (X_test, y_test), (hf_test["content_clean"].values, hf_test["label"].values)


def load_llmfake(train_texts):
    frames = []
    for source, path in EXTERNAL_FILES.items():
        d = pd.read_csv(path)
        d = d.dropna(subset=["news_text", "synthetic_misinformation", "label"])
        d = d[(d["news_text"].astype(str).str.strip() != "") & (d["synthetic_misinformation"].astype(str).str.strip() != "")]
        d = d.drop_duplicates(subset=["news_id"])
        d = pd.DataFrame({
            "source": source,
            "news_id": d["news_id"],
            "label": d["label"].astype(int),
            "human": d["news_text"].apply(clean_text),
            "ai": d["synthetic_misinformation"].apply(clean_text),
        })
        frames.append(d)
    data = pd.concat(frames, ignore_index=True)

    # Overlap check: drop stories whose text also occurs in news.csv.
    seen = {t[:300] for t in train_texts if len(t) >= 100}
    overlap = data["human"].apply(lambda t: len(t) >= 100 and t[:300] in seen)
    print(f"Stories also present in news.csv (removed): {int(overlap.sum())}")
    data = data[~overlap].reset_index(drop=True)
    data = data[(data["human"].str.len() > 0) & (data["ai"].str.len() > 0)].reset_index(drop=True)
    return data


# ---------------- Main ----------------
def main():
    df = load_news_csv()
    (X_test, y_test), (X_test_hf, y_test_hf) = news_csv_test_splits(df)
    models = load_models()
    order = ["SVM", "NeuralNetwork", "DistilBERT", "LogisticRegression", "RandomForest", "NaiveBayes"]

    # Step 0: sanity check on the original test set.
    print("\n=== Step 0: news.csv test set (should match the report) ===")
    sanity = []
    for name in order:
        Xt, yt = (X_test_hf, y_test_hf) if name == "DistilBERT" else (X_test, y_test)
        m = metrics(yt, models[name](Xt))
        sanity.append({"model": name, **m})
    sanity_df = pd.DataFrame(sanity)
    print(sanity_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Step 1: LLMFake, human-written vs ChatGPT-paraphrased versions.
    data = load_llmfake(df["content_clean"].values)
    print("\n=== LLMFake stories used ===")
    print(data.groupby(["source", "label"]).size().rename("count").to_string())
    print("Median words human / AI:", int(data["human"].str.split().str.len().median()),
          "/", int(data["ai"].str.split().str.len().median()))

    rows, preds_out = [], data[["source", "news_id", "label"]].copy()
    for name in order:
        p_h = models[name](data["human"].values)
        p_a = models[name](data["ai"].values)
        preds_out[f"{name}_human"], preds_out[f"{name}_ai"] = p_h, p_a
        for subset in ["All", "PolitiFact", "GossipCop"]:
            mask = np.ones(len(data), bool) if subset == "All" else (data["source"] == subset).values
            yt = data["label"].values[mask]
            for version, p in [("human", p_h), ("ai", p_a)]:
                rows.append({"model": name, "subset": subset, "version": version, **metrics(yt, p[mask])})
            rows.append({"model": name, "subset": subset, "version": "changed_prediction",
                         "accuracy": float(np.mean(p_h[mask] != p_a[mask]))})

    res = pd.DataFrame(rows)
    res.to_csv(f"{RESULTS_DIR}/external_llmfake_results.csv", index=False)
    preds_out.to_csv(f"{RESULTS_DIR}/external_llmfake_predictions.csv", index=False)
    sanity_df.to_csv(f"{RESULTS_DIR}/newscsv_sanity_check.csv", index=False)

    fmt = lambda v: f"{v:.4f}"
    for subset in ["All", "PolitiFact", "GossipCop"]:
        print(f"\n=== LLMFake - {subset} ===")
        r = res[(res["subset"] == subset) & (res["version"] != "changed_prediction")]
        print(r.drop(columns="subset").to_string(index=False, float_format=fmt))
        c = res[(res["subset"] == subset) & (res["version"] == "changed_prediction")]
        print("Share of stories whose prediction changed (human -> AI):")
        print(c[["model", "accuracy"]].rename(columns={"accuracy": "changed"}).to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()

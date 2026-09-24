# ========================================
# FAKE NEWS DETECTION - COMPLETE TRAINING PIPELINE
# ========================================
# Trains the classical ML models, the neural network and DistilBERT,
# and saves all of them to MODELS_DIR for reuse by app.py.

import itertools
import os

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from datasets import Dataset
from nltk.corpus import stopwords
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                         ReduceLROnPlateau)
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.regularizers import l2
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                           DataCollatorWithPadding, Trainer, TrainingArguments)

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

MODELS_DIR = "trained_models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------- 1. Load dataset ----------------
df = pd.read_csv("data/news.csv")
print("Shape:", df.shape, "Cols:", df.columns.tolist())
print(df.head())

target_col = next(
    (c for c in ["label", "truth", "label_num", "target", "class", "fake"] if c in df.columns),
    None,
)
if target_col is None:
    raise ValueError("Cannot find target column.")

if "text" in df.columns and "title" in df.columns:
    df["content"] = (df["title"].fillna("") + " - " + df["text"].fillna("")).str.strip()
elif "text" in df.columns:
    df["content"] = df["text"].fillna("")
elif "title" in df.columns:
    df["content"] = df["title"].fillna("")
else:
    df["content"] = df[df.select_dtypes(include="object").columns[0]].fillna("")

df = df[["content", target_col]].rename(columns={target_col: "label"})

if df["label"].dtype == object:
    df["label"] = df["label"].astype(str).str.lower().map(
        lambda x: 1 if x in ["fake", "false", "1"] else 0
    )
print(df["label"].value_counts())


# ---------------- 2. Preprocessing ----------------
def clean_text(s):
    import re

    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


df["content_clean"] = df["content"].apply(clean_text)

X = df["content_clean"].values
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

tfidf = TfidfVectorizer(
    max_features=30000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2
)

# ---------------- 3. Classical ML pipelines ----------------
pipelines = {
    "NaiveBayes": Pipeline([("tfidf", tfidf), ("clf", MultinomialNB())]),
    "LogisticRegression": Pipeline(
        [("tfidf", tfidf), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE))]
    ),
    "SVM": Pipeline([("tfidf", tfidf), ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE))]),
    "RandomForest": Pipeline(
        [("tfidf", tfidf), ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE))]
    ),
}

results = []
for name, pipe in pipelines.items():
    print(f"\nTraining {name}...")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1v = f1_score(y_test, y_pred)
    print(f"{name}: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1v:.4f}")
    results.append(
        {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v, "estimator": pipe}
    )
    joblib.dump(pipe, f"{MODELS_DIR}/model_{name}.joblib")

# ---------------- 4. Neural network (TF-IDF based) ----------------
tfidf_nn = TfidfVectorizer(
    max_features=30000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2
)
X_train_vec = tfidf_nn.fit_transform(X_train).astype(np.float32)
X_test_vec = tfidf_nn.transform(X_test).astype(np.float32)
joblib.dump(tfidf_nn, f"{MODELS_DIR}/tfidf_vectorizer.joblib")

cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weight = {0: cw[0], 1: cw[1]}

model_nn = Sequential(
    [
        Input(shape=(X_train_vec.shape[1],)),
        Dense(1024, activation="relu", kernel_regularizer=l2(1e-5)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(512, activation="relu", kernel_regularizer=l2(1e-5)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(256, activation="relu", kernel_regularizer=l2(1e-5)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ]
)
model_nn.compile(
    optimizer=AdamW(learning_rate=1e-3, weight_decay=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model_nn.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ModelCheckpoint(f"{MODELS_DIR}/model_nn_best.keras", monitor="val_loss", save_best_only=True),
]

history = model_nn.fit(
    X_train_vec.toarray(),
    y_train,
    validation_split=0.1,
    epochs=30,
    batch_size=64,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

nn_preds_prob = model_nn.predict(X_test_vec.toarray()).ravel()
nn_preds = (nn_preds_prob >= 0.5).astype(int)
acc = accuracy_score(y_test, nn_preds)
prec = precision_score(y_test, nn_preds)
rec = recall_score(y_test, nn_preds)
f1v = f1_score(y_test, nn_preds)
print(f"NeuralNetwork: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1v:.4f}")
results.append(
    {"model": "NeuralNetwork", "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v, "estimator": model_nn}
)
model_nn.save(f"{MODELS_DIR}/model_neural_net.keras")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history.history["loss"], label="train")
ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss")
ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train")
ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy")
ax[1].legend()
plt.savefig(f"{MODELS_DIR}/nn_training_history.png")


# ---------------- 5. Confusion matrix helper ----------------
def plot_confusion_matrix(cm, classes, title="Confusion matrix"):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes)
    plt.yticks(ticks, classes)
    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black"
        )
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/confusion_matrix_{title.replace(' ', '_')}.png")


best = sorted(results, key=lambda x: x["f1"], reverse=True)[0]
print("Best model by F1:", best["model"])
if best["model"] == "NeuralNetwork":
    y_pred_best = (model_nn.predict(X_test_vec.toarray()) >= 0.5).astype(int).ravel()
else:
    y_pred_best = best["estimator"].predict(X_test)
plot_confusion_matrix(
    confusion_matrix(y_test, y_pred_best), classes=["real", "fake"], title=f"Confusion Matrix - {best['model']}"
)

# ---------------- 6. DistilBERT ----------------
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
dataset_hf = Dataset.from_pandas(df[["content_clean", "label"]]).rename_column("label", "labels")
dataset_hf = dataset_hf.map(
    lambda batch: tokenizer(batch["content_clean"], truncation=True, padding="max_length", max_length=128),
    batched=True,
)
dataset_hf = dataset_hf.train_test_split(test_size=0.2, seed=RANDOM_STATE)
train_hf = dataset_hf["train"]
test_hf = dataset_hf["test"]

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
model_bert = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=50,
    save_strategy="epoch",
    eval_strategy="epoch",
    fp16=True,
    seed=RANDOM_STATE,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


trainer = Trainer(
    model=model_bert,
    args=training_args,
    train_dataset=train_hf,
    eval_dataset=test_hf,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)
trainer.train()
bert_eval = trainer.evaluate()
print("DistilBERT Evaluation:", bert_eval)

preds = trainer.predict(test_hf)
y_true = preds.label_ids
y_pred = np.argmax(preds.predictions, axis=1)
plot_confusion_matrix(confusion_matrix(y_true, y_pred), classes=["real", "fake"], title="Confusion Matrix - DistilBERT")

trainer.save_model(f"{MODELS_DIR}/distilbert_fake_news_final")
tokenizer.save_pretrained(f"{MODELS_DIR}/distilbert_fake_news_final")

results.append(
    {
        "model": "DistilBERT",
        "accuracy": bert_eval["eval_accuracy"],
        "precision": bert_eval["eval_precision"],
        "recall": bert_eval["eval_recall"],
        "f1": bert_eval["eval_f1"],
        "estimator": None,
    }
)

# ---------------- 7. Final summary table ----------------
summary_df = pd.DataFrame(results)[["model", "accuracy", "precision", "recall", "f1"]].sort_values(
    "f1", ascending=False
)
print("\n=== FINAL RESULTS ===")
print(summary_df.to_string(index=False))
print(f"\nAll models saved in: {MODELS_DIR}/")

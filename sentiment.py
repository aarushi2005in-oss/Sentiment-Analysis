# sentiment.py
# DistilBERT-only mode (rest of the script unchanged)
# Run: py sentiment.py

import os
# --- Quiet TF logs BEFORE importing tensorflow ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0 = all, 1 = info, 2 = warning, 3 = error (silence)
import warnings
warnings.filterwarnings("ignore")        # hide other noisy warnings

import re
import random
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import nltk
nltk.download('stopwords', quiet=True)

# TensorFlow / Keras imports
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Optional: transformers for DistilBERT (only used since MODE == 'distilbert')
try:
    from transformers import DistilBertTokenizerFast, TFDistilBertForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# ----------------- CONFIG -----------------
MODE = 'distilbert'   # **FORCED** to distilbert only
DATA_PATH = os.path.join("data", "Tweets.csv")                # dataset CSV (relative)
GLOVE_PATH = os.path.join("data", "glove.6B.100d.txt")        # kept for compatibility but not used in distilbert
MODELS_DIR = "models"
SEED = 42
NUM_WORDS = 10000
MAXLEN = 120
EMBED_DIM = 100
LSTM_UNITS = 128
BATCH_SIZE = 64
EPOCHS = 5
VERBOSE = 0   # minimal training output

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# ----------------- helpers -----------------
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def clean_text_basic(text):
    if pd.isna(text):
        return ""
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+|https\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"#", "", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def save_training_plot(history, out_path):
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.plot(history.history.get('loss', []), label='train loss')
    plt.plot(history.history.get('val_loss', []), label='val loss')
    plt.title('Loss'); plt.xlabel('epoch'); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history.history.get('accuracy', []), label='train acc')
    plt.plot(history.history.get('val_accuracy', []), label='val acc')
    plt.title('Accuracy'); plt.xlabel('epoch'); plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ----------------- ensure paths -----------------
ensure_dir(MODELS_DIR)

# ----------------- load dataset -----------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Place Tweets.csv in the data/ folder.")

df = pd.read_csv(DATA_PATH, encoding="latin1")
if 'text' not in df.columns or 'airline_sentiment' not in df.columns:
    raise KeyError("Dataset must contain 'text' and 'airline_sentiment' columns.")

# ----------------- preprocess -----------------
df['clean_text'] = df['text'].astype(str).apply(clean_text_basic)
texts = df['clean_text'].tolist()
labels_raw = df['airline_sentiment'].astype(str).tolist()
le = LabelEncoder()
y = le.fit_transform(labels_raw)
label_classes = list(le.classes_)

# ----------------- class weights -----------------
classes = np.unique(y)
class_weights_arr = compute_class_weight(class_weight='balanced', classes=classes, y=y)
class_weight = {int(c): float(w) for c, w in zip(classes, class_weights_arr)}
# concise print
print(f"Class weights: {{ {', '.join(f'{k}: {v:.4f}' for k,v in class_weight.items())} }}")

# create train/test index mapping
indices = np.arange(len(texts))
train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=SEED, stratify=y)

# ----------------- MODE: DistilBERT fine-tune (ONLY) -----------------
if MODE == 'distilbert':
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers library not available. Install: py -m pip install transformers")

    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    num_labels = len(label_classes)
    model = TFDistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=num_labels)

    BERT_MAX_LEN = 128
    texts_arr = np.array(texts)
    train_texts = texts_arr[train_idx]
    test_texts = texts_arr[test_idx]
    train_labels = y[train_idx]
    test_labels = y[test_idx]

    train_enc = tokenizer(list(train_texts), truncation=True, padding='max_length', max_length=BERT_MAX_LEN, return_tensors='tf')
    test_enc = tokenizer(list(test_texts), truncation=True, padding='max_length', max_length=BERT_MAX_LEN, return_tensors='tf')

    train_dataset = tf.data.Dataset.from_tensor_slices((dict(train_enc), train_labels)).shuffle(1024).batch(BATCH_SIZE)
    val_split = 0.1
    val_size = int(len(train_labels) * val_split)
    val_dataset = train_dataset.take(val_size)
    train_dataset_final = train_dataset.skip(val_size)
    test_dataset = tf.data.Dataset.from_tensor_slices((dict(test_enc), test_labels)).batch(BATCH_SIZE)

    optimizer = tf.keras.optimizers.Adam(learning_rate=3e-5)
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    class_weights_train = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weight_dict = {int(c): float(w) for c, w in zip(np.unique(train_labels), class_weights_train)}
    # train quietly
    history = model.fit(train_dataset_final, validation_data=val_dataset, epochs=EPOCHS, class_weight=class_weight_dict, callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=0)], verbose=VERBOSE)

    results = model.evaluate(test_dataset, verbose=0)
    print("\nRESULTS (DistilBERT):")
    print(f"Test loss: {results[0]:.4f} | Test accuracy: {results[1]:.4f}")
    preds = model.predict(test_dataset)
    y_pred = np.argmax(preds.logits, axis=1)
    print(classification_report(test_labels, y_pred, target_names=label_classes, zero_division=0))
    cm = confusion_matrix(test_labels, y_pred)
    print(pd.DataFrame(cm, index=label_classes, columns=label_classes))

    model.save_pretrained(os.path.join(MODELS_DIR, "distilbert_model"))
    tokenizer.save_pretrained(os.path.join(MODELS_DIR, "distilbert_tokenizer"))
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    save_training_plot(history, os.path.join(MODELS_DIR, "training_plot_distilbert.png"))
    print(f"\nSaved DistilBERT artifacts to {MODELS_DIR}/distilbert_model*")

else:
    raise ValueError("MODE not recognized. Choose 'distilbert'.")

# ----------------- inference helper -----------------
def predict_text(text):
    textc = clean_text_basic(text)
    if MODE == 'distilbert':
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required for distilbert predictions.")
        tk = DistilBertTokenizerFast.from_pretrained(os.path.join(MODELS_DIR, "distilbert_tokenizer")) if os.path.exists(os.path.join(MODELS_DIR, "distilbert_tokenizer")) else DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
        m = TFDistilBertForSequenceClassification.from_pretrained(os.path.join(MODELS_DIR, "distilbert_model")) if os.path.exists(os.path.join(MODELS_DIR, "distilbert_model")) else model
        enc = tk(textc, truncation=True, padding='max_length', max_length=128, return_tensors='tf')
        out = m(enc)
        prob = tf.nn.softmax(out.logits, axis=-1).numpy()[0]
        label = le.inverse_transform([int(np.argmax(prob))])[0]
        return label, float(np.max(prob))
    else:
        # not used in this forced-distilbert script, kept for compatibility
        tok_path = os.path.join(MODELS_DIR, f"tokenizer_{MODE}.pkl")
        if os.path.exists(tok_path):
            with open(tok_path, "rb") as f:
                tok = pickle.load(f)
        else:
            tok = tokenizer
        seq = tok.texts_to_sequences([textc])
        pad = pad_sequences(seq, maxlen=MAXLEN, padding='post')
        probs = model.predict(pad, verbose=0)[0]
        label = le.inverse_transform([int(np.argmax(probs))])[0]
        return label, float(np.max(probs))

# ----------------- balanced sample predictions (10) -----------------
print("\nBalanced sample predictions (up to 10 tweets; saved to models/predictions_sample.csv):")
sample_total = 10
n_per_class = max(1, sample_total // len(label_classes))
chosen_indices = []

for class_idx in range(len(label_classes)):
    class_test_idxs = [i for i in test_idx if int(y[i]) == class_idx]
    if len(class_test_idxs) >= n_per_class:
        chosen = list(np.random.choice(class_test_idxs, size=n_per_class, replace=False))
    else:
        chosen = class_test_idxs.copy()
    chosen_indices.extend(chosen)

remaining = [i for i in test_idx if i not in chosen_indices]
if len(chosen_indices) < sample_total:
    need = sample_total - len(chosen_indices)
    if len(remaining) >= need:
        chosen_indices.extend(list(np.random.choice(remaining, size=need, replace=False)))
    else:
        chosen_indices.extend(remaining)

chosen_indices = chosen_indices[:sample_total]
random.shuffle(chosen_indices)

rows = []
for idx in chosen_indices:
    raw = df['text'].iloc[idx]
    cleaned = df['clean_text'].iloc[idx]
    true_label = le.inverse_transform([int(y[idx])])[0]
    if MODE == 'distilbert':
        pred_label, conf = predict_text(raw)
    else:
        seq = tokenizer.texts_to_sequences([cleaned])
        pad = pad_sequences(seq, maxlen=MAXLEN, padding='post')
        probs = model.predict(pad, verbose=0)[0]
        pred_label = le.inverse_transform([int(np.argmax(probs))])[0]
        conf = float(np.max(probs))

    rows.append({
        "index": idx,
        "text": raw,
        "clean_text": cleaned,
        "true_label": true_label,
        "predicted_label": pred_label,
        "confidence": round(conf, 4)
    })

    print("-" * 70)
    print(f"Index: {idx}")
    print("Tweet   :", raw)
    print("True    :", true_label)
    print("Predicted:", pred_label, f"(conf {conf:.3f})")

print("-" * 70)

out_df = pd.DataFrame(rows)
out_csv = os.path.join(MODELS_DIR, "predictions_sample.csv")
out_df.to_csv(out_csv, index=False, encoding='utf-8')
print(f"\nSaved sample predictions to: {out_csv}")

# ----------------- finished -----------------
print("\nDone. Artifacts (model/tokenizer/plot/predictions CSV) saved under 'models/'")


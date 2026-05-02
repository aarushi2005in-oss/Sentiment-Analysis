# app_streamlit.py
import os
import io
import pickle
import re
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# For TF/Keras
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Optional transformers (DistilBERT)
try:
    from transformers import DistilBertTokenizerFast, TFDistilBertForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# -------- CONFIG --------
MODELS_DIR = "models"
DATA_PATH = os.path.join("data", "Tweets.csv")
MAXLEN = 120
NUM_WORDS = 10000

st.set_page_config(page_title="Sentiment Demo", layout="wide")
st.title("📊 Sentiment Analyzer — Streamlit Demo")

# ---------- Utilities ----------
def clean_text_basic(text):
    if text is None:
        return ""
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+|https\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"#", "", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

@st.cache_resource
def load_label_encoder():
    p = os.path.join(MODELS_DIR, "label_encoder.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    return None

@st.cache_resource
def detect_artifacts():
    files = set(os.listdir(MODELS_DIR)) if os.path.exists(MODELS_DIR) else set()
    artifacts = {
        "keras_models": [f for f in files if f.startswith("final_model_") and (f.endswith(".keras") or f.endswith(".h5"))],
        "tokenizers": [f for f in files if f.startswith("tokenizer_") and f.endswith(".pkl")],
        "training_plots": [f for f in files if f.startswith("training_plot")],
        "predictions_csv": "predictions_sample.csv" if "predictions_sample.csv" in files else None,
        "distilbert_dir": os.path.join(MODELS_DIR, "distilbert_model") if "distilbert_model" in files else None,
    }
    return artifacts

@st.cache_resource
def load_keras_model(path):
    try:
        return tf.keras.models.load_model(path)
    except Exception as e:
        st.error(f"Failed to load Keras model: {e}")
        return None

@st.cache_resource
def load_tokenizer(path):
    try:
        return pickle.load(open(path, "rb"))
    except Exception as e:
        st.error(f"Failed to load tokenizer: {e}")
        return None

@st.cache_resource
def load_distilbert_model_and_tokenizer(dirpath):
    if not TRANSFORMERS_AVAILABLE:
        return None, None
    try:
        tk = DistilBertTokenizerFast.from_pretrained(dirpath)
        m = TFDistilBertForSequenceClassification.from_pretrained(dirpath)
        return tk, m
    except Exception as e:
        st.error(f"Failed to load DistilBERT artifacts: {e}")
        return None, None

# ---------- Left column: dataset + artifacts ----------
artifacts = detect_artifacts()
le = load_label_encoder()

col1, col2 = st.columns([1.4, 1])

with col1:
    st.subheader("Project artifacts (models/)")
    st.write("- Keras models found:", artifacts["keras_models"] or "None")
    st.write("- Tokenizers found:", artifacts["tokenizers"] or "None")
    st.write("- Training plot:", artifacts["training_plots"] or "None")
    st.write("- Predictions CSV:", artifacts["predictions_csv"] or "None")
    st.write("- DistilBERT dir present:", "Yes" if artifacts["distilbert_dir"] else "No")
    if le is None:
        st.warning("label_encoder.pkl not found in models/. Predictions will not show readable labels.")
    else:
        st.write("Label classes:", list(le.classes_))

    # Show training plot image if present
    if artifacts["training_plots"]:
        plot_file = os.path.join(MODELS_DIR, artifacts["training_plots"][0])
        try:
            img = Image.open(plot_file)
            st.image(img, caption="Training plot", use_column_width=True)
        except Exception:
            st.info("Training plot exists but couldn't be displayed.")

    # Show sample predictions table if exists
    if artifacts["predictions_csv"]:
        csv_path = os.path.join(MODELS_DIR, artifacts["predictions_csv"])
        try:
            df_preds = pd.read_csv(csv_path)
            st.subheader("Sample predictions")
            st.dataframe(df_preds)
            st.download_button("Download sample predictions CSV", df_preds.to_csv(index=False), file_name="predictions_sample.csv")
        except Exception:
            st.info("predictions_sample.csv present but failed to load.")

    # Show dataset distribution if data file exists
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH, encoding="latin1")
            st.subheader("Dataset overview")
            st.write("Rows:", len(df))
            if 'airline_sentiment' in df.columns:
                st.bar_chart(df['airline_sentiment'].value_counts())
        except Exception:
            st.info("Failed to load Tweets.csv")

# ---------- Right column: live predict ----------
with col2:
    st.subheader("Live prediction")
    st.write("Type a tweet and click **Predict**. The app will try to use saved artifacts from `models/`.")

    input_text = st.text_area("Tweet text", "I love flying with this airline — amazing crew!")
    btn = st.button("Predict")

    # Auto-detect and load available model/tokenizer
    selected_model = None
    selected_tokenizer = None
    distil_tk = distil_model = None

    # prioritize: Keras LSTM model (final_model_*.keras) with tokenizer_tokenizer_*.pkl
    if artifacts["keras_models"] and artifacts["tokenizers"]:
        # pick the first matching pair based on naming convention (final_model_{mode}.keras <-> tokenizer_{mode}.pkl)
        k = artifacts["keras_models"][0]
        name_suffix = k.replace("final_model_", "").split(".")[0]
        expected_tokenizer = f"tokenizer_{name_suffix}.pkl"
        tok_candidates = artifacts["tokenizers"]
        tok_path = None
        if expected_tokenizer in tok_candidates:
            tok_path = os.path.join(MODELS_DIR, expected_tokenizer)
        else:
            tok_path = os.path.join(MODELS_DIR, tok_candidates[0])  # fallback to first
        model_path = os.path.join(MODELS_DIR, k)
        selected_model = load_keras_model(model_path)
        selected_tokenizer = load_tokenizer(tok_path)

    # if no Keras model but DistilBERT folder exists
    elif artifacts["distilbert_dir"]:
        if TRANSFORMERS_AVAILABLE:
            distil_tk, distil_model = load_distilbert_model_and_tokenizer(artifacts["distilbert_dir"])
        else:
            st.warning("DistilBERT artifacts exist but 'transformers' not installed. Install 'transformers' to use DistilBERT inference.")

    # On button click perform prediction with whichever model loaded
    if btn:
        if selected_model is None and (distil_model is None or not TRANSFORMERS_AVAILABLE):
            st.error("No usable model found in models/. Place a Keras model (final_model_*.keras) and tokenizer_*.pkl or a DistilBERT model folder.")
        else:
            if distil_model is not None and TRANSFORMERS_AVAILABLE:
                # DistilBERT path
                try:
                    enc = distil_tk(input_text, truncation=True, padding='max_length', max_length=128, return_tensors='tf')
                    out = distil_model(enc)
                    probs = tf.nn.softmax(out.logits, axis=-1).numpy()[0]
                    pred_idx = int(np.argmax(probs))
                    label = (le.inverse_transform([pred_idx])[0] if le is not None else str(pred_idx))
                    st.success(f"Predicted: {label}  (conf {float(np.max(probs)):.3f})")
                    st.bar_chart(pd.DataFrame([probs], columns=list(le.classes_) if le is not None else [str(i) for i in range(len(probs))]))
                except Exception as e:
                    st.error(f"DistilBERT prediction failed: {e}")
            else:
                # Keras path
                try:
                    cleaned = clean_text_basic(input_text)
                    seq = selected_tokenizer.texts_to_sequences([cleaned])
                    pad = pad_sequences(seq, maxlen=MAXLEN, padding='post')
                    probs = selected_model.predict(pad, verbose=0)[0]
                    pred_idx = int(np.argmax(probs))
                    label = (le.inverse_transform([pred_idx])[0] if le is not None else str(pred_idx))
                    st.success(f"Predicted: {label}  (conf {float(np.max(probs)):.3f})")
                    cols = list(le.classes_) if le is not None else [str(i) for i in range(len(probs))]
                    st.bar_chart(pd.DataFrame([probs], columns=cols))
                except Exception as e:
                    st.error(f"Keras model prediction failed: {e}")

# ---------- Footer/help ----------
st.markdown("---")
st.markdown("**Tips:** If the app cannot find artifacts, verify `models/` contains `label_encoder.pkl`, `tokenizer_*.pkl`, and `final_model_*.keras` (or a `distilbert_model` folder).")

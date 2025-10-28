import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import traceback

# ------------------------------------------------------
# 🔹 File Paths
# ------------------------------------------------------
MODEL_PATH = "best_gru_model.keras"
TOKENIZER_PATH = "tokenizer.joblib"
ENCODER_PATH = "label_encoder.joblib"
MAX_LEN = 150

# ------------------------------------------------------
# 🔹 Safe Model Loader
# ------------------------------------------------------
@st.cache_resource
def load_sentiment_model():
    try:
        model = load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading model:\n{traceback.format_exc()}")
        return None

model = load_sentiment_model()
if model is None:
    st.stop()

# ------------------------------------------------------
# 🔹 Load Tokenizer and Label Encoder
# ------------------------------------------------------
try:
    tokenizer = joblib.load(TOKENIZER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
except Exception as e:
    st.error(f"Error loading tokenizer or label encoder: {e}")
    st.stop()

# ------------------------------------------------------
# 🔹 Streamlit UI
# ------------------------------------------------------
st.set_page_config(page_title="Mental Health Sentiment Analyzer", layout="centered")

st.title("Sentiment-Aware Model for Mental Health Classification")
# st.markdown("""
# This tool analyzes text related to mental health and classifies it into one of four categories:
# **Positive**, **Neutral**, **Negative**, or **Very Negative**.
# """)

user_input = st.text_area(
    "Enter your text below:",
    placeholder="Example: I have been feeling low lately but I’m trying to stay hopeful."
)

# ------------------------------------------------------
# 🔹 Prediction
# ------------------------------------------------------
if st.button("Analyze Sentiment"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        try:
            # Tokenize and pad the input
            seq = tokenizer.texts_to_sequences([user_input])
            pad = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

            # Predict
            pred_prob = model.predict(pad)
            pred_class = np.argmax(pred_prob, axis=1)[0]

            # Decode label
            sentiment = label_encoder.inverse_transform([pred_class])[0]
            class_names = label_encoder.classes_

            # Display results
            st.subheader("Predicted Sentiment")
            st.success(sentiment.title())

            st.subheader("Prediction Confidence")
            for label, prob in zip(class_names, pred_prob[0]):
                st.markdown(f"**{label}:** {prob:.4f}")
                st.progress(float(prob))

        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.text(traceback.format_exc())

st.markdown("---")
st.caption("Developed using GRU + GloVe | Deployed with Streamlit")

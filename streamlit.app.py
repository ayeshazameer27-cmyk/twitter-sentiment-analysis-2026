import re
import json
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)


# ==========================================================
# Load Configuration
# ==========================================================

with open("config.json", "r") as f:
    config = json.load(f)

MAX_LEN = config["MAX_LEN"]


# ==========================================================
# Load Model and Tokenizer
# ==========================================================

@st.cache_resource
def load_model_and_tokenizer():

    model = tf.keras.models.load_model("best_sentiment_model.keras")

    tokenizer = joblib.load("tokenizer.joblib")

    return model, tokenizer


model, tokenizer = load_model_and_tokenizer()


# ==========================================================
# Labels
# ==========================================================

labels = {
    0: "Negative 😞",
    1: "Neutral 😐",
    2: "Positive 😊"
}


# ==========================================================
# Text Cleaning
# ==========================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"@\w+", " ", text)

    text = re.sub(r"#", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================================
# Prediction Function
# ==========================================================

def predict_sentiment(text):

    cleaned = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_class = int(np.argmax(prediction))

    confidence = float(np.max(prediction))

    return predicted_class, confidence, prediction


# ==========================================================
# User Interface
# ==========================================================

st.title("🐦 Twitter Sentiment Analysis")

st.markdown(
"""
This application predicts the sentiment of a tweet or sentence using a
Bidirectional LSTM Deep Learning model.

### Sentiment Classes
- 🔴 Negative
- 🟡 Neutral
- 🟢 Positive
"""
)

text = st.text_area(
    "Enter Tweet or Sentence",
    height=180,
    placeholder="Example: I love this movie!"
)


# ==========================================================
# Prediction
# ==========================================================

if st.button("Predict Sentiment"):

    if text.strip() == "":

        st.warning("Please enter some text.")

    else:

        pred_class, confidence, probs = predict_sentiment(text)

        st.divider()

        st.subheader("Prediction")

        st.success(labels[pred_class])

        st.metric(
            label="Confidence",
            value=f"{confidence*100:.2f}%"
        )

        st.divider()

        st.subheader("Prediction Probabilities")

        st.write(f"🔴 Negative : {probs[0]*100:.2f}%")
        st.progress(float(probs[0]))

        st.write(f"🟡 Neutral : {probs[1]*100:.2f}%")
        st.progress(float(probs[1]))

        st.write(f"🟢 Positive : {probs[2]*100:.2f}%")
        st.progress(float(probs[2]))

        st.divider()

        st.subheader("Cleaned Text Used By Model")

        st.code(clean_text(text))


# ==========================================================
# Footer
# ==========================================================

st.markdown("---")

st.caption(
    "Developed using TensorFlow, Keras and Streamlit"
)

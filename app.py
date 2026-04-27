import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = "model/skin_model.keras"

class_names = ['Acne','Tinea', 'Psoriasis', 'Vitiligo']

descriptions = {
    'Acne': "Pimples and oily skin caused by clogged pores.",
    'Tinea': "Fungal infection affecting the skin.",
    'Psoriasis': "Chronic condition causing red, scaly patches.",
    'Vitiligo': "Loss of skin color resulting in white patches."
}

# -------------------------
# LOAD MODEL SAFELY
# -------------------------
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found. Please run train.py first.")
    st.stop()

try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
except Exception:
    st.error("❌ Model is corrupted. Please retrain the model.")
    st.stop()

# -------------------------
# UI
# -------------------------
st.title("🧠 Skin Disease Detection System")

st.warning("⚠️ This is an AI demo and NOT a medical diagnosis. Consult a doctor.")

uploaded_file = st.file_uploader("Upload Skin Image", type=["jpg", "png", "jpeg"])

# -------------------------
# PREDICTION
# -------------------------
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except:
        st.error("❌ Invalid image file.")
        st.stop()

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = image.resize((160, 160))   # must match training size
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred = model.predict(img_array)
    score = pred[0]

    confidence = np.max(score) * 100
    predicted_class = class_names[np.argmax(score)]

    # -------------------------
    # RESULT
    # -------------------------
    st.subheader("Prediction Result")

    if confidence < 60:
        st.error("⚠️ Low confidence. Please upload a clearer image.")
    else:
        st.success(f"🦠 Disease: {predicted_class}")
        st.write(f"📊 Confidence: {round(confidence,2)}%")
        st.info(f"ℹ️ {descriptions[predicted_class]}")

    # -------------------------
    # ALL PROBABILITIES
    # -------------------------
    st.subheader("All Predictions")
    for i, cls in enumerate(class_names):
        st.write(f"{cls}: {round(score[i]*100,2)}%")
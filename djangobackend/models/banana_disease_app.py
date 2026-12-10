# =====================================================
# Streamlit App: Banana Leaf Disease Classifier
# Production-ready | MobileNetV2
# =====================================================

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

# ================================ CONFIG ================================
MODEL_PATH = r'C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_leaf_dis_model_leafonly_final.keras'
IMG_SIZE = (299, 299)
CLASS_NAMES = ['black_sigatoka', 'healthy', 'insect_pest', 'moko', 'panama']
CONFIDENCE_THRESHOLD = 0.5

# ================================ LOAD MODEL ============================
@st.cache_resource(show_spinner=True)
def load_model_cached(path):
    return tf.keras.models.load_model(path)

model = load_model_cached(MODEL_PATH)

# ================================ PREDICTION FUNCTION ===================
def predict_banana_leaf(img_pil, model, threshold=CONFIDENCE_THRESHOLD):
    # Convert to RGB and resize
    img = img_pil.convert("RGB").resize(IMG_SIZE)
    
    # Convert to array and preprocess
    x = np.expand_dims(preprocess_input(np.asarray(img, dtype=np.float32)), axis=0)
    
    # Predict
    preds = model.predict(x, verbose=0)[0]
    class_idx = int(np.argmax(preds))
    confidence = float(preds[class_idx])
    label = CLASS_NAMES[class_idx]

    if confidence < threshold:
        label = "Disease not found, consult an expert"

    return label, confidence, preds

# ================================ STREAMLIT UI ===========================
st.set_page_config(page_title="Banana Leaf Disease Classifier 🍌", layout="centered")
st.title("🍌 Banana Leaf Disease Classifier")
st.write("Upload a banana leaf image to detect its disease. Model is stable for long-term use.")

uploaded_file = st.file_uploader("Upload a banana leaf image", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Prediction
    label, confidence, probs = predict_banana_leaf(img, model)

    # Display prediction
    st.subheader("Prediction Result")
    if label == "Disease not found, consult an expert":
        st.error(label)
        st.write(f"Confidence: {confidence*100:.2f}%")
    else:
        st.success(f"🦠 Disease: **{label}**")
        st.write(f"Confidence: **{confidence*100:.2f}%**")

    # Class probabilities plot
    st.subheader("Class Probabilities")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(CLASS_NAMES, probs, color='skyblue')
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Probabilities")
    plt.xticks(rotation=30)
    st.pyplot(fig)

    # Optional: Top-2 predictions
    st.subheader("Top 2 Predictions")
    top2_idx = np.argsort(probs)[::-1][:2]
    for idx in top2_idx:
        st.write(f"{CLASS_NAMES[idx]}: {probs[idx]*100:.2f}%")

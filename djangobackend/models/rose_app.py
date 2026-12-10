import streamlit as st
import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from PIL import Image
import tempfile
import os

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
MODEL_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_vs_notrose_classifier_final.keras"
LABELS_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_vs_notrose_labels.json"

# =========================
# LOAD MODEL & LABELS
# =========================
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, "r") as f:
        labels = json.load(f)
    return model, labels

model, labels = load_model_and_labels()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_image(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    prob = model.predict(img, verbose=0)[0][0]

    if prob >= 0.5:
        label = labels[1]        # rose_leaf
        confidence = prob
    else:
        label = labels[0]        # not_rose_leaf
        confidence = 1 - prob

    return label, float(confidence)

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="🌹 Rose Leaf Classifier", layout="centered")

st.title("🌹 Rose Leaf Classifier")
st.write("Upload a leaf image to classify")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    label, confidence = predict_image(temp_path)

    st.success(f"Prediction: {label}")
    st.info(f"Confidence: {confidence * 100:.2f}%")

    os.remove(temp_path)

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from PIL import Image
import tempfile
import os
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import json

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
TOP_K = 5

ROSE_MODEL_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_vs_notrose_classifier_final.keras"
ROSE_LABELS_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_vs_notrose_labels.json"
DISEASE_MODEL_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_best_model_final.keras"
CLASS_INDICES_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_class_indices.npy"

TFIDF_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\tfidf_vectorizer.pkl"
RECOMMENDER_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\remedy_recommendation_model.pkl"

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_all():
    rose_model = tf.keras.models.load_model(ROSE_MODEL_PATH)
    disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)

    with open(ROSE_LABELS_PATH, "r") as f:
        rose_labels = json.load(f)

    class_indices = np.load(CLASS_INDICES_PATH, allow_pickle=True).item()
    idx_to_class = {v: k for k, v in class_indices.items()}

    vectorizer = joblib.load(TFIDF_PATH)
    rec_data = joblib.load(RECOMMENDER_PATH)
    rec_vectors = rec_data["vectors"]
    rec_metadata = rec_data["metadata"]

    return rose_model, disease_model, rose_labels, idx_to_class, vectorizer, rec_vectors, rec_metadata

(
    rose_model,
    disease_model,
    rose_labels,
    idx_to_class,
    vectorizer,
    rec_vectors,
    rec_metadata
) = load_all()

# =========================
# IMAGE PREPROCESS
# =========================
def preprocess_image(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

# =========================
# ROSE VS NOT ROSE
# =========================
def predict_rose(image_path):
    img = preprocess_image(image_path)
    prob = rose_model.predict(img, verbose=0)[0][0]

    if prob >= 0.5:
        return rose_labels[1], prob
    else:
        return rose_labels[0], 1 - prob

# =========================
# DISEASE PREDICTION
# =========================
def predict_disease(image_path):
    img = preprocess_image(image_path)
    preds = disease_model.predict(img, verbose=0)[0]
    idx = int(np.argmax(preds))
    return idx_to_class[idx], preds[idx]

# =========================
# REMEDY RECOMMENDER (Rose-style)
# =========================
def recommend_remedies(disease_name, top_k=5):
    query_vec = vectorizer.transform([disease_name.lower()])
    similarities = cosine_similarity(query_vec, rec_vectors)[0]

    similarities_score = (similarities + 0.65 * (1 - similarities)) * 100

    results = [
        (similarities_score[i], rec_metadata[i])
        for i in range(len(similarities_score))
    ]

    results.sort(reverse=True, key=lambda x: x[0])
    return results[:top_k]

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(
    page_title="🌹 Rose Leaf Disease & Remedy Advisor",
    layout="centered"
)

st.title("🌹 Rose Leaf Disease Detector & Remedy Advisor")

uploaded_file = st.file_uploader(
    "Upload a rose leaf image",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    image = Image.open(uploaded_file)
    st.image(image, width='stretch')

    # STEP 1: ROSE CHECK
    label, rose_conf = predict_rose(temp_path)

    st.subheader("🌿 Leaf Classification")
    st.write(f"Prediction: **{label}**")
    st.write(f"Confidence: **{rose_conf * 100:.2f}%**")

    if label == rose_labels[1]:

        # STEP 2: DISEASE
        disease, dis_conf = predict_disease(temp_path)

        st.subheader("🦠 Disease Detected")
        st.write(f"**{disease}**")
        st.write(f"Confidence: **{dis_conf * 100:.2f}%**")

        # STEP 3: REMEDIES + PREVENTION
        results = recommend_remedies(disease, TOP_K)

        # 💊 Recommended Remedies
        st.subheader("💊 Recommended Remedies")
        if results:
            for score, item in results:
                if item.get("remedy"):
                    st.markdown(f"- {item['remedy']}  \n_Similarity: {score:.2f}%_")
        else:
            st.info("No remedies found for this disease")

        st.divider()

        # 🛡 Preventive Measures
        st.subheader("🛡 Preventive Measures")
        if results:
            for score, item in results:
                if item.get("prevention"):
                    st.markdown(f"- {item['prevention']}  \n_Similarity: {score:.2f}%_")
        else:
            st.info("No prevention tips found for this disease")

    else:
        st.error("❌ This is not a rose leaf")
        st.info("Please upload a clear rose leaf image.")

    os.remove(temp_path)

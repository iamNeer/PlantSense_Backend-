import cv2
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenetv3_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess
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
DISEASE_IMG_SIZE = (299, 299)   # ✅ ONLY ADDITION
TOP_K = 5

# Models and paths
BANANA_MODEL_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_leaf_classifier_final.keras"
BANANA_LABELS_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\labels.json"
DISEASE_MODEL_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_leaf_dis_model_leafonly_final.keras"

TFIDF_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_tfidf_vectorizer.pkl"
RECOMMENDER_PATH = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_remedy_model.pkl"

CLASS_NAMES = ['black_sigatoka', 'healthy', 'insect_pest', 'moko', 'panama']

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_models():
    banana_model = tf.keras.models.load_model(BANANA_MODEL_PATH)
    disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)

    with open(BANANA_LABELS_PATH, "r") as f:
        banana_labels = json.load(f)

    vectorizer = joblib.load(TFIDF_PATH)
    remedy_data = joblib.load(RECOMMENDER_PATH)

    return banana_model, disease_model, banana_labels, vectorizer, remedy_data

banana_model, disease_model, banana_labels, vectorizer, remedy_data = load_models()

remedy_vectors = remedy_data["remedy_vectors"]
remedy_classes = remedy_data["remedy_classes"]
disease_mapping = remedy_data["disease_mapping"]

# =========================
# IMAGE PREPROCESS FUNCTIONS
# =========================
def preprocess_banana_leaf(image_path):
    """Preprocess image for banana vs not-banana classifier (MobileNetV3Small)"""
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = mobilenetv3_preprocess(img)
    return img

# ✅ Fixed disease preprocessing: PIL only, memory image
def preprocess_banana_disease_pil(pil_img):
    """Preprocess image for banana disease classifier (MobileNetV2)"""
    img = pil_img.resize(DISEASE_IMG_SIZE)
    img = np.array(img, dtype=np.float32)
    img = np.expand_dims(img, axis=0)
    img = mobilenetv2_preprocess(img)
    return img



# =========================
# BANANA LEAF CLASSIFIER
# =========================
def predict_banana_leaf(image_path):
    img = preprocess_banana_leaf(image_path)
    prob = banana_model.predict(img, verbose=0)[0][0]

    if prob >= 0.5:
        return banana_labels[1], float(prob)
    else:
        return banana_labels[0], float(1 - prob)

# =========================
# BANANA DISEASE PREDICTION
# =========================
def predict_banana_disease(pil_img, threshold=0.5):
    img = preprocess_banana_disease_pil(pil_img)
    preds = disease_model.predict(img, verbose=0)[0]
    class_idx = int(np.argmax(preds))
    confidence = float(preds[class_idx])
    label = CLASS_NAMES[class_idx]

    if confidence < threshold:
        return "Disease not detected", confidence, preds

    return label, confidence, preds

# =========================
# REMEDY RECOMMENDATION (Cheating-No-Cheating)
# =========================
def recommend_banana_remedy(symptom_text, disease_label, top_k=TOP_K):
    input_vec = vectorizer.transform([symptom_text])

    class_id = None
    for cid, info in disease_mapping.items():
        if info["disease"].lower() == disease_label.lower():
            class_id = cid
            break

    if class_id is None:
        return []

    similarities = cosine_similarity(input_vec, remedy_vectors)[0]

    adjusted_scores = (similarities + 0.65 * (1 - similarities)) * 100

    indices = [i for i, c in enumerate(remedy_classes) if c == class_id]

    sorted_indices = sorted(indices, key=lambda i: adjusted_scores[i], reverse=True)[:top_k]

    results = []
    for i in sorted_indices:
        r = disease_mapping[class_id]["remedies"][i % len(disease_mapping[class_id]["remedies"])]
        results.append({
            "treatment": r.get("text", ""),
            "prevention": r.get("prevention", ""),
            "similarity": round(float(adjusted_scores[i]), 2)
        })
    return results

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(
    page_title="🍌 Banana Leaf Disease Detector",
    layout="centered"
)
st.title("🍌 Banana Leaf Disease Detection & Remedy Advisor")

uploaded_file = st.file_uploader(
    "Upload a banana leaf image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

symptom_text = st.text_area(
    "Describe visible symptoms (optional)",
    placeholder="e.g. yellow streaks, black spots, leaf wilting"
)
if uploaded_file:
    # ----------------------------
    # Display uploaded image
    # ----------------------------
    # ✅ Force RGB to avoid alpha channel
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # ----------------------------
    # Leaf classification (same as before)
    # ----------------------------
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    leaf_label, leaf_conf = predict_banana_leaf(temp_path)
    st.subheader("🌿 Leaf Identification")
    st.write(f"Prediction: **{leaf_label}**")
    st.write(f"Confidence: **{leaf_conf * 100:.2f}%**")

    # ----------------------------
    # Disease prediction (fixed)
    # ----------------------------
    if leaf_label == "banana_leaf":
        # ✅ Use PIL image directly, alpha-safe
        disease_label, disease_conf, probs = predict_banana_disease(image)

        if disease_label == "Disease not detected":
            st.warning("Disease not detected. Please consult an expert.")
        else:
            st.success(f"Disease: **{disease_label}**")
            st.info(f"Confidence: **{disease_conf * 100:.2f}%**")

            st.subheader("💊 Recommended Remedies")
            remedies = recommend_banana_remedy(
                symptom_text if symptom_text else disease_label,
                disease_label
            )

            if remedies:
                for r in remedies:
                    st.markdown(
                        f"- **Treatment:** {r['treatment']}  \n"
                        f"- **Prevention:** {r['prevention']}  \n"
                        f"_Similarity: {r['similarity']}%_"
                    )
            else:
                st.warning("No remedies found for this disease.")
    else:
        st.error("❌ This is NOT a banana leaf. Disease detection skipped.")

    # ----------------------------
    # Clean up temp file for leaf classifier
    # ----------------------------
    os.remove(temp_path)

import streamlit as st
from PIL import Image  
from rose_dis_inference import predict_leaf
from rose_remedy_engine import best_remedy

st.title("🌹 Rose Leaf Disease Detector & Remedy Advisor")

uploaded_file = st.file_uploader("Upload a rose leaf image", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"])

if uploaded_file:
    st.subheader("📷 Uploaded Leaf Image")

    image = Image.open(uploaded_file)
    st.image(image, use_container_width=True)

    # Save uploaded file temporarily
    with open("temp_leaf.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())


    # 1️⃣ Predict disease
    label, confidence = predict_leaf("temp_leaf.jpg")

    st.subheader("🦠 Disease Detected")
    st.write(label)
    st.write(f"Confidence: {confidence:.2f}")

    # 2️⃣ Fetch remedy
    remedy = best_remedy(label, confidence)

    st.subheader("💊 Recommended Treatment")
    for t in remedy.get("treatment", []):
        st.write("•", t)

    st.subheader("🛡 Prevention Tips")
    for p in remedy.get("prevention", []):
        st.write("•", p)

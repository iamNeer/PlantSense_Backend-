import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import numpy as np
import os

# =========================
# 1️⃣ Load JSON
# =========================
json_path = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_remedy.json"
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# =========================
# 2️⃣ Prepare text-level data
# =========================
all_texts = []          # list of text+prevention for TF-IDF
all_text_classes = []   # list of class_id corresponding to each text
disease_mapping = {}    # {class_id: {"disease":..., "remedies":[...]} }
class_texts = {}        # {class_id: combined text for class-level vector}

for item in data:
    cid = item["class_id"]
    text = item["text"] + " " + item.get("prevention", "")
    all_texts.append(text)
    all_text_classes.append(cid)

    # Combine all text for class-level vector
    if cid not in class_texts:
        class_texts[cid] = text
    else:
        class_texts[cid] += " " + text

    # Build disease mapping
    if cid not in disease_mapping:
        disease_mapping[cid] = {
            "disease": item["disease"].strip().lower(),
            "remedies": []
        }
    disease_mapping[cid]["remedies"].append({
        "text": item["text"],
        "prevention": item.get("prevention","")
    })

# =========================
# 3️⃣ TF-IDF Vectorizer
# =========================
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),       # unigrams + bigrams
    max_features=10000,      # max features for memory efficiency
    stop_words='english'
)
text_vectors_sparse = vectorizer.fit_transform(all_texts)
text_vectors = normalize(text_vectors_sparse).toarray()  # convert to dense

# =========================
# 4️⃣ Class-level vectors
# =========================
class_ids = list(class_texts.keys())
class_vectors = np.zeros((len(class_ids), text_vectors.shape[1]))
for i, cid in enumerate(class_ids):
    # all text indices of this class
    indices = [j for j, c in enumerate(all_text_classes) if c == cid]
    class_vectors[i] = text_vectors[indices].mean(axis=0)

# Normalize class vectors
class_vectors = normalize(class_vectors)

# =========================
# 5️⃣ Save vectorizer separately
# =========================
vectorizer_path = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\tfidf_vectorizer.pkl"
joblib.dump(vectorizer, vectorizer_path)
print(f"✅ TF-IDF vectorizer saved at {vectorizer_path}")

# =========================
# 6️⃣ Save full recommendation model
# =========================
model_path = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_recommendation_model_tfidf.pkl"
joblib.dump({
    "vectorizer_path": vectorizer_path,
    "class_ids": class_ids,
    "class_vectors": class_vectors,
    "text_vectors": text_vectors,
    "all_text_classes": all_text_classes,
    "disease_mapping": disease_mapping
}, model_path)
print(f"✅ Full TF-IDF recommendation model saved at {model_path}")

# =========================
# 7️⃣ Summary
# =========================
print(f"Total texts: {len(all_texts)}")
print(f"Total classes: {len(class_ids)}")
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# ================= LOAD DATA =================
with open("rose_remedy.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []
metadata = []

for item in data:
    disease = item["disease"].lower()

    # 🔥 VERY STRONG SEMANTIC ANCHORING
    combined_text = (
        f"{disease} {disease} maize maize disease disease "
        f"{item.get('remedy', '').lower()} "
        f"{item.get('prevention', '').lower()} "
        f"maize crop plant health monitoring treatment prevention control management"
    )

    texts.append(combined_text.strip())

    metadata.append({
        "class_id": item["class_id"],
        "disease": item["disease"],
        "remedy": item.get("remedy", ""),
        "prevention": item.get("prevention", "")
    })

# ================= TF-IDF VECTORIZATION =================
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True,
    min_df=1,
    max_features=6000,
    norm="l2"
)

X = vectorizer.fit_transform(texts)

# ================= SAVE MODELS =================
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(
    {
        "vectors": X,
        "metadata": metadata
    },
    "remedy_recommendation_model.pkl"
)

print("✅ Remedy recommendation vector model saved successfully")
print("📁 tfidf_vectorizer.pkl")
print("📁 remedy_recommendation_model.pkl")
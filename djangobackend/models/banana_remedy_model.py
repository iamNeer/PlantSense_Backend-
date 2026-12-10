import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ================= LOAD DATA =================
# Expected JSON format:
# [
#   {"class_id": 0, "disease": "black_sigatoka", "text": "...", "prevention": "..."},
#   {"class_id": 1, "disease": "healthy", "text": "...", "prevention": "..."}
# ]

with open("banana_remedy.json", "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []               # for classifier training
labels = []              # disease classes

remedy_texts = []        # for cosine similarity
remedy_classes = []      # class per remedy

disease_mapping = {}     # final output mapping

for item in data:
    combined_text = item["text"] + " " + item.get("prevention", "")

    # For classifier
    texts.append(combined_text)
    labels.append(item["class_id"])

    # For cosine similarity
    remedy_texts.append(combined_text)
    remedy_classes.append(item["class_id"])

    # Mapping
    if item["class_id"] not in disease_mapping:
        disease_mapping[item["class_id"]] = {
            "disease": item["disease"],
            "remedies": []
        }

    disease_mapping[item["class_id"]]["remedies"].append({
        "text": item["text"],
        "prevention": item.get("prevention", "")
    })

# ================= TF-IDF VECTOR =================
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    max_features=5000
)

X = vectorizer.fit_transform(texts)
remedy_vectors = vectorizer.transform(remedy_texts)

# ================= CLASSIFIER =================
classifier = LogisticRegression(
    max_iter=1000,
    solver="lbfgs",
    multi_class="auto"
)

classifier.fit(X, labels)

# ================= SAVE FILES =================
# 1️⃣ Save vectorizer
joblib.dump(vectorizer, "banana_tfidf_vectorizer.pkl")

# 2️⃣ Save single ML model file
joblib.dump({
    "classifier": classifier,
    "remedy_vectors": remedy_vectors,
    "remedy_classes": remedy_classes,
    "disease_mapping": disease_mapping
}, "banana_remedy_model.pkl")

print("✅ Banana remedy system trained and saved successfully")

# banana_model.py

import tensorflow as tf
import numpy as np

# -----------------------------
# Load Banana models once at startup
# -----------------------------
banana_model = tf.keras.models.load_model(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_leaf_classifier.keras"
)

banana_disease_model = tf.keras.models.load_model(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\banana_leaf_model_second.keras"
)

# -----------------------------
# Configuration constants (lowercase)
# -----------------------------
img_size_classifier = 224  # Input size for banana leaf classifier
img_size_disease = 224     # Input size for banana leaf disease model
disease_classes = ['black_sigatoka', 'healthy', 'insect_pest', 'moko', 'panama_disease']
threshold = 0.5  # Confidence threshold for disease detection

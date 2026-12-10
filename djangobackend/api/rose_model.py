# rose_model.py

import tensorflow as tf
import numpy as np

# Load models once at startup
rose_model = tf.keras.models.load_model(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_vs_notrose_classifier_final.keras"
)

disease_model = tf.keras.models.load_model(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_best_model_final.keras"
)

class_indices = np.load(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_class_indices.npy",
    allow_pickle=True
).item()

idx_to_class = {v: k for k, v in class_indices.items()}

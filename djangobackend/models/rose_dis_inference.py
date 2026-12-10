import numpy as np
import tensorflow as tf
from rose_dis_utils import preprocess_image

# -----------------------
# Load class indices
# -----------------------
CLASS_INDICES = np.load(
    r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_class_indices.npy",
    allow_pickle=True
).item()

# Reverse mapping
IDX_TO_CLASS = {v: k for k, v in CLASS_INDICES.items()}

# -----------------------
# Load Keras model ONCE
# -----------------------
@tf.keras.utils.register_keras_serializable()
def load_model():
    return tf.keras.models.load_model(
        r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\rose_leaf_best_model_final.keras"
    )

model = load_model()

# -----------------------
# Prediction function
# -----------------------
def predict_leaf(image_file, threshold=0.5):
    x = preprocess_image(image_file)
    preds = model.predict(x)[0]

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])

    if confidence < threshold:
        return "Disease not found, consult expert", confidence

    return IDX_TO_CLASS[idx], confidence

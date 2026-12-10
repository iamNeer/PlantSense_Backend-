# =====================================================
# Banana Leaf vs Not-Banana Leaf Classifier (PRODUCTION)
# Drift-Resistant | Long-Term Stable | MobileNetV3
# =====================================================

import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils import shuffle

# =====================================================
# CONFIG
# =====================================================
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25

DATASET_DIR = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\banana_vs_notbanana"
BANANA_DIR = os.path.join(DATASET_DIR, "banana_leaf")
NOT_BANANA_DIR = os.path.join(DATASET_DIR, "not_banana_leaf")

MODEL_PATH = "banana_leaf_classifier_production.keras"
LABELS_PATH = "labels.json"

np.random.seed(SEED)
tf.random.set_seed(SEED)

# =====================================================
# LOAD DATA
# =====================================================
def load_images(folder, label):
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(valid_ext)
    ]
    return [(f, label) for f in files]

banana_data = load_images(BANANA_DIR, 1)
not_banana_data = load_images(NOT_BANANA_DIR, 0)

data = shuffle(banana_data + not_banana_data, random_state=SEED)
split = int(0.8 * len(data))
train_data = data[:split]
val_data = data[split:]

print(f"Train samples: {len(train_data)} | Validation samples: {len(val_data)}")

# =====================================================
# DATA GENERATOR (with augmentation)
# =====================================================
def data_generator(data, augment=False):
    while True:
        data = shuffle(data)
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i:i + BATCH_SIZE]
            X, y = [], []
            for img_path, label in batch:
                img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
                img = img_to_array(img)
                if augment:
                    if np.random.rand() < 0.5:
                        img = tf.image.random_flip_left_right(img)
                    img = tf.image.random_brightness(img, 0.2)
                    img = tf.image.random_contrast(img, 0.7, 1.3)
                    img = tf.image.random_saturation(img, 0.7, 1.3)
                img = preprocess_input(img)
                X.append(img)
                y.append(label)
            yield np.array(X), np.array(y)

# =====================================================
# BUILD MODEL
# =====================================================
base_model = MobileNetV3Small(weights="imagenet", include_top=False,
                              input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Freeze all but last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(3e-6),
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.summary()

# =====================================================
# TRAIN MODEL
# =====================================================
model.fit(
    data_generator(train_data, augment=True),
    validation_data=data_generator(val_data, augment=False),
    steps_per_epoch=int(np.ceil(len(train_data)/BATCH_SIZE)),
    validation_steps=int(np.ceil(len(val_data)/BATCH_SIZE)),
    epochs=EPOCHS,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]
)

# =====================================================
# SAVE MODEL & LABELS
# =====================================================
model.save(MODEL_PATH)
with open(LABELS_PATH, "w") as f:
    json.dump(["not_banana_leaf", "banana_leaf"], f)

print("✅ Banana vs Not-Banana model saved")

# =====================================================
# INFERENCE FUNCTIONS
# =====================================================
def load_banana_model():
    model = load_model(MODEL_PATH)
    with open(LABELS_PATH, "r") as f:
        labels = json.load(f)
    return model, labels

banana_model, LABELS = load_banana_model()

def predict_banana_leaf(img_path, threshold_high=0.75, threshold_low=0.25):
    img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    prob = float(banana_model.predict(x)[0][0])

    if prob >= threshold_high:
        return {"is_banana_leaf": True, "label": "banana_leaf", "confidence": prob}
    elif prob <= threshold_low:
        return {"is_banana_leaf": False, "label": "not_banana_leaf", "confidence": 1 - prob}
    else:
        return {"is_banana_leaf": None, "label": "uncertain", "confidence": prob,
                "message": "Low confidence – image may be new leaf type or poor quality"}

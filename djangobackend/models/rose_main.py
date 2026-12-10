import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils import shuffle
from tensorflow.keras.utils import Sequence

# ==============================
# CONFIGURATION
# ==============================
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 25
SEED = 42

DATASET_DIR = r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\rose_vs_notrose"
MODEL_PATH = "rose_vs_notrose_classifier_final.keras"
LABELS_PATH = "rose_vs_notrose_labels.json"

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==============================
# LOAD FILE PATHS
# ==============================
def load_images(folder, label):
    return [(os.path.join(folder, f), label)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]

rose_data = load_images(os.path.join(DATASET_DIR, "rose_leaf"), 1)
not_rose_data = load_images(os.path.join(DATASET_DIR, "not_rose_leaf"), 0)

data = shuffle(rose_data + not_rose_data, random_state=SEED)
split = int(0.8 * len(data))
train_data = data[:split]
val_data = data[split:]

print(f"Train samples: {len(train_data)}, Validation samples: {len(val_data)}")

# ==============================
# SEQUENCE GENERATOR (supports sample weights)
# ==============================
class LeafDataSequence(Sequence):
    def __init__(self, data, batch_size=BATCH_SIZE, augment=False):
        self.data = data
        self.batch_size = batch_size
        self.augment = augment
        self.indices = np.arange(len(self.data))

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        X, y, sample_weights = [], [], []

        for i in batch_indices:
            path, label = self.data[i]
            img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
            img = img_to_array(img)

            # =================
            # Data Augmentation
            # =================
            if self.augment:
                if np.random.rand() < 0.5:
                    img = tf.image.flip_left_right(img)
                if np.random.rand() < 0.3:
                    img = tf.image.rot90(img)
                if np.random.rand() < 0.3:
                    img = tf.image.adjust_brightness(img, 0.1)

            img = preprocess_input(img)
            X.append(img)
            y.append(label)

            # =================
            # Sample Weight for ROSE Priority
            # =================
            sample_weights.append(2.0 if label == 1 else 1.0)

        return np.array(X, np.float32), np.array(y, np.float32), np.array(sample_weights, np.float32)

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

# ==============================
# CREATE SEQUENCES
# ==============================
train_seq = LeafDataSequence(train_data, batch_size=BATCH_SIZE, augment=True)
val_seq = LeafDataSequence(val_data, batch_size=BATCH_SIZE, augment=False)

# ==============================
# MODEL (Transfer Learning)
# ==============================
base_model = MobileNetV3Small(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # freeze backbone

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(1, activation="sigmoid")(x)  # binary classification

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==============================
# INITIAL TRAINING
# ==============================
history = model.fit(
    train_seq,
    validation_data=val_seq,
    epochs=EPOCHS,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
    ]
)

# ==============================
# FINE-TUNING TOP LAYERS
# ==============================
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_ft = model.fit(
    train_seq,
    validation_data=val_seq,
    epochs=10,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]
)

# ==============================
# SAVE MODEL & LABELS
# ==============================
model.save(MODEL_PATH)
with open(LABELS_PATH, "w") as f:
    json.dump(["not_rose_leaf", "rose_leaf"], f)

print("✅ ROSE vs NOT-ROSE model trained successfully")

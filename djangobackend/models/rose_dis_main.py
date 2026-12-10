# ================================
# Rose Leaf Disease Detection - Leaf-Only
# Best Model (EfficientNet-B0)
# ================================

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils import class_weight
from sklearn.model_selection import train_test_split

# -------------------------
# Leaf Dataset Paths
# -------------------------
healthy_path = r'C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\rose_disease\Fresh Leaf'
black_spot_path = r'C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\rose_disease\Black Spot'
mildew_path = r'C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\rose_disease\Downy Mildew'

# -------------------------
# Create DataFrame
# -------------------------
def create_df(path, label):
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp')
    files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(valid_ext)]
    return pd.DataFrame({'filename': files, 'label': label})

df_healthy = create_df(healthy_path, 'Healthy')
df_black = create_df(black_spot_path, 'Black Spot')
df_mildew = create_df(mildew_path, 'Downy Mildew')

df = pd.concat([df_healthy, df_black, df_mildew]).reset_index(drop=True)
df = df.sample(frac=1, random_state=42)  # shuffle

# -------------------------
# Train/Validation Split
# -------------------------
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# -------------------------
# Image Generators
# -------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_datagen.flow_from_dataframe(
    train_df,
    x_col='filename',
    y_col='label',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_gen = val_datagen.flow_from_dataframe(
    val_df,
    x_col='filename',
    y_col='label',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# -------------------------
# Class Weights
# -------------------------
cw = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = {train_gen.class_indices[k]: cw[i] for i, k in enumerate(train_gen.class_indices.keys())}

# -------------------------
# Build EfficientNetB0 Model
# -------------------------
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=IMG_SIZE+(3,))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(len(train_gen.class_indices), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

# Freeze base initially
for layer in base_model.layers:
    layer.trainable = False

# -------------------------
# Compile Model - Phase 1
# -------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Callbacks
# -------------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint('rose_leaf_best_model.keras', monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

# -------------------------
# Train Head Only - Phase 1
# -------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=40,
    class_weight=class_weights,
    callbacks=callbacks
)

# -------------------------
# Fine-Tune Last Layers - Phase 2
# -------------------------
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_finetune = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    class_weight=class_weights,
    callbacks=callbacks
)

# -------------------------
# Save Final Model
# -------------------------
model.save('rose_leaf_best_model_final.keras')

# -------------------------
# Convert to TFLite for Deployment
# -------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open("rose_leaf_best_model.tflite", "wb") as f:
    f.write(tflite_model)

# -------------------------
# Save Class Indices
# -------------------------
np.save("rose_leaf_class_indices.npy", train_gen.class_indices)

# -------------------------
# Prediction Function - Leaf Only
# -------------------------
try:
    from tensorflow.keras.utils import load_img, img_to_array
except ImportError:
    from tensorflow.keras.preprocessing.image import load_img, img_to_array

def predict_leaf(img_path, model, class_indices=train_gen.class_indices, threshold=0.5):
    img = load_img(img_path, target_size=IMG_SIZE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    pred = model.predict(x)[0]
    class_idx = int(np.argmax(pred))
    confidence = float(pred[class_idx])
    if confidence < threshold:
        return "Disease not found, consult expert", None
    # map class
    for key, value in class_indices.items():
        if value == class_idx:
            return key, confidence

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils import class_weight
from sklearn.model_selection import train_test_split

# =====================================================
# Config
# =====================================================
IMG_SIZE = (299, 299)  # Higher resolution for small spots
BATCH_SIZE = 16
CLASS_NAMES = ['black_sigatoka', 'healthy', 'insect_pest', 'moko', 'panama']

DISEASE_PATHS = {
    "black_sigatoka": r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\banana_disease\black_sigatoka",
    "healthy": r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\banana_disease\healthy",
    "insect_pest": r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\banana_disease\insect_pest",
    "moko": r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\banana_disease\moko",
    "panama": r"C:\Users\niren\OneDrive\Desktop\minorproject\djangobackend\models\dataset\disease_classification\banana_disease\panama"
}

# =====================================================
# Create dataset DataFrame
# =====================================================
def create_df(path, label):
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp')
    files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(valid_ext)]
    return pd.DataFrame({'filename': files, 'label': label})

dfs = [create_df(DISEASE_PATHS[name], name) for name in CLASS_NAMES]
df = pd.concat(dfs).reset_index(drop=True)
df = df.sample(frac=1, random_state=42)

train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# =====================================================
# Leaf-only extraction function
# =====================================================
def leaf_crop(img_path, target_size=IMG_SIZE):
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        leaf = img_rgb[y:y+h, x:x+w]
    else:
        leaf = img_rgb
    
    leaf = cv2.resize(leaf, target_size)
    return img_to_array(leaf)

# =====================================================
# Custom Leaf Data Generator
# =====================================================
from tensorflow.keras.utils import Sequence

class LeafDataGenerator(Sequence):
    def __init__(self, df, batch_size, img_size, class_names, augmentor=None, shuffle=True):
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.class_names = class_names
        self.augmentor = augmentor
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.df))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.df)/self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, idx):
        batch_indexes = self.indexes[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_imgs = []
        batch_labels = []

        for i in batch_indexes:
            row = self.df.iloc[i]
            img = leaf_crop(row['filename'], target_size=self.img_size)
            if self.augmentor:
                img = self.augmentor.random_transform(img)
            batch_imgs.append(preprocess_input(img))
            
            label_idx = self.class_names.index(row['label'])
            one_hot = np.zeros(len(self.class_names))
            one_hot[label_idx] = 1
            batch_labels.append(one_hot)

        return np.array(batch_imgs), np.array(batch_labels)

# =====================================================
# Augmentation
# =====================================================
train_aug = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=[0.8,1.2],
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.6,1.4],
    fill_mode='nearest'
)

# Generators
train_generator = LeafDataGenerator(train_df, BATCH_SIZE, IMG_SIZE, CLASS_NAMES, augmentor=train_aug)
val_generator = LeafDataGenerator(val_df, BATCH_SIZE, IMG_SIZE, CLASS_NAMES, augmentor=None)

# Compute class weights
cw = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.arange(len(CLASS_NAMES)),
    y=[CLASS_NAMES.index(lbl) for lbl in train_df['label']]
)
class_weights = {i: cw[i] for i in range(len(CLASS_NAMES))}

# =====================================================
# Build MobileNetV2 Model
# =====================================================
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE+(3,))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(len(CLASS_NAMES), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=output)

# Freeze base layers initially
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint('banana_leaf_model_mobilenetv2_leafonly.keras', monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

# =====================================================
# Train frozen base
# =====================================================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=25,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================================
# Fine-tune last layers
# =====================================================
for layer in base_model.layers[-100:]:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================================
# Save final model
# =====================================================
model.save('banana_leaf_dis_model_leafonly_final.keras')

# =====================================================
# Leaf-only Prediction Function
# =====================================================
def predict_leaf_only(img_path, model, class_names=CLASS_NAMES, threshold=0.5):
    x = leaf_crop(img_path, target_size=IMG_SIZE)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    
    pred = model.predict(x)[0]
    class_idx = np.argmax(pred)
    confidence = pred[class_idx]

    if confidence >= threshold:
        return class_names[class_idx], float(confidence)
    else:
        return "Disease not found, consult an expert", None

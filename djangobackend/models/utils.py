import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_images(rose_path, notrose_path, img_size):
    """
    Load and normalize images for rose vs not-rose classification.

    Args:
        rose_path (str): Path to rose images.
        notrose_path (str): Path to non-rose images.
        img_size (int): Image width and height.

    Returns:
        images (np.ndarray): Normalized image data [0-1].
        labels (np.ndarray): Labels (1=rose, 0=not-rose).
    """
    images, labels = [], []

    for folder, label in [(rose_path, 1), (notrose_path, 0)]:
        for filename in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, filename))
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            images.append(img)
            labels.append(label)

    images = np.array(images, dtype=np.float32) / 255.0
    labels = np.array(labels, dtype=np.int32)

    return images, labels

def load_disease_images(healthy_path, black_spot_path, mildew_path, img_size):
    """
    Load and normalize images for rose disease classification.

    Args:
        healthy_path (str): Path to healthy images.
        black_spot_path (str): Path to black spot images.
        mildew_path (str): Path to downy mildew images.
        img_size (int): Image width and height.

    Returns:
        images (np.ndarray): Normalized image data [0-1].
        labels (np.ndarray): Labels (0=healthy, 1=black spot, 2=mildew).
    """
    images, labels = [], []

    for folder, label in [(healthy_path, 0), (black_spot_path, 1), (mildew_path, 2)]:
        for filename in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, filename))
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            images.append(img)
            labels.append(label)

    images = np.array(images, dtype=np.float32) / 255.0
    labels = np.array(labels, dtype=np.int32)

    return images, labels

def create_datagen():
    """
    Create a Keras ImageDataGenerator for data augmentation.

    Returns:
        ImageDataGenerator: Configured for rotation, shift, shear, zoom, and flip.
    """
    return ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

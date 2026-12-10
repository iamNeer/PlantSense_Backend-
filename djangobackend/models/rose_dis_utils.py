import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input

try:
    from tensorflow.keras.utils import load_img, img_to_array
except ImportError:
    from tensorflow.keras.preprocessing.image import load_img, img_to_array


IMG_SIZE = (224, 224)

def preprocess_image(img_file):
    img = load_img(img_file, target_size=IMG_SIZE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

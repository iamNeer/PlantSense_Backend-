import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, MaxPooling2D, GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ================================
# TOMATO DISEASE CNN (FROM SCRATCH)
# Classes:
# 0 - Bacterial Spot
# 1 - Early Blight
# 2 - Late Blight
# ================================
def create_tomato_disease_cnn_from_scratch(img_size=224, num_classes=3):
    """
    Create a CNN from scratch for tomato disease classification.
    Learns all features directly from your dataset.
    """

    inputs = Input(shape=(img_size, img_size, 3))

    # Block 1
    x = Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.2)(x)

    # Block 2
    x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.3)(x)

    # Block 3
    x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.4)(x)

    # Block 4
    x = Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    x = Dropout(0.4)(x)

    # Global pooling + Dense head
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    # Build model
    model = Model(inputs=inputs, outputs=outputs)

    # Compile
    model.compile(
        optimizer=Adam(1e-4),  # slightly higher LR since training from scratch
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# Example usage
if __name__ == "__main__":
    model = create_tomato_disease_cnn_from_scratch()
    model.summary()

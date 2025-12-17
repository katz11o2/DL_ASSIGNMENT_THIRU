from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Input
)
from tensorflow.keras.models import Model
from tensorflow.keras.initializers import HeNormal

def build_alexnet_improved(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    # -------- Feature Extraction --------
    # Conv Block 1
    x = Conv2D(
        96, (11, 11), strides=4, padding='same',
        activation='relu', kernel_initializer=HeNormal()
    )(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(3, 3), strides=2)(x)

    # Conv Block 2
    x = Conv2D(
        256, (5, 5), padding='same',
        activation='relu', kernel_initializer=HeNormal()
    )(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(pool_size=(3, 3), strides=2)(x)

    # Conv Block 3
    x = Conv2D(384, (3, 3), padding='same',
               activation='relu', kernel_initializer=HeNormal())(x)
    x = Conv2D(384, (3, 3), padding='same',
               activation='relu', kernel_initializer=HeNormal())(x)
    x = Conv2D(256, (3, 3), padding='same',
               activation='relu', kernel_initializer=HeNormal())(x)
    x = MaxPooling2D(pool_size=(3, 3), strides=2)(x)

    # -------- Classifier --------
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu',
              kernel_initializer=HeNormal())(x)
    x = Dropout(0.5)(x)

    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs, name="AlexNetImproved")
    return model


# Example usage
input_shape = (224, 224, 3)
num_classes = 1000

model = build_alexnet_improved(input_shape, num_classes)
model.summary()

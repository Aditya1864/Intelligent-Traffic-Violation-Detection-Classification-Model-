import tensorflow as tf

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    SeparableConv2D,
    BatchNormalization,
    ReLU,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    Add
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import ModelCheckpoint

import matplotlib.pyplot as plt

# =====================================
# DATASET PATH
# =====================================

dataset_path = "../dataset"

# =====================================
# IMAGE SETTINGS
# =====================================

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 16

# =====================================
# DATA AUGMENTATION
# =====================================

datagen = ImageDataGenerator(
    rescale=1./255,

    validation_split=0.2,

    rotation_range=20,
    zoom_range=0.2,

    horizontal_flip=True
)

# =====================================
# TRAIN DATA
# =====================================

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

# =====================================
# VALIDATION DATA
# =====================================

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# =====================================
# HYBRID CNN MODEL
# =====================================

inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

# ----- Block 1 -----

x = Conv2D(32, (3,3), padding='same')(inputs)
x = BatchNormalization()(x)
x = ReLU()(x)

shortcut = x

# ----- Block 2 -----

x = SeparableConv2D(32, (3,3), padding='same')(x)
x = BatchNormalization()(x)
x = ReLU()(x)

# ----- Residual Connection -----

x = Add()([x, shortcut])

x = MaxPooling2D((2,2))(x)

# ----- Block 3 -----

x = SeparableConv2D(64, (3,3), padding='same')(x)
x = BatchNormalization()(x)
x = ReLU()(x)

x = MaxPooling2D((2,2))(x)

# ----- Block 4 -----

x = Conv2D(128, (3,3), padding='same')(x)
x = BatchNormalization()(x)
x = ReLU()(x)

x = MaxPooling2D((2,2))(x)

# ----- Classification Head -----

x = GlobalAveragePooling2D()(x)

x = Dense(128, activation='relu')(x)

x = Dropout(0.5)(x)

outputs = Dense(1, activation='sigmoid')(x)

# =====================================
# CREATE MODEL
# =====================================

model = Model(inputs, outputs)

# =====================================
# COMPILE MODEL
# =====================================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =====================================
# MODEL SUMMARY
# =====================================

model.summary()

# =====================================
# CHECKPOINT CALLBACK
# =====================================

checkpoint = ModelCheckpoint(
    "../models/best_hybrid_model.h5",
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# =====================================
# TRAIN MODEL
# =====================================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    callbacks=[checkpoint]
)

# =====================================
# SAVE FINAL MODEL
# =====================================

model.save("../models/hybrid_model.h5")

print("Hybrid CNN Model Saved!")

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Hybrid CNN Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.savefig("../outputs/graphs/hybrid_accuracy.png")

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Hybrid CNN Loss')

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.savefig("../outputs/graphs/hybrid_loss.png")

print("Graphs Saved Successfully!")
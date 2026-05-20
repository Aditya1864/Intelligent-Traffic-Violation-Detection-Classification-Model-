import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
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
# LOAD MOBILENETV2
# =====================================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
)

# Freeze pretrained layers

base_model.trainable = False

# =====================================
# BUILD MODEL
# =====================================

model = Sequential([

    base_model,

    GlobalAveragePooling2D(),

    Dense(128, activation='relu'),

    Dropout(0.5),

    Dense(1, activation='sigmoid')

])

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
    "../models/best_mobilenet_model.h5",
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

model.save("../models/mobilenet_model.h5")

print("MobileNetV2 Model Saved!")

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('MobileNetV2 Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.savefig("../outputs/graphs/mobilenet_accuracy.png")

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(figsize=(8,5))

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('MobileNetV2 Loss')

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.savefig("../outputs/graphs/mobilenet_loss.png")

print("Graphs Saved Successfully!")
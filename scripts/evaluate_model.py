import tensorflow as tf
import pandas as pd
import numpy as np
import time

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==========================================
# DATASET SETTINGS
# ==========================================

dataset_path = "../dataset"

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 16

# ==========================================
# VALIDATION DATA
# ==========================================

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# ==========================================
# MODEL DETAILS
# ==========================================

models = {

    "Basic CNN": {
        "path": "../models/basic_cnn_model.h5",
        "HL": "ReLU",
        "OL": "Sigmoid",
        "epochs": 15
    },

    "MobileNetV2": {
        "path": "../models/best_mobilenet_model.h5",
        "HL": "ReLU",
        "OL": "Sigmoid",
        "epochs": 15
    },

    "DenseNet121": {
        "path": "../models/best_densenet_model.h5",
        "HL": "ReLU",
        "OL": "Sigmoid",
        "epochs": 15
    },

    "Hybrid CNN": {
        "path": "../models/best_hybrid_model.h5",
        "HL": "ReLU",
        "OL": "Sigmoid",
        "epochs": 15
    }
}

# ==========================================
# RESULTS STORAGE
# ==========================================

results = []

# ==========================================
# EVALUATE MODELS
# ==========================================

for model_name, info in models.items():

    print(f"\nEvaluating {model_name}...\n")

    # Load model

    model = tf.keras.models.load_model(info["path"])

    # Start timer

    start_time = time.time()

    # Evaluate

    loss, accuracy = model.evaluate(val_data)

    # Predictions

    predictions = model.predict(val_data)

    predicted_classes = (predictions > 0.5).astype(int)

    true_classes = val_data.classes

    # Stop timer

    end_time = time.time()

    total_time = round(end_time - start_time, 2)

    # Metrics

    precision = precision_score(
        true_classes,
        predicted_classes,
        zero_division=0
    )

    recall = recall_score(
        true_classes,
        predicted_classes,
        zero_division=0
    )

    f1 = f1_score(
        true_classes,
        predicted_classes,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        true_classes,
        predictions
    )

    # Trainable Parameters

    trainable_params = np.sum(
        [np.prod(v.shape) for v in model.trainable_weights]
    )

    # Store Results

    results.append({

        "Model": model_name,

        "HL": info["HL"],

        "OL": info["OL"],

        "Epochs": info["epochs"],

        "Precision": round(precision, 4),

        "Recall": round(recall, 4),

        "F1": round(f1, 4),

        "ROC-AUC": round(roc_auc, 4),

        "Time(sec)": total_time,

        "No. of trainable params": int(trainable_params),

        "Test Accuracy": round(accuracy, 4),

        "Test Loss": round(loss, 4)
    })

# ==========================================
# CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(results)

# ==========================================
# DISPLAY TABLE
# ==========================================

print("\n")
print("=" * 100)
print("FINAL BENCHMARKING TABLE")
print("=" * 100)

print(df)

# ==========================================
# SAVE CSV
# ==========================================

df.to_csv(
    "../outputs/final_benchmark_table.csv",
    index=False
)

print("\nBenchmark table saved successfully!")
# Image Classification Model Benchmark

A TensorFlow/Keras project that trains and compares several convolutional neural networks for **binary image classification**. It includes a custom hybrid architecture (separable convolutions + residual connection) alongside standard CNNs and transfer-learning baselines, then evaluates them on a shared validation split.

## Features

- **Multiple architectures**: Basic CNN, MobileNetV2, DenseNet121, ResNet50, and a custom Hybrid CNN
- **Consistent training setup**: 128×128 inputs, batch size 16, 80/20 train–validation split, 15 epochs
- **Data augmentation**: rotation, zoom, and horizontal flip (DenseNet uses additional shifts and shear)
- **Checkpointing**: best validation-accuracy weights saved for transfer-learning and hybrid models
- **Benchmarking**: precision, recall, F1, ROC-AUC, inference time, and parameter counts
- **Training curves**: accuracy and loss plots saved under `outputs/graphs/`

## Project structure

```
.
├── dataset/                 # Your images (see below) — not included in repo
├── models/                  # Saved .h5 weights (created when you train)
├── outputs/
│   ├── graphs/              # Training accuracy/loss plots
│   └── final_benchmark_table.csv
├── scripts/
│   ├── train_basic_cnn.py
│   ├── train_mobilenet.py
│   ├── train_densenet.py
│   ├── train_resnet.py
│   ├── train_hybrid_model.py
│   └── evaluate_model.py
├── requirements.txt
└── README.md
```

## Dataset layout

Place your data in a `dataset` folder at the **project root** (sibling to `scripts/`). Use Keras `flow_from_directory` layout with **two class subfolders**:

```
dataset/
├── class_0/    # e.g. negative / normal
│   ├── img1.jpg
│   └── ...
└── class_1/    # e.g. positive / abnormal
    ├── img1.jpg
    └── ...
```

Supported formats include common image types (JPEG, PNG, etc.) via Pillow. The scripts use `class_mode='binary'` and a **20% validation split** (`validation_split=0.2`).

## Requirements

- Python 3.8+ recommended
- GPU optional but helpful for transfer-learning models

Install dependencies:

```bash
pip install -r requirements.txt
```

| Package        | Role                          |
|----------------|-------------------------------|
| tensorflow     | Models, training, evaluation  |
| numpy, pandas  | Metrics and benchmark table   |
| scikit-learn   | Precision, recall, F1, ROC-AUC|
| matplotlib     | Training curves                 |
| pillow, h5py   | Images and model I/O          |
| opencv-python  | Image utilities (if extended)   |

## Usage

Run all commands from the `scripts` directory so relative paths resolve correctly:

```bash
cd scripts
```

### Train models

Train each architecture separately (order does not matter):

```bash
python train_basic_cnn.py
python train_mobilenet.py
python train_densenet.py
python train_resnet.py
python train_hybrid_model.py
```

**Saved artifacts**

| Script                 | Output file(s)                          |
|------------------------|-----------------------------------------|
| `train_basic_cnn.py`   | `models/basic_cnn_model.h5`             |
| `train_mobilenet.py`   | `models/best_mobilenet_model.h5`        |
| `train_densenet.py`    | `models/best_densenet_model.h5`         |
| `train_resnet.py`      | `models/best_resnet_model.h5`           |
| `train_hybrid_model.py`| `models/best_hybrid_model.h5`, `models/hybrid_model.h5` |

Training plots are written to `outputs/graphs/` (e.g. `hybrid_accuracy.png`, `hybrid_loss.png`).

### Evaluate and benchmark

After training the models used in the benchmark script:

```bash
python evaluate_model.py
```

This loads the validation set, scores **Basic CNN**, **MobileNetV2**, **DenseNet121**, and **Hybrid CNN**, prints a comparison table, and saves `outputs/final_benchmark_table.csv`.

> **Note:** `train_resnet.py` is included for experimentation; `evaluate_model.py` does not currently include ResNet50 in the benchmark table.

## Model overview

| Model        | Type              | Highlights                                      |
|--------------|-------------------|-------------------------------------------------|
| Basic CNN    | From scratch      | 3 conv blocks + dense head                      |
| MobileNetV2  | Transfer learning | ImageNet backbone, frozen; lightweight head     |
| DenseNet121  | Transfer learning | ImageNet backbone, frozen; Adam lr = 1e-4       |
| ResNet50     | Transfer learning | ImageNet backbone, frozen                       |
| Hybrid CNN   | Custom            | Conv + separable conv + residual skip + GAP     |

Shared head for most models: **ReLU** hidden layer (128 units), **dropout 0.5**, **sigmoid** output for binary labels. Optimizer: **Adam** with `binary_crossentropy` loss.

## Sample benchmark results

Results depend on your dataset. Example metrics from a prior run on the validation split:

| Model        | Test Accuracy | F1    | ROC-AUC | Trainable params |
|--------------|---------------|-------|---------|------------------|
| MobileNetV2  | 0.7000        | 0.6170| 0.7797  | 164,097          |
| DenseNet121  | 0.6833        | 0.6346| 0.7822  | 131,329          |
| Basic CNN    | 0.5917        | 0.5333| 0.6089  | 3,304,769        |
| Hybrid CNN   | 0.5833        | 0.5192| 0.6153  | 95,649           |

See `outputs/final_benchmark_table.csv` for the full table (precision, recall, loss, inference time, etc.).

## Configuration

Shared defaults (edit in each script if needed):

| Setting            | Value   |
|--------------------|---------|
| Image size         | 128×128 |
| Batch size         | 16      |
| Epochs             | 15      |
| Validation split   | 20%     |
| Prediction threshold | 0.5   |

## Troubleshooting

- **`dataset` not found**: Ensure `dataset/` exists at the project root with two class subfolders.
- **Missing model on evaluate**: Train the corresponding script first; paths in `evaluate_model.py` must match saved filenames.
- **Out of memory**: Lower `BATCH_SIZE` or image dimensions in the training scripts.
- **Slow first run**: Transfer-learning scripts download ImageNet weights on first use.
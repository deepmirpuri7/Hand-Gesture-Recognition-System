"""
YOLO-based training script for the Sign Language Detection System.

This replaces the old TensorFlow CNN training and uses the Ultralytics YOLO
API instead. Make sure you have:
  - The `ultralytics` package installed
  - A properly formatted YOLO dataset at `DATA_DIR`
  - The base YOLO weights file available (e.g. `yolo26n.pt`)
"""

import os
import json

from ultralytics import YOLO


# --- Training configuration ---

# Path to your YOLO dataset configuration (YAML)
# We just created `dataset/data.yaml` to describe the dataset.
DATA_DIR = "dataset/data.yaml"

# Base YOLO model to start from (pretrained weights)
BASE_MODEL_WEIGHTS = "yolo26n.pt"

# Training hyperparameters
EPOCHS = 15
IMG_SIZE = 640
BATCH_SIZE = 16
WORKERS = 8
DEVICE = "cpu"  # change to "0" (or "0,1") if you have GPU(s)

# Where YOLO will save runs and best weights
PROJECT_NAME = "runs"
RUN_NAME = "sign_yolo"


def train_yolo():
    """
    Train a YOLO model for sign-language detection using the Ultralytics API.
    """
    # Load base model (pretrained on COCO or your chosen weights)
    model = YOLO(BASE_MODEL_WEIGHTS)

    # Start training
    results = model.train(
        data=DATA_DIR,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        project=PROJECT_NAME,
        name=RUN_NAME,
        device=DEVICE,
        verbose=True,
    )

    # Print path to best weights
    best_weights = getattr(getattr(model, "trainer", None), "best", None)
    if best_weights:
        print(f"\nBest YOLO weights saved to: {best_weights}")
    else:
        print("\nTraining finished, but best weights path was not found on trainer.")

    # Try to export class names (if available in dataset config)
    trainer = getattr(model, "trainer", None)
    if trainer and getattr(trainer, "data", None):
        names = trainer.data.get("names")
        if names:
            os.makedirs("model", exist_ok=True)
            class_names_path = os.path.join("model", "yolo_class_names.json")
            with open(class_names_path, "w") as f:
                json.dump(names, f)
            print(f"YOLO class names saved to: {class_names_path}")

    return results


if __name__ == "__main__":
    # NOTE: The 'dataset/' directory must be readable from this script's
    # working directory. If you see a 'Permission denied: \"dataset/\"' error,
    # check Windows file permissions or move the dataset inside this project
    # folder with full read access for your user.
    train_yolo()


from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os

IMG_SIZE = 64
BATCH_SIZE = 32
DATA_DIR = 'dataset/'

# List all models you want to evaluate
MODEL_PATHS = [
    'model/sign_model.h5',          # CNN trained by train_model.py
    'model/rps_best_cnn.h5',        # Best CNN checkpoint
    'model/rps_transfer_learning.h5',  # Transfer learning model (if trained)
    'model/rps_vgg16.h5',           # Base MobileNet/VGG-style model (if present)
]

# Data generator (same validation split as training)
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

val_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

y_true = val_generator.classes

class_indices = val_generator.class_indices
idx_to_class = {v: k for k, v in class_indices.items()}
labels = [idx_to_class[i] for i in range(len(idx_to_class))]

for path in MODEL_PATHS:
    if not os.path.exists(path):
        print(f"\n=== Skipping {path} (file not found) ===")
        continue

    print(f"\n==============================")
    print(f"Evaluating model: {path}")
    print(f"==============================")

    model = load_model(path)

    pred_probs = model.predict(val_generator)
    y_pred = np.argmax(pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=labels))
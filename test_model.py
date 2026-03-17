"""
Test script to check if downloaded models work with the project
"""
from tensorflow.keras.models import load_model
import os

print("Testing available models...\n")

# Check existing models
models_to_test = [
    'model/sign_model.h5',
    'model/rps_vgg16.h5'
]

for model_path in models_to_test:
    if os.path.exists(model_path):
        print(f"Testing: {model_path}")
        try:
            model = load_model(model_path)
            print(f"  ✓ Model loaded successfully")
            print(f"  Input shape: {model.input_shape}")
            print(f"  Output shape: {model.output_shape}")
            print(f"  Number of parameters: {model.count_params():,}")
            
            # Try to get class names if possible
            try:
                # Check if model has class names attribute
                if hasattr(model, 'class_names'):
                    print(f"  Classes: {model.class_names}")
            except:
                pass
                
            print()
        except Exception as e:
            print(f"  ✗ Error loading model: {e}\n")
    else:
        print(f"  ✗ Model not found: {model_path}\n")

print("\nNote: The rps_vgg16.h5 is a base MobileNetV2 model that needs fine-tuning.")
print("Run 'python train_transfer_learning.py' to fine-tune it on your rock-paper-scissors data.")



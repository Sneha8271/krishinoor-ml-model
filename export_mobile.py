import torch
from torchvision import models
import torch.nn as nn
from torch.utils.mobile_optimizer import optimize_for_mobile

import json

def export_for_android(model_path="best_model.pth", output_path="model_mobile.ptl"):
    """
    Exports a trained PyTorch model for on-device inference using PyTorch Mobile.
    This creates a .ptl (PyTorch Lite) file tailored for Android Studio / Kotlin natively.
    """
    print("Loading model for mobile optimization...")
    with open("classes.json", "r") as f:
        num_classes = len(json.load(f))
    print(f"Detected {num_classes} classes from classes.json")
    # Initialize the base MobileNetV2 architecture with identical classifier head to train.py
    model = models.mobilenet_v2(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    except FileNotFoundError:
        print(f"Error: {model_path} not found. Ensure training is finished.")
        return
        
    model.eval()

    # Step 1: Trace the model
    # PyTorch requires executing a dummy input through the network to trace memory operations inside C++
    print("Tracing model via dummy tensor...")
    dummy_input = torch.rand(1, 3, 224, 224)
    traced_script_module = torch.jit.trace(model, dummy_input)
    
    # Step 2: Optimize for mobile deployments (smaller size, faster backend inference)
    print("Optimizing trace mapping for Android bindings...")
    traced_script_module_optimized = optimize_for_mobile(traced_script_module)
    
    # Step 3: Save the model using the Lite Interpreter format (.ptl)
    traced_script_module_optimized._save_for_lite_interpreter(output_path)
    
    print(f"Successfully exported highly optimized PyTorch Mobile model to: {output_path}")
    print("Instructions -> Place this .ptl file inside your Android app's `src/main/assets/` folder.")

if __name__ == "__main__":
    export_for_android()

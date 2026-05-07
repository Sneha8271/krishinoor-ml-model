import torch
from model import get_model

import json

def export_to_onnx(model_path, output_path="model.onnx"):
    """
    Exports a trained PyTorch model to ONNX format.
    ONNX format can be used directly or converted to TFLite for React Native.
    """
    device = torch.device("cpu")
    
    # Load model
    with open("classes.json", "r") as f:
        num_classes = len(json.load(f))
    model = get_model(num_classes=num_classes, model_type='mobilenet_v2', pretrained=False)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model weights loaded successfully.")
    except FileNotFoundError:
        print(f"Error: model file {model_path} not found. Please train the model first.")
        return

    model.eval()

    # Dummy input indicating (Batch Size, Channels, Height, Width)
    dummy_input = torch.randn(1, 3, 224, 224)

    print(f"Exporting model to {output_path}...")
    torch.onnx.export(
        model, 
        dummy_input, 
        output_path, 
        export_params=True,
        opset_version=11, 
        do_constant_folding=True, 
        input_names=['input'], 
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print("Successfully exported to ONNX.")

if __name__ == "__main__":
    export_to_onnx("best_model.pth")

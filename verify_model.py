import torch
from torchvision import models
import torch.nn as nn
import json

def verify_mapping():
    # Load classes
    with open("classes.json", "r") as f:
        classes = json.load(f)
    num_classes = len(classes)
    
    # Load model
    model = models.mobilenet_v2(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
    
    print(f"Model has {num_classes} output neurons.")
    for i, name in enumerate(classes):
        print(f"Index {i}: {name}")

    print("\nVerifying weights...")
    # There's no reliable way to 'read' class names from weights alone, 
    # but we can check if the model favors the expected apple healthy index.
    
if __name__ == "__main__":
    verify_mapping()

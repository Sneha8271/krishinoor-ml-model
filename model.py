import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes, model_type='mobilenet_v2', pretrained=True, freeze_features=False):
    """
    Returns a model with a replaced classifier head to match the number of classes.
    """
    if model_type == 'mobilenet_v2':
        # MobileNetV2 is fast and lightweight, perfect for mobile apps
        model = models.mobilenet_v2(pretrained=pretrained)
        
        if freeze_features:
            for param in model.parameters():
                param.requires_grad = False
                
        # MobileNetV2 classifier is a Sequential, we replace the last Linear layer
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
    elif model_type == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    return model

if __name__ == "__main__":
    test_model = get_model(num_classes=38, model_type='mobilenet_v2')
    print("Model Architecture:")
    print(test_model)


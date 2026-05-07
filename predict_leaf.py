import torch
from torchvision import models, transforms
import torch.nn as nn
from PIL import Image
import json

def test_inference(image_path="test_leaf.png", model_path="best_model.pth"):
    # Load classes
    with open("classes.json", "r") as f:
        classes = json.load(f)
    num_classes = len(classes)
    
    # Load model
    model = models.mobilenet_v2(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    # Transform
    # Exactly matching Android: Resize(256) -> CenterCrop(224)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        conf, pred = torch.max(probabilities, 0)
        
    print(f"Prediction: {classes[pred.item()]}")
    print(f"Confidence: {conf.item()*100:.2f}%")
    
    # Show top 3
    top3_prob, top3_idx = torch.topk(probabilities, 3)
    print("\nTop 3 Predictions:")
    for i in range(3):
        print(f"{classes[top3_idx[i].item()]}: {top3_prob[i].item()*100:.2f}%")

if __name__ == "__main__":
    test_inference()

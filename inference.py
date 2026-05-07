import json
import torch
from torchvision import transforms
from PIL import Image
from model import get_model

class PlantDiseaseAnalyzer:
    """
    A Field-Ready inference pipeline that takes an image and outputs 
    structured data: Plant Type, Health Status, Disease Type, and Severity.
    """
    def __init__(self, model_path="best_model.pth", class_map_path="classes.json"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            with open(class_map_path, "r") as f:
                self.classes = json.load(f)
        except FileNotFoundError:
            raise Exception(f"Class map {class_map_path} not found. Ensure you run train.py first to generate it.")
            
        self.num_classes = len(self.classes)
        self.model = get_model(num_classes=self.num_classes, model_type='mobilenet_v2', pretrained=False)
        
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        except FileNotFoundError:
            raise Exception(f"Model weights {model_path} not found. Please train the model.")
            
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _estimate_severity(self, confidence, status):
        """
        Since the New Plant Diseases Dataset lacks explicit severity labels,
        this provides a synthetic baseline estimation based on model confidence heuristics.
        A very high confidence disease prediction might correlate with obvious (severe) symptoms.
        """
        if status == "Healthy":
            return "None"
            
        if confidence > 0.95:
            return "Severe"
        elif confidence > 0.80:
            return "Moderate"
        else:
            return "Mild"

    def analyze(self, image_path):
        """Analyzes an image and returns structured data."""
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            
        confidence_score = confidence.item()
        predicted_class_name = self.classes[predicted_idx.item()]
        
        # Kaggle Dataset format is typically: "Plant___Disease"
        parts = predicted_class_name.split('___')
        
        # Fallback parsing just in case class names format slightly differs
        if len(parts) == 2:
            plant_type = parts[0].replace("_", " ")
            disease_or_healthy = parts[1]
        else:
            plant_type = "Unknown"
            disease_or_healthy = predicted_class_name
            
        # Determine strict Health Status vs Disease
        if "healthy" in disease_or_healthy.lower():
            status = "Healthy"
            disease_type = "None"
        else:
            status = "Diseased"
            disease_type = disease_or_healthy.replace("_", " ")
            
        severity = self._estimate_severity(confidence_score, status)

        result = {
            "Plant_Type": plant_type,
            "Status": status,
            "Disease_Type": disease_type,
            "Severity": severity,
            "Confidence": round(confidence_score * 100, 2),
            "Raw_Class": predicted_class_name
        }
        
        return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run field-ready inference on a plant leaf.")
    parser.add_argument("--image", type=str, help="Path to the image to analyze.", required=False)
    args = parser.parse_args()
    
    # Just a placeholder test message if no image provided
    if not args.image:
        print("Inference Pipeline module acts as an API.")
        print("Usage: python inference.py --image path/to/leaf.jpg")
    else:
        analyzer = PlantDiseaseAnalyzer()
        report = analyzer.analyze(args.image)
        print(json.dumps(report, indent=4))

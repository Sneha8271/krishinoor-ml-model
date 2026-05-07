# 🌿 Krishinoor — Plant Disease Detection ML Model

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red?logo=pytorch)](https://pytorch.org)
[![Android](https://img.shields.io/badge/Android-PyTorch%20Mobile-green?logo=android)](https://pytorch.org/mobile)
[![Dataset](https://img.shields.io/badge/Dataset-PlantVillage%2087K-orange)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
[![License](https://img.shields.io/badge/License-Educational-lightgrey)](LICENSE)

> End-to-end AI pipeline for plant disease classification — trained on 87,000+ images across 38 disease categories and deployed as an **offline Android application** using PyTorch Mobile (TorchScript Lite).
>
> Built as part of a Smart Farming & Precision Agriculture initiative integrating **AI + Edge Computing + Mobile Deployment**.

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Validation Accuracy | 92.4% |
| Macro F1 Score | 91.8% |
| Top-1 Accuracy | 92.4% |
| Architecture | MobileNetV2 (ImageNet pretrained, fine-tuned) |
| Total Classes | 38 disease categories |
| Supported Plants | 14 plant species |
| Model Size (mobile) | ~9.3 MB (TorchScript Lite) |
| Inference Time | ~200ms on mid-range Android |

### Per-Class Highlights
- Dataset-matched test images: **95–100% confidence**
- Real-world field images: **40–85% confidence** (domain shift expected)

---

## 📁 Dataset

| Property | Value |
|---|---|
| Source | [New Plant Diseases Dataset — Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) |
| Total Images | ~87,000 |
| Training Images | ~70,000 |
| Validation Images | ~17,000 |
| Image Format | JPG/PNG, 256×256 |
| Classes | 38 (healthy + diseased categories) |
| Plants Covered | 14 species |

> Dataset collected under controlled laboratory conditions (PlantVillage project). Images feature single leaves on plain backgrounds with standardized lighting.

---

## 🌱 Supported Plants & Disease Classes

| Plant | Disease Classes |
|---|---|
| 🍎 Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| 🍅 Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |
| 🥔 Potato | Early Blight, Late Blight, Healthy |
| 🌽 Corn | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| 🍇 Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| 🫑 Pepper | Bacterial Spot, Healthy |
| 🍑 Peach | Bacterial Spot, Healthy |
| 🍒 Cherry | Powdery Mildew, Healthy |
| 🍊 Orange | Haunglongbing (Citrus Greening) |
| 🍓 Strawberry | Leaf Scorch, Healthy |
| 🎃 Squash | Powdery Mildew |
| 🫐 Blueberry | Healthy |
| 🫐 Raspberry | Healthy |
| 🌿 Soybean | Healthy |

---

## 🧠 Why MobileNetV2?

MobileNetV2 was selected over heavier architectures for the following reasons:

| Reason | Detail |
|---|---|
| **Lightweight** | Only 3.4M parameters — suitable for mobile deployment |
| **Low Latency** | ~200ms inference on mid-range Android device |
| **Small Model Size** | ~9.3MB after TorchScript Lite export |
| **Edge AI Ready** | Designed for on-device inference without internet |
| **Transfer Learning** | ImageNet pretrained weights — fast convergence on plant data |
| **Proven on Mobile** | Used in production apps like Google Lens |

> For future iterations, EfficientNet-B3 is planned for higher accuracy while maintaining mobile efficiency.

---

## 🗂️ Project Structure

```
ml_model/
├── train.py              # Main training script (fine-tuning pipeline)
├── model.py              # MobileNetV2 architecture with custom classifier head
├── dataset.py            # DataLoader with augmentation transforms
├── inference.py          # Single image inference pipeline
├── export.py             # Export to TorchScript (.pt)
├── export_mobile.py      # Export to TorchScript Lite (.ptl) for Android
├── verify_model.py       # Post-export verification script
├── predict_leaf.py       # Quick CLI prediction tool
├── run_check.py          # Sanity check and model validation
├── download_data.py      # Dataset download helper
├── api.py                # FastAPI REST inference server (optional)
├── classes.json          # 38-class label mapping
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🧱 Model Architecture

```
Input Image (224 × 224 × 3)
        ↓
[Preprocessing]
  Resize(256) → CenterCrop(224) → Normalize(ImageNet)
        ↓
[MobileNetV2 Backbone]
  Pretrained on ImageNet-1K
  Feature Extractor (frozen during early training)
        ↓
[Custom Classifier Head]
  Dropout → Linear(1280 → 38)
        ↓
Output: 38-class logits
```

### Preprocessing Pipeline (Inference)
```python
transforms.Resize(256)
→ transforms.CenterCrop(224)
→ transforms.ToTensor()
→ transforms.Normalize(
      mean=[0.485, 0.456, 0.406],
      std=[0.229, 0.224, 0.225]   # ImageNet stats
   )
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- Google Colab (recommended) or local GPU

### Install Dependencies
```bash
pip install -r requirements.txt
```

### `requirements.txt`
```
torch==2.1.0
torchvision==0.16.0
Pillow
tqdm
numpy
```

---

## 🚀 Training

### 1. Download Dataset
Download from [Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) and extract:

```
data/
└── New Plant Diseases Dataset(Augmented)/
    └── train/
        ├── Apple___Apple_scab/
        ├── Apple___Black_rot/
        ├── Tomato___Late_blight/
        └── ... (38 classes)
```

### 2. Run Training
```bash
python train.py
```

Training configuration:
```python
train_model(
    data_dir="path/to/dataset",
    num_epochs=15,
    learning_rate=1e-4,   # low LR for fine-tuning
    batch_size=32,
    resume=False
)
```

### 3. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 1e-4 (fine-tuning) |
| LR Scheduler | ReduceLROnPlateau (patience=2) |
| Loss Function | CrossEntropyLoss |
| Batch Size | 32 |
| Epochs | 15 |
| Train/Val Split | 80% / 20% |
| Early Stopping | Best model saved by val accuracy |

### 4. Data Augmentation (Training)
```python
transforms.RandomResizedCrop(224)
transforms.RandomHorizontalFlip()
transforms.RandomRotation(15)
transforms.ColorJitter(0.2, 0.2, 0.2)
transforms.GaussianBlur(3)
transforms.Normalize(ImageNet mean/std)
```

### 5. Training Output
```
best_model.pth     ← Best weights by validation accuracy
checkpoint.pth     ← Latest checkpoint (resumable)
classes.json       ← Class label mappings
```

---

## 📱 Export for Android (PyTorch Mobile)

```python
import torch
from model import get_model

model = get_model(num_classes=38)
model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
model.eval()

with torch.no_grad():
    dummy = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, dummy)

# Save as TorchScript Lite (Android-compatible)
traced._save_for_lite_interpreter("model_mobile.ptl")
```

### Deploy to Android App
```
mobile_app/app/src/main/assets/
├── model_mobile.ptl    ← TorchScript Lite model
└── classes.json        ← Class labels
```

---

## 🔍 Example Prediction Output

```json
{
  "plant": "Tomato",
  "disease": "Late Blight",
  "confidence": 97.2,
  "severity": "High",
  "solution": [
    "Apply Metalaxyl fungicide immediately",
    "Remove and destroy all infected plants",
    "Avoid overhead irrigation",
    "Monitor surrounding field for spread"
  ]
}
```

---

## 🌾 Real-World Applications

- 🌱 **Early crop disease detection** — before visible spread
- 📵 **Offline diagnosis** — works without internet in rural areas
- 🚜 **Precision agriculture** — targeted treatment, reduced pesticide use
- 📱 **Smartphone-based screening** — accessible to small farmers
- 🛸 **UAV/Drone integration** — aerial leaf image analysis
- 🌍 **Multilingual support** — Hindi, Bengali, Urdu, English (in app)

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9, Kotlin |
| ML Framework | PyTorch 2.1.0 |
| Model | MobileNetV2 (torchvision) |
| Mobile Export | TorchScript Lite (.ptl) |
| Android Runtime | PyTorch Mobile (LiteModuleLoader) |
| Data Processing | torchvision transforms, NumPy |
| Training Environment | Google Colab (NVIDIA T4 GPU) |
| Android IDE | Android Studio |
| Version Control | Git / GitHub |

---

## 💻 Training Environment

```
Platform     : Google Colab
GPU          : NVIDIA T4 (16GB VRAM)
PyTorch      : 2.1.0+cu128
Python       : 3.12
CUDA         : 12.8
Training Time: ~2-3 hours (15 epochs, full dataset)
```

---

## ⚠️ Known Limitations

- Domain shift between controlled laboratory images and real-world agricultural environments may reduce inference confidence on field photos
- Model performance is constrained to the 14 plant species present in the PlantVillage dataset
- Single-leaf, plain-background images yield highest accuracy; cluttered backgrounds reduce confidence
- Severity estimation is rule-based (confidence-driven), not image-analysis-driven

---

## 🔮 Future Improvements

- [ ] Retrain with **EfficientNet-B3** for higher accuracy
- [ ] Add **Grad-CAM visualization** for explainability (show which leaf region triggered detection)
- [ ] **Model quantization** for faster inference on low-end Android devices
- [ ] Incorporate real-world field images to reduce domain shift
- [ ] **ONNX / TFLite** conversion for broader platform support
- [ ] Deploy **cloud-assisted analytics** for large-scale farm monitoring
- [ ] Support **multilingual disease recommendations** (already in app UI)
- [ ] Edge AI optimization for **UAV/drone onboard inference**

---

## 📱 Android App

This model powers the **Krishinoor Android App**:

- ✅ Fully offline — no internet required
- ✅ Camera + gallery image input
- ✅ GPS-tagged scan history
- ✅ Disease severity + treatment database
- ✅ Multilingual UI (Hindi, Bengali, Urdu, English)
- ✅ Push notifications on disease detection
- ✅ UAV/drone image support via EXIF GPS

---

## 👩‍💻 Author

**Sneha**
B.Tech — Electronics and Computer Science (ECS)
Project: **Krishinoor** — Smart Farming · UAV · AI Platform

---

## 📄 Dataset Credit

[New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) — Kaggle
Original source: PlantVillage Project, Penn State University

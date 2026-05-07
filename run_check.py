from torchvision import datasets
import os

data_path = r"C:\Projects\krishinoor\ml_model\data\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
if os.path.exists(data_path):
    ds = datasets.ImageFolder(data_path)
    print(f"Total classes: {len(ds.classes)}")
    print(ds.classes)
else:
    print(f"Path not found: {data_path}")

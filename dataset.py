import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

class MapDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.dataset[index]
        if self.transform: x = self.transform(x)
        return x, y
    def __len__(self):
        return len(self.dataset)

def get_dataloaders(data_dir, batch_size=32, image_size=224, split_ratio=0.8, tiny=False):
    """
    Creates PyTorch DataLoaders for train and validation datasets.
    """
    train_dir = os.path.join(data_dir, 'train')
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.GaussianBlur(3),
        transforms.ToTensor(),
        normalize,
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])

    # Load without transforms first
    full_dataset = datasets.ImageFolder(train_dir)
    
    if tiny:
        print("Using TINY subset for fast training...")
        indices = []
        counts = {}
        for i, (path, label) in enumerate(full_dataset.imgs):
            counts[label] = counts.get(label, 0) + 1
            if counts[label] <= 50:
                indices.append(i)
        full_dataset = torch.utils.data.Subset(full_dataset, indices)

    train_size = int(split_ratio * len(full_dataset))
    valid_size = len(full_dataset) - train_size
    train_indices, val_indices = random_split(range(len(full_dataset)), [train_size, valid_size], generator=torch.Generator().manual_seed(42))
    
    # Wrap with transforms
    train_ds = MapDataset(torch.utils.data.Subset(full_dataset, train_indices), train_transforms)
    val_ds = MapDataset(torch.utils.data.Subset(full_dataset, val_indices), val_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    valid_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # Get classes
    base_ds = full_dataset.dataset if isinstance(full_dataset, torch.utils.data.Subset) else full_dataset
    classes = base_ds.classes
    
    return train_loader, valid_loader, classes

if __name__ == "__main__":
    print("DataLoader module ready.")

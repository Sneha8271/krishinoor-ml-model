import os
import torch
import torch.nn as nn
import torch.optim as optim
import json
from dataset import get_dataloaders
from model import get_model
from tqdm import tqdm

def train_model(data_dir, num_epochs=10, batch_size=32, learning_rate=0.001, resume=False, tiny=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Data
    try:
        train_loader, valid_loader, classes = get_dataloaders(data_dir, batch_size, tiny=tiny)
    except FileNotFoundError:
        print(f"Error: Could not find train/valid directories inside {data_dir}.")
        print("Please ensure the dataset is downloaded and extracted properly.")
        return

    num_classes = len(classes)
    print(f"Number of target classes: {num_classes}")

    # Save class mappings for inference
    with open("classes.json", "w") as f:
        json.dump(classes, f)
    print("Saved classes.json for inference.")

    # Initialize model - Phase 2: Fine-tuning whole model
    # We unfreeze all layers and use a much lower learning rate for precision
    model = get_model(num_classes=num_classes, model_type='mobilenet_v2', freeze_features=False)
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    # Low learning rate for fine-tuning
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2)

    best_acc = 0.0
    start_epoch = 0

    if resume:
        if os.path.isfile('best_model.pth'):
            print("=> loading weights from 'best_model.pth' for fine-tuning")
            model.load_state_dict(torch.load('best_model.pth', map_location=device))
        elif os.path.isfile('checkpoint.pth'):
            print("=> loading checkpoint 'checkpoint.pth'")
            checkpoint = torch.load('checkpoint.pth', map_location=device)
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint['best_acc']
            model.load_state_dict(checkpoint['model_state_dict'])
            # Only try to load optimizer if it matches
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print(f"=> loaded checkpoint 'checkpoint.pth' (epoch {checkpoint['epoch']})")
            except ValueError:
                print("=> Optimizer mismatch (likely due to unfreezing). Resetting optimizer state.")
        else:
            print("=> no checkpoint found, starting from scratch")

    print("Starting training...")
    for epoch in range(start_epoch, num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = valid_loader

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in tqdm(dataloader, desc=f"{phase}"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # deep copy the model if it yields better valid accuracy
            if phase == 'valid':
                # Save checkpoint
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                }
                torch.save(checkpoint, 'checkpoint.pth')
                
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), 'best_model.pth')
                
                # Step the scheduler
                scheduler.step(epoch_acc)
                
    print(f"Training complete. Best Validation Acc: {best_acc:4f}")

if __name__ == "__main__":
    data_directory = r"C:\Projects\krishinoor\ml_model\data\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)"
    train_model(
        data_dir=data_directory,
        num_epochs=15,       # proper training
        learning_rate=1e-4,
        resume=False,        # CRITICAL: start fresh, wipe bad weights
        tiny=False           # CRITICAL: use ALL data
    )
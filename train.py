# train.py

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils import helpers, metrics
from models import cnn, resnet_classifier, unet
import argparse

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ensure reproducibility
helpers.set_seed(42)

# Configuration per domain
CONFIG = {
    "brain": {
        "path": "images/brain",
        "model": resnet_classifier.ResNetClassifier(num_classes=4),
        "input_size": (224, 224),
    },
    "lungs": {
        "path": "images/lungs",
        "model": resnet_classifier.ResNetClassifier(num_classes=5),
        "input_size": (224, 224),
    },
    "skin": {
        "path": "images/skin",
        "model": resnet_classifier.ResNetClassifier(num_classes=8),
        "input_size": (128, 128),
    },
     "heart": {
        "path": "images/heart",
        "model": resnet_classifier.ResNetClassifier(num_classes=4),
        "input_size": (128, 128),
    },
     "breast": {
        "path": "images/breast",
        "model": resnet_classifier.ResNetClassifier(num_classes=4),
        "input_size": (128, 128),
    },
    
}


def train_model(name, config):
    print(f"\n🔧 Training on: {name}")

    # Use simple torchvision transforms
    transform = transforms.Compose([
        transforms.Resize(config["input_size"]),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    # Load datasets
    train_dir = os.path.join(config["path"], "train")
    val_dir = os.path.join(config["path"], "val")

    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    # Model setup
    model = config["model"].to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Training loop
    for epoch in range(1, 6):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = 100. * correct / total
        print(f"📊 Epoch {epoch}: Loss={running_loss:.4f} | Accuracy={acc:.2f}%")

    # Save model weights
    save_path = f"{name.lower()}_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved: {save_path}")


if __name__ == "__main__":
    for name, config in CONFIG.items():
        train_model(name, config)

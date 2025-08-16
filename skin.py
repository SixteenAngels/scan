# train_skin.py

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models import resnet_classifier
from utils import helpers

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
helpers.set_seed(42)

def train_skin_model():
    print("🔧 Training on: skin")

    data_path = "images/skin"
    input_size = (128, 128)

    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_path, "train"), transform=transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_path, "val"), transform=transform)

    num_classes = len(train_dataset.classes)
    print(f"✅ Detected {num_classes} classes.")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    # Create model for RGB input (no patching needed)
    model = resnet_classifier.ResNetClassifier(num_classes=9)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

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

    torch.save(model.state_dict(), "skin_model.pth")
    print("✅ Model saved as: skin_model.pth")

if __name__ == "__main__":
    train_skin_model()

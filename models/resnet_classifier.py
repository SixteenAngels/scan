# models/resnet_classifier.py
import torch.nn as nn
from torchvision import models

class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNetClassifier, self).__init__()
        self.base_model = models.resnet50(pretrained=pretrained)
        in_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.base_model(x)

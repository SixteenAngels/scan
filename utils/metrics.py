# utils/metrics.py

import torch

def accuracy(preds, labels):
    """
    Accuracy for classification.
    Expects preds and labels as 1D tensors of class indices.
    """
    return (preds == labels).sum().item() / len(labels)


def dice_score(preds, targets, smooth=1e-6):
    """
    Computes Dice Score.
    Expects preds and targets as tensors of the same shape (B, 1, H, W) or (B, H, W).
    """
    preds = preds.float()
    targets = targets.float()

    # Flatten for global computation
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    return (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)


def iou_score(preds, targets, smooth=1e-6):
    """
    Computes Intersection over Union (IoU) score.
    Expects preds and targets as tensors of the same shape (B, H, W) or (B, 1, H, W).
    """
    preds = preds.float()
    targets = targets.float()

    # Flatten for global computation
    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection
    return (intersection + smooth) / (union + smooth)

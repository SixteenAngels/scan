# utils/transforms.py

from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ----------------------------
# Torchvision Transforms
# ----------------------------

def get_transforms(task='classification', train=True):
    if train:
        augment = [
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
        ]
    else:
        augment = [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ]

    return transforms.Compose(augment)


# ----------------------------
# Albumentations Transforms
# ----------------------------

def get_albu_transforms(task='classification', train=True, image_size=(256, 256)):
    if task == 'segmentation':
        tfms = [
            A.Resize(*image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2()
        ]
    else:  # classification
        tfms = [
            A.Resize(*image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2()
        ]

    return A.Compose(tfms)

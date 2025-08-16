# utils/data.py

import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset

class MedicalImageDataset(Dataset):
    def __init__(self, image_paths, mask_paths=None, transform=None, task='classification', use_albumentations=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.task = task
        self.use_albumentations = use_albumentations

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        if self.task == 'segmentation':
            mask_path = self.mask_paths[idx]
            mask = Image.open(mask_path).convert("L")
            mask_np = np.array(mask)

            if self.transform:
                if self.use_albumentations:
                    augmented = self.transform(image=image_np, mask=mask_np)
                    image = augmented['image']
                    mask = augmented['mask']
                else:
                    image = self.transform(image)
                    mask = self.transform(mask)

            return image, mask

        elif self.task == 'classification':
            label = image_path.split(os.sep)[-2]  # dataset/class_name/image.jpg

            if self.transform:
                if self.use_albumentations:
                    augmented = self.transform(image=image_np)
                    image = augmented['image']
                else:
                    image = self.transform(image)

            return image, label

        else:
            raise ValueError("Task must be 'classification' or 'segmentation'")

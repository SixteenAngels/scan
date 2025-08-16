# utils/visualization.py

import matplotlib.pyplot as plt
import torch
import numpy as np

def show_image_mask(image, mask=None, pred=None, save_path=None):
    """
    Visualize image with optional ground truth mask and prediction mask.
    
    Args:
        image (Tensor): Tensor image of shape (C, H, W)
        mask (Tensor or np.array, optional): Ground truth mask of shape (H, W)
        pred (Tensor or np.array, optional): Predicted mask of shape (H, W)
        save_path (str, optional): If provided, saves the figure to this path.
    """
    ncols = 1 + (mask is not None) + (pred is not None)
    fig, axs = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

    if ncols == 1:
        axs = [axs]  # make iterable if only 1 axis

    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    axs[0].imshow(image_np)
    axs[0].set_title("Image")
    axs[0].axis("off")

    idx = 1
    if mask is not None:
        mask_np = mask.detach().cpu().squeeze().numpy()
        axs[idx].imshow(mask_np, cmap='gray')
        axs[idx].set_title("Ground Truth Mask")
        axs[idx].axis("off")
        idx += 1

    if pred is not None:
        pred_np = pred.detach().cpu().squeeze().numpy()
        axs[idx].imshow(pred_np, cmap='gray')
        axs[idx].set_title("Predicted Mask")
        axs[idx].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

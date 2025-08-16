import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import gradio as gr
import os
import numpy as np
import cv2

from models import cnn, resnet_classifier, unet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# MODEL CONFIGURATION
# ----------------------------
MODEL_CONFIG = {
    "Brain Classification": {
        "type": "classification",
        "path": "brain_model.pth",
        "model": resnet_classifier.ResNetClassifier(num_classes=4),
        "labels": ['glioma', 'meningioma', 'pituitary', 'notumor'],
        "input_size": (224, 224)
    },
    "Lungs Classification": {
        "type": "classification",
        "path": "lungs_model.pth",
        "model": cnn.SimpleCNN(num_classes=4),
        "labels": ['COVID', 'Normal', 'Tuberculosis', 'Viral Pneumonia'],
        "input_size": (128, 128)
    },
    "Skin Classification": {
        "type": "classification",
        "path": "skin_model.pth",
        "model": resnet_classifier.ResNetClassifier(num_classes=9),  # Use the correct number of classes
        "labels": [
            'Actinic keratoses', 'Basal cell carcinoma', 'Benign keratosis',
            'Dermatofibroma', 'Melanocytic nevi', 'Melanoma', 'Vascular lesions', 'Other'  # Update as needed
        ],
        "input_size": (224, 224),
        "grayscale": True  # Add this if you want to handle grayscale in get_transform
    },
    "Brain Tumor Segmentation": {
        "type": "segmentation",
        "path": "unet_brain_tumor.pth",
        "model": unet.UNet(in_channels=1, out_channels=1),
        "input_size": (256, 256)
    }
}

# ----------------------------
# TRANSFORM FUNCTION
# ----------------------------
def get_transform(size, grayscale=False):
    transforms = [T.Resize(size)]
    if grayscale:
        transforms.append(T.Grayscale())
    transforms.append(T.ToTensor())
    return T.Compose(transforms)

# ----------------------------
# GRAD-CAM HEATMAP
# ----------------------------
def generate_heatmap(model, image_tensor, class_idx):
    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Use last Conv2d
    last_conv = None
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
            break

    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in model.")

    # Register hooks
    fwd_handle = last_conv.register_forward_hook(forward_hook)
    bwd_handle = last_conv.register_backward_hook(backward_hook)

    model.zero_grad()
    output = model(image_tensor)
    score = output[0, class_idx]
    score.backward()

    # Remove hooks
    fwd_handle.remove()
    bwd_handle.remove()

    grads = gradients[0].squeeze(0)
    acts = activations[0].squeeze(0)

    weights = torch.mean(grads, dim=(1, 2))
    cam = torch.sum(weights[:, None, None] * acts, dim=0).cpu().detach().numpy()
    cam = np.maximum(cam, 0)
    cam = cam / np.max(cam) if np.max(cam) != 0 else cam

    return cam

# ----------------------------
# MAIN PREDICTION FUNCTION
# ----------------------------
def predict(image, task):
    config = MODEL_CONFIG[task]
    model = config["model"]
    model.load_state_dict(torch.load(config["path"], map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    size = config["input_size"]

    if config["type"] == "classification":
        transform = get_transform(size)
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)

        label = config["labels"][pred.item()]
        confidence = conf.item()

        # Heatmap
        heatmap = generate_heatmap(model, img_tensor, pred.item())
        heatmap = cv2.resize(heatmap, size)
        heatmap = np.uint8(255 * heatmap)
        heatmap = 255 - heatmap  # Invert to make hot areas red
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Overlay heatmap on original image
        orig = image.resize(size)
        orig_np = np.array(orig)

        if orig_np.ndim == 2:
            orig_np = np.stack([orig_np] * 3, axis=-1)
        elif orig_np.shape[2] == 4:
            orig_np = orig_np[:, :, :3]

        overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)
        overlay_img = Image.fromarray(overlay)

        return f"{label} ({confidence:.2%} confidence)", overlay_img

    elif config["type"] == "segmentation":
        transform = get_transform(size, grayscale=True)
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(img_tensor)
            output = torch.sigmoid(output)
            mask = (output > 0.5).float()

        mask_img = mask.squeeze().cpu().numpy()
        mask_img = (mask_img * 255).astype(np.uint8)
        mask_img = Image.fromarray(mask_img).resize(image.size)

        return "Segmentation Completed", mask_img

# ----------------------------
# GRADIO APP
# ----------------------------
iface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload Medical Image"),
        gr.Dropdown(choices=list(MODEL_CONFIG.keys()), label="Choose Task")
    ],
    outputs=[
        gr.Text(label="Prediction"),
        gr.Image(label="Visualization")
    ],
    title="🧠 Medical Imaging App",
    description="Upload a medical image and choose a task (classification with heatmap or segmentation mask).",
    allow_flagging="never"
)

if __name__ == "__main__":
    iface.launch()
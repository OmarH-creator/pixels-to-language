from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from torch.nn.functional import interpolate

from src.models.color_unet import load_trained_color_model
from src.models.zhang.eccv16 import eccv16

device = "cuda" if torch.cuda.is_available() else "cpu"
project = Path(__file__).resolve().parents[2]
output = project / "outputs" / "color_comparison_shared"


def load_models():
    print("Using", device)
    unet, _ = load_trained_color_model(project / "outputs/colorization/best.pt")
    zhang = eccv16().eval()
    return unet.to(device), zhang.to(device)


def test_photos():
    folder = project / "classification_data_square_288" / "test"
    photos = sorted(folder.glob("*/*.jpg"))
    if len(photos) != 5794:
        raise ValueError("Expected 5,794 photos in " + str(folder))

    # Four original photos are grayscale, even though the prepared copies are RGB.
    usable = []
    for photo in photos:
        raw = project / "CUB_200_2011" / "images" / photo.parent.name / photo.name
        with Image.open(raw) as image:
            if image.mode == "RGB":
                usable.append(photo)
    if len(usable) != 5790:
        raise ValueError("Expected 5,790 photos with color targets.")
    print("Test photos with color targets:", len(usable))
    return usable


def load_photo(photo):
    with Image.open(photo) as image:
        original = np.array(image.convert("RGB"), dtype=np.float32) / 255

    # The U-Net was trained on the average of red, green and blue.
    gray = original.mean(axis=2, keepdims=True)
    return original, gray.repeat(3, axis=2)


def model_input(channel):
    # Add one batch and one channel dimension for PyTorch.
    height, width = channel.shape
    return torch.from_numpy(channel).reshape(1, 1, height, width).to(device)


def image_array(prediction):
    # Move the color channels to the last dimension for NumPy.
    return prediction[0].permute(1, 2, 0).cpu().numpy()


@torch.inference_mode()
def predict_unet(gray, model):
    brightness = model_input(gray[:, :, 0])
    return image_array(model(brightness))


@torch.inference_mode()
def predict_zhang(gray, model):
    # Zhang's CNN takes brightness at 256 x 256 and predicts two color channels.
    lab = rgb2lab(gray)
    brightness = model_input(lab[:, :, 0])
    small = interpolate(brightness, size=(256, 256), mode="bilinear")
    colors = model(small)

    # Restore the original size and combine the colors with the input brightness.
    colors = interpolate(colors, size=gray.shape[:2], mode="bilinear")
    lab[:, :, 1:] = image_array(colors)
    return lab2rgb(lab)


def save_example(photo, gray, ours, zhang, original):
    folder = output / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    strip = np.hstack([gray, ours, zhang, original])
    pixels = np.round(strip * 255).astype("uint8")
    Image.fromarray(pixels).save(folder / (photo.stem + ".png"))

# Colouring model: frozen bird encoder + small U-Net decoder.
#
# Pipeline:
#   1. Grey photo  -> copy into 3 channels (bird CNN expects RGB-shaped input)
#   2. Frozen bird stages "read" the photo and keep skip maps
#   3. Learned decoder grows the maps back up and paints RGB colour
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.dataset import MEAN, STD
from src.models.baseline_cnn import BaselineCNN


class UpBlock(nn.Module):
    """Double the spatial size, merge with a skip map, then two convolutions."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ColorUNet(nn.Module):
    """
    Grey (1, H, W) in  ->  colour (3, H, W) out, values in [0, 1].
    Output = grey copied into R, G, B + a learned colour change.

    The bird encoder is frozen: only the decoder learns to paint colours.
    """

    def __init__(self, bird: BaselineCNN):
        super().__init__()
        self.bird = bird
        # Freeze every bird weight. Colouring must not change Phase-1.
        for parameter in self.bird.parameters():
            parameter.requires_grad = False
        self.bird.eval()

        # Decoder: stage5 (512 @ H/32) back up toward full resolution.
        # Skip channels match BaselineCNN stages: 256, 128, 64, 32.
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 32, 32)

        # Last step: grow to full size, look at the grey photo, predict the colour
        # change for each pixel (how far R, G, B move away from grey).
        self.head = nn.Sequential(
            nn.Conv2d(32 + 1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),
            nn.Tanh(),
        )
        # Start at zero change, so an untrained model already equals the grey baseline.
        nn.init.zeros_(self.head[-2].weight)
        nn.init.zeros_(self.head[-2].bias)

        # Same normalisation the Phase-1 bird model was trained with.
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def train(self, mode=True):
        # Keep the bird in eval forever (frozen BatchNorm stats).
        super().train(mode)
        self.bird.eval()
        return self

    def forward(self, grey):
        # grey: (B, 1, H, W) in [0, 1]
        grey_3 = grey.repeat(1, 3, 1, 1)
        normalised = (grey_3 - self.mean) / self.std

        with torch.no_grad():
            s1, s2, s3, s4, s5 = self.bird.forward_stages(normalised)

        x = self.up4(s5, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)

        # Back to full photo size, then add the colour change to the grey photo.
        x = F.interpolate(x, size=grey.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, grey], dim=1)
        return (grey_3 + self.head(x)).clamp(0, 1)


def build_color_model(bird_checkpoint=None, num_classes=200):
    """
    Make a ColorUNet. If bird_checkpoint is set, load Phase-1 weights into the encoder.
    """
    bird = BaselineCNN(num_classes=num_classes)
    if bird_checkpoint:
        # train.py saves a plain state_dict. Strict loading fails loudly on the wrong file.
        state = torch.load(bird_checkpoint, map_location="cpu", weights_only=True)
        bird.load_state_dict(state)
        print("Loaded bird checkpoint:", bird_checkpoint, flush=True)
    else:
        print("Warning: no bird checkpoint — encoder starts random (smoke tests only).", flush=True)

    return ColorUNet(bird)


def load_trained_color_model(checkpoint):
    """
    Load a colouring checkpoint saved by train_color.py.
    It holds the whole model (frozen bird + decoder), so no separate bird file is needed.
    Returns the model and the settings it was trained with.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ColorUNet(BaselineCNN())
    model.load_state_dict(payload["model"])
    return model.eval(), payload["config"]

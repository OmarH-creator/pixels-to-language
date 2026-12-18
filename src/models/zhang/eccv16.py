# Adapted from https://github.com/richzhang/colorization/blob/4f6009ed1495b1300231ebeb41cc4015557ddef7/colorizers/eccv16.py (see LICENSE).
import torch
from torch import nn
from .base_color import BaseColor

weights_url = "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth"


def color_block(inputs, outputs, count, norm_layer, stride=1, dilation=1):
    # Each convolution is followed by ReLU. Only the last one can shrink the image.
    layers = []
    for number in range(1, count + 1):
        step = stride if number == count else 1
        layers.append(nn.Conv2d(inputs, outputs, 3, stride=step, padding=dilation, dilation=dilation))
        layers.append(nn.ReLU(inplace=True))
        inputs = outputs

    layers.append(norm_layer(outputs))
    return nn.Sequential(*layers)


class ECCVGenerator(BaseColor):
    def __init__(self, norm_layer=nn.BatchNorm2d):
        super().__init__()

        # Keep Zhang's layer names so the trained weights still match.
        self.model1 = color_block(1, 64, 2, norm_layer, stride=2)
        self.model2 = color_block(64, 128, 2, norm_layer, stride=2)
        self.model3 = color_block(128, 256, 3, norm_layer, stride=2)
        self.model4 = color_block(256, 512, 3, norm_layer)
        self.model5 = color_block(512, 512, 3, norm_layer, dilation=2)
        self.model6 = color_block(512, 512, 3, norm_layer, dilation=2)
        self.model7 = color_block(512, 512, 3, norm_layer)

        # Predict scores for 313 possible colors at each location.
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 313, 1),
        )
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear")

    def forward(self, input_l):
        x = self.normalize_l(input_l)
        x = self.model1(x)
        x = self.model2(x)
        x = self.model3(x)
        x = self.model4(x)
        x = self.model5(x)
        x = self.model6(x)
        x = self.model7(x)

        # Turn color probabilities into the two Lab color channels.
        probabilities = self.softmax(self.model8(x))
        colors = self.model_out(probabilities)
        return self.unnormalize_ab(self.upsample4(colors))


def eccv16(pretrained=True):
    model = ECCVGenerator()
    if pretrained:
        weights = torch.hub.load_state_dict_from_url(weights_url, map_location="cpu", check_hash=True)
        model.load_state_dict(weights)
    return model

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Two 3x3 Convolutions + BatchNorm + ReLU + Residual Skip Connection,
    followed by MaxPool2d(2, 2) to halve spatial dimensions.
    """
    def __init__(self, in_c: int, out_c: int, pool: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        if in_c == out_c:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_c),
            )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = self.relu(out + identity)
        return self.pool(out)


def make_stage(in_c: int, out_c: int, blocks: int) -> nn.Sequential:
    layers = [ResidualBlock(in_c, out_c)]
    for _ in range(blocks - 1):
        layers.append(ResidualBlock(out_c, out_c, pool=False))
    return nn.Sequential(*layers)


class BaselineCNN(nn.Module):
    """
    Upgraded 5-Stage Residual CNN from scratch for 200-species bird classification.
    """
    def __init__(self, num_classes: int = 200, in_channels: int = 3):
        super().__init__()

        # Each stage halves the width and height.
        self.stage1 = make_stage(in_channels, 32, blocks=2)
        self.stage2 = make_stage(32, 64, blocks=2)
        self.stage3 = make_stage(64, 128, blocks=3)
        self.stage4 = make_stage(128, 256, blocks=3)
        self.stage5 = make_stage(256, 512, blocks=2)

        self.attention = nn.Conv2d(512, 1, kernel_size=1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward_stages(self, x: torch.Tensor):
        """
        Run only the 5 residual stages and return each stage map.
        Used by colouring: the U-Net decoder reads these skip features.
        """
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        s5 = self.stage5(s4)
        return s1, s2, s3, s4, s5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, _, x = self.forward_stages(x)

        # Give more weight to the most useful parts of the photo.
        weights = torch.softmax(self.attention(x).flatten(2), dim=2)
        x = (x.flatten(2) * weights).sum(dim=2)
        return self.classifier(x)

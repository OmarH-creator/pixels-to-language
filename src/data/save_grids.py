# Runs the frozen encoder once per photo and saves its grid: 81 regions x 512 numbers.
# Run: python -m src.data.save_grids
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.dataset import MEAN, STD
from src.models.baseline_cnn import BaselineCNN

REGIONS = 81  # 9 x 9
NUMBERS = 512

photo_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_encoder(checkpoint, device):
    encoder = BaselineCNN()
    encoder.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    encoder.requires_grad_(False)  # Frozen: training can never change these weights.
    return encoder.to(device).eval()


@torch.no_grad()
def photos_to_grids(encoder, photos):
    # Stop after stage 5, before phase 1 blends the regions and picks a species.
    x = photos  # (batch, 3, 288, 288)
    for stage in (encoder.stage1, encoder.stage2, encoder.stage3, encoder.stage4, encoder.stage5):
        x = stage(x)
    return x.flatten(2).transpose(1, 2)  # (batch, 512, 9, 9) -> (batch, 81, 512)


class PhotoFiles(Dataset):
    def __init__(self, folder):
        self.paths = sorted(folder.rglob("*.jpg"))
        # Example: "016.Painted_Bunting/Painted_Bunting_0006_15249"
        self.names = [path.relative_to(folder).with_suffix("").as_posix() for path in self.paths]
        if not self.paths:
            raise ValueError("No photos in " + str(folder))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return photo_transform(image.convert("RGB"))


def save_split(encoder, data_dir, split, batch_size, device):
    photos = PhotoFiles(data_dir / split)
    folder = data_dir / "grids"
    folder.mkdir(exist_ok=True)
    names_file = folder / (split + "_names.json")
    names_file.unlink(missing_ok=True)

    # float16 halves the disk space. The file is filled batch by batch, not held in memory.
    grids = np.lib.format.open_memmap(
        folder / (split + ".npy"), mode="w+", dtype=np.float16, shape=(len(photos), REGIONS, NUMBERS)
    )
    start = 0
    for batch in DataLoader(photos, batch_size=batch_size):
        result = photos_to_grids(encoder, batch.to(device)).cpu().numpy()
        grids[start : start + len(result)] = result
        start += len(result)
    grids.flush()
    # Written last, so a names file means the grids are complete.
    names_file.write_text(json.dumps(photos.names), encoding="utf-8")
    print(split, "grids:", grids.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Save the encoder's grid for every photo.")
    parser.add_argument("--data-dir", default="classification_data_square_288")
    parser.add_argument("--checkpoint", default="outputs/square_288_400_wd005/best.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "complete.txt").is_file():
        raise SystemExit("Run python -m src.data.preprocess first.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_encoder(args.checkpoint, device)
    for split in ("train", "val", "test"):
        save_split(encoder, data_dir, split, args.batch_size, device)


if __name__ == "__main__":
    main()

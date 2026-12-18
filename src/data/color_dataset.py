# Colouring dataset.
# Each sample is: grey photo (input) + original colour photo (target).
#
# Run ideas:
#   - smoke test: ColorDataset(..., limit=10)
#   - full train: ColorDataset(..., limit=None)
import os
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def list_jpg_files(folder):
    """Collect every .jpg under folder (species subfolders included)."""
    folder = Path(folder)
    files = sorted(path for path in folder.rglob("*.jpg") if path.is_file())
    if not files:
        raise ValueError("No JPEG images found in " + str(folder))
    return files


class ColorDataset(Dataset):
    """
    Returns:
      grey   — shape (1, H, W), values in [0, 1]
      colour — shape (3, H, W), values in [0, 1]
      path   — source file path (useful for saving previews)
    """

    def __init__(self, root, image_size=288, limit=None):
        self.files = list_jpg_files(root)
        if limit is not None:
            self.files = self.files[: int(limit)]
        # Keep geometry simple: resize to a fixed square.
        self.to_tensor = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),  # RGB -> (3, H, W) in [0, 1]
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as image:
            colour = self.to_tensor(image.convert("RGB"))

        # Grey = average of R, G, B. Keep one channel.
        grey = colour.mean(dim=0, keepdim=True)
        return grey, colour, str(path)


def color_loaders(data_dir, batch_size, image_size=288, limit=None):
    """
    Build train / val / test loaders from a prepared classification folder:
      data_dir/train, data_dir/val, data_dir/test
    """
    data_dir = Path(data_dir)
    loaders = {}
    for split in ("train", "val", "test"):
        folder = data_dir / split
        if not folder.is_dir():
            raise ValueError("Missing split folder: " + str(folder))
        # Only shuffle training. Limit applies to every split for smoke tests.
        dataset = ColorDataset(folder, image_size=image_size, limit=limit)
        print(split, "images:", len(dataset), flush=True)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            # Parallel loading on Linux (Colab); Windows workers need extra setup.
            num_workers=0 if os.name == "nt" else 2,
        )
    return loaders

# Colouring figures: grey | prediction | real colour side by side, and training curves.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files only; no window (works on servers and Colab)
import matplotlib.pyplot as plt


def _to_image(tensor):
    """(C, H, W) or (1, H, W) tensor in [0, 1] -> numpy image for matplotlib."""
    tensor = tensor.detach().cpu().clamp(0, 1)
    if tensor.shape[0] == 1:
        return tensor[0].numpy()
    return tensor.permute(1, 2, 0).numpy()


def save_side_by_side(grey, pred, colour, path, title=None):
    """
    One row: grey | ours | real.
    grey/pred/colour are single-image tensors (no batch dimension).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 3, figsize=(9, 3))
    panels = [
        (_to_image(grey), "grey", "gray"),
        (_to_image(pred), "ours", None),
        (_to_image(colour), "real", None),
    ]
    for axis, (image, label, cmap) in zip(axes, panels):
        axis.imshow(image, cmap=cmap)
        axis.set_title(label)
        axis.axis("off")

    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_color_curves(history, destination):
    """
    Train vs validation curves for one colouring run: loss, PSNR and MAE per epoch.
    history is the list of per-epoch dicts written to history.csv.
    """
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [
        ("loss", "Loss (L1)"),
        ("psnr", "PSNR (higher is better)"),
        ("mae", "MAE (lower is better)"),
    ]
    for axis, (name, title) in zip(axes, panels):
        axis.plot(epochs, [row["train_" + name] for row in history], marker="o", label="train")
        axis.plot(epochs, [row["val_" + name] for row in history], marker="o", label="validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.legend()

    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def save_batch_previews(grey, pred, colour, folder, prefix="preview", max_images=8):
    """Save up to max_images previews from a batch."""
    folder = Path(folder)
    count = min(grey.size(0), max_images)
    paths = []
    for index in range(count):
        out = folder / f"{prefix}_{index:02d}.png"
        save_side_by_side(grey[index], pred[index], colour[index], out)
        paths.append(out)
    return paths

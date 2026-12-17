# Draws where the attention decoder looked for every word it wrote. Bright = it looked there more.
# python -m src.evaluation.caption_looks --checkpoint outputs/caption/attention/best.pt
import argparse

import numpy as np
import torch
from PIL import Image

from src.data.caption_dataset import split_words
from src.evaluation.caption_predict import ROOT, load_decoder
from src.training.caption_trainer import load_split

DATA_DIR = ROOT / "classification_data_square_288"
PHOTOS = ["Painted_Bunting_0005_15202", "Blue_Jay_0015_62916", "American_Goldfinch_0043_31993"]
PHOTO_SIZE = 288
COLUMNS = 6


def save_looks(photo, words, looks, destination):
    # looks: one row of 81 percentages per word.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = -(-(len(words) + 1) // COLUMNS)  # One extra place for the plain photo. Rounded up.
    figure, axes = plt.subplots(rows, COLUMNS, figsize=(COLUMNS * 2.4, rows * 2.7), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    axes.flat[0].imshow(photo)
    axes.flat[0].set_title("photo", fontsize=13)
    for axis, word, look in zip(axes.flat[1:], words, looks):
        # Stretch the 9 x 9 percentages over the photo. 1 = the region it looked at most for this word.
        look = Image.fromarray((look / look.max()).reshape(9, 9).astype(np.float32))
        look = np.asarray(look.resize((PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BILINEAR))
        axis.imshow((np.asarray(photo) * (0.15 + 0.85 * look[..., None])).clip(0, 255).astype(np.uint8))
        axis.set_title(word, fontsize=13, weight="bold")
    figure.tight_layout()
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Draw where the attention decoder looked for each word.")
    parser.add_argument("--checkpoint", default="outputs/caption/attention/best.pt")
    parser.add_argument("--photos", nargs="+", default=PHOTOS, help="Validation photo names, or part of them.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder, word_list, _ = load_decoder(args.checkpoint, device)
    if decoder.attention is None:
        raise SystemExit("This decoder has no attention: " + args.checkpoint)
    names, grids, _ = load_split(DATA_DIR, "val")
    for wanted in args.photos:
        index = next((i for i, name in enumerate(names) if wanted in name), None)
        if index is None:
            raise SystemExit("Not a validation photo: " + wanted)
        grid = torch.from_numpy(grids[index : index + 1].astype(np.float32)).to(device)
        written, looks = decoder.write(grid, return_looks=True)
        sentence = word_list.decode(written[0])
        with Image.open(DATA_DIR / "val" / (names[index] + ".jpg")) as image:
            photo = image.convert("RGB").resize((PHOTO_SIZE, PHOTO_SIZE))
        destination = (ROOT / args.checkpoint).parent / ("looks_" + names[index].split("/")[-1] + ".png")
        save_looks(photo, split_words(sentence), looks[0].cpu().numpy(), destination)
        print(sentence, "->", destination)


if __name__ == "__main__":
    main()

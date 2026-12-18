# Scores a trained decoder on a whole split and saves every caption, plus good and bad examples.
# python -m src.evaluation.caption_report --checkpoint outputs/caption/attention/best.pt
# Use --split test only once, at the very end.
import argparse
import json
import random
import textwrap

import torch
from PIL import Image

from src.data.caption_dataset import split_words
from src.evaluation.caption_metrics import FIXED_CAPTION, caption_scores, colour_parts
from src.evaluation.caption_predict import ROOT, load_decoder
from src.training.caption_trainer import load_split, write_captions

DATA_DIR = ROOT / "classification_data_square_288"


def right_and_wrong_colours(sentence, humans):
    pairs = colour_parts(split_words(sentence))
    human_pairs = set().union(*(colour_parts(split_words(human)) for human in humans))
    return len(pairs & human_pairs), len(pairs - human_pairs)


def pick_different(rows, count=4):
    # Skip species and captions already picked, so the examples are not four similar birds.
    picked = []
    for row in rows:
        species = row["photo"].split("/")[0]
        if all(species != other["photo"].split("/")[0] and row["caption"] != other["caption"] for other in picked):
            picked.append(row)
        if len(picked) == count:
            break
    return picked


def save_examples(rows, split, destination):
    # Top row: most colours right and none wrong. Bottom row: most colours wrong.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = random.Random(42).sample(rows, len(rows))  # Ties are broken at random, not by alphabet.
    good = pick_different(sorted((row for row in rows if row["wrong"] == 0), key=lambda row: -row["right"]))
    bad = pick_different(sorted(rows, key=lambda row: (-row["wrong"], row["right"])))
    figure, axes = plt.subplots(2, 4, figsize=(16, 11.5))
    for axis, row, colour in zip(axes.flat, good + bad, ["#0F6E56"] * 4 + ["#C62828"] * 4):
        with Image.open(DATA_DIR / split / (row["photo"] + ".jpg")) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(textwrap.fill("Decoder: " + row["caption"], 36), fontsize=11, color=colour, weight="bold")
        axis.set_xlabel(textwrap.fill("Person: " + row["humans"][0], 40), fontsize=10)
    figure.tight_layout(h_pad=1)
    figure.savefig(destination, dpi=110)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Score a caption decoder on one split.")
    parser.add_argument("--checkpoint", default="outputs/caption/attention/best.pt")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder, word_list, _ = load_decoder(args.checkpoint, device)
    names, grids, references = load_split(DATA_DIR, args.split)
    sentences = write_captions(decoder, word_list, grids, device)
    results = {
        "split": args.split,
        "photos": len(names),
        "decoder": dict(caption_scores(sentences, references), different_captions=len(set(sentences))),
        "fixed_sentence": caption_scores([FIXED_CAPTION] * len(names), references),
    }
    rows = []
    for name, sentence, humans in zip(names, sentences, references):
        right, wrong = right_and_wrong_colours(sentence, humans)
        rows.append({"photo": name, "caption": sentence, "right": right, "wrong": wrong, "humans": humans})

    output = (ROOT / args.checkpoint).parent
    (output / (args.split + "_scores.json")).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output / (args.split + "_captions.json")).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    save_examples(rows, args.split, output / (args.split + "_examples.png"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

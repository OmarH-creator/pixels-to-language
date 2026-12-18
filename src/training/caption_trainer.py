# Trains the caption decoder on the saved grids. The encoder is frozen and not even loaded here.
# Every epoch's decoder is kept in versions/. best.pt is the one with the lowest validation loss:
# the best at guessing the next word for photos it never studied. Choosing by BLEU-4 instead picked
# a decoder that repeats one popular sentence. Test photos are not used here.
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.caption_dataset import PADDING, CaptionDataset, WordList, make_batch, read_captions
from src.evaluation.caption_metrics import FIXED_CAPTION, caption_scores
from src.models.caption_decoder import CaptionDecoder
from src.visualization.curves import save_caption_curves

ROOT = Path(__file__).resolve().parents[2]


def run_epoch(decoder, loader, criterion, optimizer, device):
    # With an optimizer it learns. Without one it only measures the loss.
    decoder.train(optimizer is not None)
    total_loss = 0.0
    total_words = 0
    for batch, (grids, captions) in enumerate(loader, start=1):
        grids, captions = grids.to(device), captions.to(device)
        targets = captions[:, 1:]  # The word that should come after each position.
        with torch.set_grad_enabled(optimizer is not None):
            scores = decoder(grids, captions)
            loss = criterion(scores.flatten(0, 1), targets.flatten())
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)  # No single step may be huge.
            optimizer.step()
        words = (targets != PADDING).sum().item()
        total_loss += loss.item() * words
        total_words += words
        if optimizer is not None and batch % 10 == 0:  # One live line that keeps updating.
            print("  batch", batch, "of", len(loader), "loss", format(total_loss / total_words, ".3f"), end="\r", flush=True)
    return total_loss / total_words


def write_captions(decoder, word_list, grids, device, batch_size=128):
    # grids: the saved array of one split. Returns one sentence per photo.
    decoder.eval()
    sentences = []
    for start in range(0, len(grids), batch_size):
        batch = torch.from_numpy(grids[start : start + batch_size].astype(np.float32)).to(device)
        sentences += [word_list.decode(numbers) for numbers in decoder.write(batch)]
    return sentences


def load_split(data_dir, split):
    # Photo names, saved grids and human captions, all in the same order.
    folder = data_dir / "grids"
    names = json.loads((folder / (split + "_names.json")).read_text(encoding="utf-8"))
    captions = read_captions(data_dir, split)
    return names, np.load(folder / (split + ".npy"), mmap_mode="r"), [captions[name] for name in names]


def train_captioner(config):
    torch.manual_seed(int(config["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = ROOT / config["data_dir"]
    output = ROOT / config["output_dir"]
    (output / "versions").mkdir(parents=True, exist_ok=True)

    training = read_captions(data_dir, "train")
    word_list = WordList.build(
        [caption for group in training.values() for caption in group], int(config["min_count"])
    )
    batch_size = int(config["batch_size"])
    train_loader = DataLoader(
        CaptionDataset(data_dir, "train", word_list), batch_size, shuffle=True, collate_fn=make_batch
    )
    val_loader = DataLoader(CaptionDataset(data_dir, "val", word_list), batch_size, collate_fn=make_batch)
    _, val_grids, val_references = load_split(data_dir, "val")

    decoder_settings = dict(config["decoder"], word_count=len(word_list))
    decoder = CaptionDecoder(**decoder_settings).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PADDING)  # PADDING is filler: no loss for it.
    optimizer = torch.optim.Adam(decoder.parameters(), lr=float(config["learning_rate"]))
    print("Device:", device, "| words:", len(word_list), "| training captions:", len(train_loader.dataset))
    print("Saving to:", output, flush=True)

    fixed = caption_scores([FIXED_CAPTION] * len(val_references), val_references)
    history = []
    best = None
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.time()
        train_loss = run_epoch(decoder, train_loader, criterion, optimizer, device)
        val_loss = run_epoch(decoder, val_loader, criterion, None, device)
        sentences = write_captions(decoder, word_list, val_grids, device)
        scores = caption_scores(sentences, val_references)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **scores,
            "different_captions": len(set(sentences)),
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(" ".join(k + " " + (format(v, ".3f") if isinstance(v, float) else str(v)) for k, v in row.items()), flush=True)
        version = {
            "decoder": decoder.state_dict(),
            "settings": decoder_settings,
            "words": word_list.words,
            "encoder_checkpoint": config["encoder_checkpoint"],
            "epoch": epoch,
        }
        torch.save(version, output / "versions" / ("epoch_" + format(epoch, "02d") + ".pt"))
        if best is None or row["val_loss"] < best["val_loss"]:
            best = row
            torch.save(version, output / "best.pt")

    save_caption_curves(history, fixed, output / "curves.png")
    (output / "val_results.json").write_text(
        json.dumps({"config": config, "best": best, "fixed_sentence": fixed}, indent=2) + "\n", encoding="utf-8"
    )
    print("Kept epoch", best["epoch"], "with validation loss", round(best["val_loss"], 3))
    for name in ("bleu4", "rouge_l", "colour_check"):
        print(name, "decoder", round(best[name], 3), "| fixed sentence", round(fixed[name], 3), flush=True)

# Train / evaluate / run the colouring model.
#
# Every training run gets its own folder, so no run overwrites another:
#   outputs/colorization/run_YYYYMMDD-HHMMSS/
#       config.yaml   settings this run actually used
#       history.csv   loss, PSNR, MAE per epoch (also history.json)
#       curves.png    train vs validation curves
#       best.pt       best validation PSNR
#       previews/     grey | ours | real
# and one row per finished run is added to outputs/colorization/runs.csv.
#
# Smoke test (10 photos):
#   python -m src.training.train_color --config configs/color.yaml --limit 10 --epochs 2
#
# Full training:
#   python -m src.training.train_color --config configs/color.yaml
#
# Score a run (writes scores_<split>.csv into that run's folder):
#   python -m src.training.train_color --config configs/color.yaml --eval outputs/colorization/<run>/best.pt --split test
#
# Colour one photo:
#   python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/colorization/<run>/best.pt
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch import nn
from torchvision import transforms

from src.data.color_dataset import color_loaders
from src.evaluation.metrics import mae, psnr
from src.models.color_unet import build_color_model, load_trained_color_model
from src.visualization.color_preview import (
    save_batch_previews,
    save_color_curves,
    save_side_by_side,
)

ROOT = Path(__file__).resolve().parents[2]

# Columns of outputs/colorization/runs.csv: one row per finished training run.
RUN_COLUMNS = [
    "run",
    "started",
    "minutes",
    "epochs",
    "batch_size",
    "learning_rate",
    "image_size",
    "limit",
    "best_epoch",
    "best_val_psnr",
    "best_val_mae",
    "final_train_loss",
    "final_val_loss",
]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path):
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise SystemExit("Config must be a mapping: " + str(path))
    return config


def write_csv(path, rows):
    """Write a list of dicts as a CSV table; the first row's keys become the header."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_run_row(path, row):
    """Add one run to runs.csv, writing the header the first time."""
    new_file = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RUN_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def grey_baseline_batch(grey, colour):
    """Baseline: pretend the grey photo is already colour (repeat to 3 channels)."""
    grey_as_colour = grey.repeat(1, 3, 1, 1)
    return psnr(grey_as_colour, colour), mae(grey_as_colour, colour)


def run_epoch(model, loader, criterion, optimizer, device, train):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_psnr = 0.0
    total_mae = 0.0
    seen = 0

    for grey, colour, _paths in loader:
        grey = grey.to(device)
        colour = colour.to(device)
        batch = grey.size(0)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            pred = model(grey)
            loss = criterion(pred, colour)
            if train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * batch
        total_psnr += psnr(pred.detach(), colour) * batch
        total_mae += mae(pred.detach(), colour) * batch
        seen += batch

    return {
        "loss": total_loss / seen,
        "psnr": total_psnr / seen,
        "mae": total_mae / seen,
    }


@torch.no_grad()
def score_loader(model, loader, device, preview_dir=None):
    model.eval()
    total_psnr = 0.0
    total_mae = 0.0
    base_psnr = 0.0
    base_mae = 0.0
    seen = 0
    saved_preview = False

    for grey, colour, _paths in loader:
        grey = grey.to(device)
        colour = colour.to(device)
        pred = model(grey)
        batch = grey.size(0)

        total_psnr += psnr(pred, colour) * batch
        total_mae += mae(pred, colour) * batch
        b_psnr, b_mae = grey_baseline_batch(grey, colour)
        base_psnr += b_psnr * batch
        base_mae += b_mae * batch
        seen += batch

        if preview_dir and not saved_preview:
            save_batch_previews(grey, pred, colour, preview_dir, prefix="sample")
            saved_preview = True

    return {
        "psnr": total_psnr / seen,
        "mae": total_mae / seen,
        "baseline_psnr": base_psnr / seen,
        "baseline_mae": base_mae / seen,
    }


def train_color(config, limit=None, epochs_override=None):
    torch.manual_seed(42)
    device = pick_device()
    print("Device:", device, flush=True)

    # Settings this run actually uses (command-line overrides included).
    config = dict(config)
    if epochs_override is not None:
        config["epochs"] = epochs_override
    if limit is not None:
        config["limit"] = limit
    image_size = int(config.get("image_size", 288))
    batch_size = int(config.get("batch_size", 8))
    epochs = int(config.get("epochs", 20))
    limit = config.get("limit")

    started = datetime.now()
    output_root = ROOT / config.get("output_dir", "outputs/colorization")
    run_name = "run_" + started.strftime("%Y%m%d-%H%M%S")
    if limit:
        run_name += f"_limit{limit}"
    output = output_root / run_name
    preview_dir = output / "previews"
    preview_dir.mkdir(parents=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print("Run folder:", output, flush=True)

    loaders = color_loaders(
        ROOT / config["data_dir"],
        batch_size=batch_size,
        image_size=image_size,
        limit=limit,
    )

    bird_checkpoint = config.get("bird_checkpoint")
    if bird_checkpoint:
        bird_checkpoint = str(ROOT / bird_checkpoint)
    model = build_color_model(bird_checkpoint=bird_checkpoint)
    model.to(device)

    # Only decoder weights are trained (bird is frozen inside ColorUNet).
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("Trainable tensors:", len(trainable), flush=True)

    criterion = nn.L1Loss()  # MAE — matches the Phase-2 scoring idea
    optimizer = torch.optim.Adam(trainable, lr=float(config.get("learning_rate", 1e-3)))

    history = []
    best = None

    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(
            model, loaders["train"], criterion, optimizer, device, train=True
        )
        val_stats = run_epoch(
            model, loaders["val"], criterion, optimizer, device, train=False
        )
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_psnr": train_stats["psnr"],
            "train_mae": train_stats["mae"],
            "val_loss": val_stats["loss"],
            "val_psnr": val_stats["psnr"],
            "val_mae": val_stats["mae"],
        }
        history.append(row)
        (output / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        write_csv(output / "history.csv", history)
        save_color_curves(history, output / "curves.png")
        print(
            f"epoch {epoch:03d} | "
            f"train loss {train_stats['loss']:.4f} psnr {train_stats['psnr']:.2f} | "
            f"val loss {val_stats['loss']:.4f} psnr {val_stats['psnr']:.2f} mae {val_stats['mae']:.4f}",
            flush=True,
        )

        if best is None or val_stats["psnr"] > best["val_psnr"]:
            best = row
            torch.save(
                {
                    "model": model.state_dict(),
                    "val_psnr": val_stats["psnr"],
                    "config": config,
                },
                output / "best.pt",
            )
            # Refresh a small preview grid whenever we improve.
            with torch.no_grad():
                grey, colour, _ = next(iter(loaders["val"]))
                grey = grey.to(device)
                pred = model(grey)
                save_batch_previews(
                    grey.cpu(), pred.cpu(), colour, preview_dir, prefix="best"
                )

    append_run_row(
        output_root / "runs.csv",
        {
            "run": run_name,
            "started": started.strftime("%Y-%m-%d %H:%M:%S"),
            "minutes": round((datetime.now() - started).total_seconds() / 60, 1),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": config.get("learning_rate", 1e-3),
            "image_size": image_size,
            "limit": limit or "",
            "best_epoch": best["epoch"],
            "best_val_psnr": round(best["val_psnr"], 4),
            "best_val_mae": round(best["val_mae"], 4),
            "final_train_loss": round(history[-1]["train_loss"], 4),
            "final_val_loss": round(history[-1]["val_loss"], 4),
        },
    )

    print("Best val PSNR:", round(best["val_psnr"], 3), "at epoch", best["epoch"], flush=True)
    print("Saved:", output / "best.pt", flush=True)
    print("Logged run in:", output_root / "runs.csv", flush=True)
    return output / "best.pt"


def eval_color(config, checkpoint, limit=None, split="val"):
    """Score a trained run. Results go into the folder that holds the checkpoint."""
    device = pick_device()
    loaders = color_loaders(
        ROOT / config["data_dir"],
        batch_size=int(config.get("batch_size", 8)),
        image_size=int(config.get("image_size", 288)),
        limit=limit if limit is not None else config.get("limit"),
    )

    model, _settings = load_trained_color_model(checkpoint)
    model.to(device)

    output = Path(checkpoint).parent
    preview_dir = output / f"previews_{split}"
    scores = score_loader(model, loaders[split], device, preview_dir=preview_dir)
    scores_path = output / f"scores_{split}.json"
    scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    write_csv(output / f"scores_{split}.csv", [{"split": split, **scores}])
    print("Split:", split, flush=True)
    print("Ours   PSNR:", round(scores["psnr"], 3), "MAE:", round(scores["mae"], 4), flush=True)
    print(
        "Grey   PSNR:",
        round(scores["baseline_psnr"], 3),
        "MAE:",
        round(scores["baseline_mae"], 4),
        flush=True,
    )
    print("Wrote:", scores_path, flush=True)
    print("Previews:", preview_dir, flush=True)
    return scores


@torch.no_grad()
def predict_color(image_path, checkpoint):
    """
    Colour one photo. Saves next to the checkpoint, in predictions/:
      <name>_colour.png      the coloured photo
      <name>_compare.png     grey | ours | original
    The photo is squeezed to a square, like the training photos.
    """
    model, settings = load_trained_color_model(checkpoint)
    image_size = int(settings.get("image_size", 288))
    to_tensor = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )
    with Image.open(image_path) as image:
        original = to_tensor(image.convert("RGB"))
    grey = original.mean(dim=0, keepdim=True)  # same grey as training
    pred = model(grey.unsqueeze(0))[0]

    folder = Path(checkpoint).parent / "predictions"
    folder.mkdir(exist_ok=True)
    name = Path(image_path).stem
    colour_path = folder / f"{name}_colour.png"
    compare_path = folder / f"{name}_compare.png"
    transforms.ToPILImage()(pred).save(colour_path)
    save_side_by_side(grey, pred, original, compare_path, title=name)
    print("Coloured photo:", colour_path, flush=True)
    print("Comparison:", compare_path, flush=True)
    return colour_path


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate bird colouring.")
    parser.add_argument("--config", default="configs/color.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Use only N images per split (smoke test).")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument("--eval", metavar="CHECKPOINT", default=None, help="Score a checkpoint instead of training.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.eval:
        eval_color(config, args.eval, limit=args.limit, split=args.split)
    else:
        train_color(config, limit=args.limit, epochs_override=args.epochs)


if __name__ == "__main__":
    main()

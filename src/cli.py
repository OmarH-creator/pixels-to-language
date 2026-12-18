# From the repository folder:
#   python -m src.cli train --task classification --config configs/cls_transfer.yaml
#   python -m src.cli predict --task classification --image path\to\bird.jpg --checkpoint outputs\classification\resnet18\best.pt
#   python -m src.cli train --task caption --config configs/caption_lstm.yaml
#   python -m src.cli predict --task caption --image path\to\bird.jpg
#   python -m src.cli train --task colorization --config configs/color.yaml
#   python -m src.cli eval --task colorization --config configs/color.yaml --checkpoint outputs\colorization\<run>\best.pt --split test
#   python -m src.cli predict --task colorization --image path\to\bird.jpg --checkpoint outputs\colorization\<run>\best.pt
#
# Final models: put classification.pt, colorization.pt and captioning.pt in final_models/
# (repository root), then predict needs no --checkpoint:
#   python -m src.cli predict --task classification --image path\to\bird.jpg
import argparse
from src.evaluation.classify_predict import predict_species
from pathlib import Path

TASKS = ("classification", "caption", "colorization")
FINAL = Path(__file__).resolve().parents[1] / "final_models"
FINAL_FILES = {"classification": "classification.pt", "colorization": "colorization.pt", "caption": "captioning.pt"}


def final_model(name):
    path = FINAL / name
    if not path.is_file():
        raise SystemExit(
            f"WARNING: model not found: {path}\n"
            f"Make sure the models are in: {FINAL}\n"
            "  final_models/classification.pt\n"
            "  final_models/colorization.pt\n"
            "  final_models/captioning.pt\n"
            "Download them from the project's Google Drive link (README, 'Run the final models')."
        )
    return path


def load_config(path):
    try:
        import yaml
    except ImportError as error:
        raise SystemExit("Install PyYAML: pip install pyyaml") from error
    path = Path(path)
    if not path.is_file():
        raise SystemExit("Config not found: " + str(path))
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise SystemExit("Config must be a mapping: " + str(path))
    return config


def run_colorization(args, parser):
    if args.command == "train":
        from src.training.train_color import train_color

        train_color(load_config(args.config), limit=args.limit, epochs_override=args.epochs)
        return
    if args.command == "eval":
        from src.training.train_color import eval_color

        eval_color(load_config(args.config), args.checkpoint, limit=args.limit, split=args.split)
        return
    from src.training.train_color import predict_color

    predict_color(args.image, args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description="Train or run the project's models.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train")
    train.add_argument("--task", required=True, choices=TASKS)
    train.add_argument("--config", required=True)
    train.add_argument("--limit", type=int, help="Colorization: use only N photos per split (quick check).")
    train.add_argument("--epochs", type=int, help="Colorization: override the epochs in the config.")

    predict = commands.add_parser("predict")
    predict.add_argument("--task", required=True, choices=TASKS)
    predict.add_argument("--image", required=True)
    predict.add_argument("--checkpoint", help="Default: the task's file in final_models/.")

    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--task", required=True, choices=("colorization",))
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", default="val", choices=("train", "val", "test"))
    evaluate.add_argument("--limit", type=int, help="Use only N photos per split (quick check).")

    args = parser.parse_args()
    if args.command == "predict" and not args.checkpoint:
        args.checkpoint = final_model(FINAL_FILES[args.task])
    if args.task == "colorization":
        run_colorization(args, parser)
        return
    if args.task == "caption":
        if args.command == "train":
            from src.training.caption_trainer import train_captioner

            train_captioner(load_config(args.config))
            return
        from src.evaluation.caption_predict import predict_caption

        # The caption decoder reads photos through the classification model.
        encoder = FINAL / FINAL_FILES["classification"]
        predict_caption(args.image, args.checkpoint, encoder if encoder.is_file() else None)
        return
    if args.command == "train":
        from src.training.trainer import train_model

        train_model(load_config(args.config))
        return

    predict_species(args.image, args.checkpoint)


if __name__ == "__main__":
    main()

# From the repository folder:
#   python -m src.cli train --task classification --config configs/cls_transfer.yaml
#   python -m src.cli predict --task classification --image path\to\bird.jpg --checkpoint outputs\classification\resnet18\best.pt
#   python -m src.cli train --task caption --config configs/caption_lstm.yaml
#   python -m src.cli predict --task caption --image path\to\bird.jpg
#   python -m src.cli train --task colorization --config configs/color.yaml
#   python -m src.cli eval --task colorization --config configs/color.yaml --checkpoint outputs\colorization\<run>\best.pt --split test
#   python -m src.cli predict --task colorization --image path\to\bird.jpg --checkpoint outputs\colorization\<run>\best.pt
import argparse
from pathlib import Path

TASKS = ("classification", "caption", "colorization")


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
    if not args.checkpoint:
        parser.error("--checkpoint is required for colorization.")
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
    predict.add_argument("--checkpoint", help="Needed for classification and colorization. Captioning has a default.")

    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--task", required=True, choices=("colorization",))
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", default="val", choices=("train", "val", "test"))
    evaluate.add_argument("--limit", type=int, help="Use only N photos per split (quick check).")

    args = parser.parse_args()
    if args.task == "colorization":
        run_colorization(args, parser)
        return
    if args.task == "caption":
        if args.command == "train":
            from src.training.caption_trainer import train_captioner

            train_captioner(load_config(args.config))
            return
        from src.evaluation.caption_predict import predict_caption

        predict_caption(args.image, args.checkpoint or "outputs/caption/attention/best.pt")
        return
    if args.command == "train":
        from src.training.trainer import train_model

        train_model(load_config(args.config))
        return
    if not args.checkpoint:
        parser.error("--checkpoint is required for classification.")
    from src.training.trainer import predict_image

    predict_image(args.image, args.checkpoint)


if __name__ == "__main__":
    main()

# Copies runs that already finished into MLflow, so every task can be compared in one dashboard.
# Nothing is trained again: it reads the history files each run saved under outputs/.
#
#   pip install mlflow
#   python -m src.evaluation.replay_to_mlflow
#   mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db      then open http://localhost:5000
#
# Running it twice is safe: a run already in MLflow is skipped.
import csv
import json
from pathlib import Path

import mlflow
import yaml

OUTPUTS = Path("outputs")
DATABASE = "sqlite:///outputs/mlflow.db"
PICTURES = (OUTPUTS / "mlflow_artifacts").resolve().as_uri()  # Inside outputs/, so git ignores it.

# What each run changed, for runs that saved no config file. Taken from the report.
NOTES = {
    "baseline_30": {"model": "V2 residual, 11 layers", "image_size": 224, "epochs": 30},
    "aug_30": {"model": "V2 residual, 11 layers", "image_size": 224, "epochs": 30,
               "augmentation": "flip, colour jitter, random erasing"},
    "crop_attention_cutmix_30": {"model": "V2 + spatial attention pooling", "image_size": 224,
                                 "epochs": 30, "augmentation": "bird crop + CutMix"},
    "crop_attention_cutmix_100": {"model": "V2 + spatial attention pooling", "image_size": 224,
                                  "epochs": 100, "augmentation": "bird crop + CutMix"},
    "deep_288_100": {"model": "25 layers + spatial attention pooling", "image_size": 288,
                     "epochs": 100, "augmentation": "bird crop + CutMix"},
    "square_288_400_wd005": {"model": "25 layers + spatial attention pooling", "image_size": 288,
                             "epochs": 400, "weight_decay": 0.05, "augmentation": "square crop + CutMix"},
    "lstm": {"decoder": "LSTM", "compare_photos": False, "attention": False, "epochs": 20,
             "kept_by": "average of the three scores"},
    "lstm_run2": {"decoder": "LSTM", "compare_photos": True, "attention": False, "epochs": 20,
                  "kept_by": "lowest validation loss"},
    "attention": {"decoder": "LSTM + attention", "compare_photos": True, "attention": True,
                  "epochs": 20, "kept_by": "lowest validation loss"},
    "colorization": {"model": "U-Net", "loss": "L1", "epochs": 20},
}


def flat(settings, prefix=""):
    # MLflow wants flat settings: {"decoder": {"dropout": 0.5}} becomes {"decoder.dropout": 0.5}.
    result = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            result.update(flat(value, prefix + key + "."))
        else:
            result[prefix + key] = value
    return result


def config_for(folder):
    # A config whose output_dir is this folder gives the exact settings.
    for path in Path("configs").glob("*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if Path(str(config.get("output_dir", ""))) == folder:
            return flat(config)
    return {}


def epochs_from_history(path):
    # Two shapes exist: {"val_loss": [..], ...} (classification) or [{"epoch": 1, ...}, ...].
    history = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(history, dict):
        length = len(next(iter(history.values())))
        return [{name: values[i] for name, values in history.items()} | {"epoch": i + 1}
                for i in range(length)]
    return history


def epochs_from_csv(path):
    # The ResNet-18 files: one row per epoch, plus a last row with the test scores.
    epochs, settings, test = [], {}, {}
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            settings = {k: row[k] for k in ("backbone", "learning_rate", "batch_size", "seed")}
            numbers = {k: float(v) for k, v in row.items() if v and k.startswith(("train_", "val_", "test_"))}
            if row["phase"] == "epoch":
                epochs.append(numbers | {"epoch": int(row["epoch"])})
            else:
                test = {k: v for k, v in numbers.items() if k.startswith("test_")}
    return epochs, settings, test


def final_scores(folder):
    # Scores measured once at the end, e.g. test_scores.json or scores_test.json.
    scores = {}
    for name in ("val_scores.json", "test_scores.json", "scores_val.json", "scores_test.json"):
        path = folder / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        split = "val" if "val" in name else "test"
        data = data.get("decoder", data)  # Caption files keep our scores under "decoder".
        scores.update({f"final_{split}_{k}": v for k, v in data.items() if isinstance(v, (int, float))})
    return scores


def experiment(task):
    if mlflow.get_experiment_by_name(task) is None:
        mlflow.create_experiment(task, artifact_location=f"{PICTURES}/{task}")
    mlflow.set_experiment(task)


def already_logged(name):
    return not mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{name}'").empty


def log_run(task, name, epochs, settings, extra_scores, pictures):
    experiment(task)
    if already_logged(name):
        print("Skipped (already in MLflow):", task, name)
        return
    with mlflow.start_run(run_name=name, tags={"source": "replayed from saved history after training"}):
        mlflow.log_params({k: str(v)[:500] for k, v in settings.items()})
        for row in epochs:
            numbers = {k: float(v) for k, v in row.items() if k != "epoch" and isinstance(v, (int, float))}
            mlflow.log_metrics(numbers, step=int(row["epoch"]))
        if extra_scores:
            mlflow.log_metrics(extra_scores)
        for picture in pictures:
            mlflow.log_artifact(str(picture))
    print("Logged:", task, name, "-", len(epochs), "epochs")


def task_of(folder):
    if "caption" in folder.parts:
        return "captioning"
    if "colorization" in folder.parts:
        return "colorization"
    return "classification"


def main():
    mlflow.set_tracking_uri(DATABASE)
    for history in sorted(OUTPUTS.rglob("history.json")):
        folder = history.parent
        settings = NOTES.get(folder.name, {}) | config_for(folder)
        pictures = sorted(folder.glob("*curves*.png")) + sorted(folder.glob("*examples*.png"))
        log_run(task_of(folder), folder.name, epochs_from_history(history), settings,
                final_scores(folder), pictures)
    for path in sorted((OUTPUTS / "transfer_learning_resnet18").glob("classification_resnet18_run*.csv")):
        epochs, settings, test = epochs_from_csv(path)
        curves = path.parent / path.name.replace("classification_resnet18_", "curves_").replace(".csv", ".png")
        log_run("classification", "resnet18_" + path.stem.split("_")[-1], epochs,
                settings | {"model": "ResNet-18 pretrained on ImageNet"}, test,
                [curves] if curves.is_file() else [])


if __name__ == "__main__":
    main()

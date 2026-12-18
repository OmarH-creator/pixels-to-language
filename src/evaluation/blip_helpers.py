import json
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from src.data.caption_dataset import read_captions

project = Path(__file__).resolve().parents[2]
data = project / "classification_data_square_288"
output = project / "outputs/blip"
model_name = "Salesforce/blip-image-captioning-base"
device = "cuda" if torch.cuda.is_available() else "cpu"


def photo_name(photo):
    return photo.parent.name + "/" + photo.stem


def load_test_data():
    photos = sorted((data / "test").glob("*/*.jpg"))
    folder = data
    if not (folder / "captions/test").exists():
        folder = project / "classification_data"

    humans = read_captions(folder, "test")
    names = [photo_name(photo) for photo in photos]
    if len(photos) != 5794 or set(names) != set(humans):
        raise ValueError("Expected 5,794 test photos with matching captions.")

    # Keep the descriptions in the same order as the photos.
    references = [humans[name] for name in names]
    return photos, references


def load_blip():
    print("Loading BLIP on", device)
    cache = "D:/BLIP-local/models" if Path("D:/").exists() else None
    processor = BlipProcessor.from_pretrained(model_name, cache_dir=cache)
    model = BlipForConditionalGeneration.from_pretrained(model_name, cache_dir=cache)
    return processor, model.to(device).eval()


@torch.inference_mode()
def describe_batch(photos, processor, model):
    images = []
    for photo in photos:
        with Image.open(photo) as image:
            images.append(image.convert("RGB"))

    inputs = processor(images=images, return_tensors="pt").to(device)
    tokens = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    return processor.batch_decode(tokens, skip_special_tokens=True)


def save_results(photos, captions, references, scores):
    rows = []
    for photo, caption, humans in zip(photos, captions, references):
        rows.append({"photo": photo_name(photo), "caption": caption, "humans": humans})

    output.mkdir(parents=True, exist_ok=True)
    (output / "test_captions.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output / "test_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print("BLEU-4:", round(scores["bleu4"], 3))
    print("ROUGE-L:", round(scores["rouge_l"], 3))

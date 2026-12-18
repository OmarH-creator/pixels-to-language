# Writes a caption for one photo: photo -> encoder -> grid -> decoder -> sentence.
from pathlib import Path

import torch
from PIL import Image

from src.data.caption_dataset import WordList
from src.data.save_grids import load_encoder, photo_transform, photos_to_grids
from src.models.caption_decoder import CaptionDecoder

ROOT = Path(__file__).resolve().parents[2]
PHOTO_SIZE = 288


def load_decoder(checkpoint_path, device):
    checkpoint_path = ROOT / checkpoint_path  # An absolute path stays as it is.
    if not checkpoint_path.is_file():
        raise SystemExit("Checkpoint not found: " + str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    decoder = CaptionDecoder(**checkpoint["settings"])
    decoder.load_state_dict(checkpoint["decoder"])
    return decoder.to(device).eval(), WordList(checkpoint["words"]), checkpoint


def open_square_photo(image_path):
    # A new photo has no bird box, so take the largest centre square.
    # Best results need the bird large and near the centre, as in the training crops.
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        side = min(image.size)
        left = (image.width - side) // 2
        top = (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        return image.resize((PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BILINEAR)


def predict_caption(image_path, checkpoint_path, encoder_path=None):
    if not Path(image_path).is_file():
        raise SystemExit("Image not found: " + str(image_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder, word_list, checkpoint = load_decoder(checkpoint_path, device)
    # The encoder is the classification model; by default, the path saved at training time.
    encoder = load_encoder(ROOT / (encoder_path or checkpoint["encoder_checkpoint"]), device)
    photo = photo_transform(open_square_photo(image_path)).unsqueeze(0).to(device)
    sentence = word_list.decode(decoder.write(photos_to_grids(encoder, photo))[0])
    print(sentence)
    return sentence

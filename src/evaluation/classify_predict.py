# Names the species in one photo with the final 25-layer CNN (71.5% test accuracy).
# train.py saved that model as plain weights, so the species names come from configs/bird_species.txt.
from pathlib import Path

import torch
from torchvision import transforms

from src.evaluation.caption_predict import open_square_photo
from src.models.baseline_cnn import BaselineCNN

ROOT = Path(__file__).resolve().parents[2]
SPECIES_FILE = ROOT / "configs" / "bird_species.txt"

# Same steps as Evaluate_test.py: the photo is already 288 x 288, then ImageNet colour scaling.
to_input = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict_species(image_path, checkpoint_path, top=5):
    image_path, checkpoint_path = ROOT / image_path, ROOT / checkpoint_path  # Absolute paths stay as they are.
    if not image_path.is_file():
        raise SystemExit("Image not found: " + str(image_path))
    if not checkpoint_path.is_file():
        raise SystemExit("Checkpoint not found: " + str(checkpoint_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "backbone" in weights:
        # A transfer-learning file (ResNet) from trainer.py, which stores its own species names.
        from src.training.trainer import predict_image

        return predict_image(image_path, checkpoint_path)

    model = BaselineCNN(num_classes=200)
    model.load_state_dict(weights)
    model.to(device).eval()
    species = SPECIES_FILE.read_text(encoding="utf-8").split()

    photo = to_input(open_square_photo(image_path)).unsqueeze(0).to(device)
    with torch.no_grad():
        chances = torch.softmax(model(photo), dim=1)[0]
    scores, indices = torch.topk(chances, top)
    for score, index in zip(scores.tolist(), indices.tolist()):
        name = species[index].split(".", 1)[1].replace("_", " ")  # "017.Cardinal" -> "Cardinal"
        print(f"{name:<32}{score:.1%}")
    return species[indices[0]]

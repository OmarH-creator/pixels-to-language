import json
import numpy as np
from src.evaluation.color_helpers import output


def score(prediction, original):
    """Compare RGB images with pixel values between 0 and 1."""
    error = prediction - original
    mae = np.mean(np.abs(error))
    mse = np.mean(error ** 2)
    if mse == 0:
        return float("inf"), 0.0
    psnr = -10 * np.log10(mse)
    return float(psnr), float(mae)


def save_scores(photos, scores_by_model):
    output.mkdir(parents=True, exist_ok=True)
    results = {"test_images": len(photos)}
    for name, scores in scores_by_model.items():
        psnr, mae = np.mean(scores, axis=0)
        print(name, "PSNR:", round(psnr, 3), "MAE:", round(mae, 5))

        # JSON needs text for an infinite score.
        if np.isinf(psnr):
            psnr = "Infinity"
        results[name] = {"psnr_db": psnr, "mae": mae}

    with open(output / "test_scores.json", "w") as file:
        json.dump(results, file, indent=2, allow_nan=False)

    with open(output / "test_images.txt", "w") as file:
        for photo in photos:
            file.write(photo.parent.name + "/" + photo.name + "\n")
    print("Saved results in", output)

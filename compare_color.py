from src.evaluation.color_helpers import load_models, test_photos, load_photo, save_example
from src.evaluation.color_helpers import predict_unet, predict_zhang
from src.evaluation.color_metrics import score, save_scores


def main():
    photos = test_photos()
    unet, zhang = load_models()
    scores = {"grayscale": [], "unet": [], "zhang": []}

    for number, photo in enumerate(photos, start=1):
        # Both models get the same gray photo.
        original, gray = load_photo(photo)
        ours = predict_unet(gray, unet)
        theirs = predict_zhang(gray, zhang)

        # Compare each result with the original colors.
        scores["grayscale"].append(score(gray, original))
        scores["unet"].append(score(ours, original))
        scores["zhang"].append(score(theirs, original))

        if number % 500 == 1:
            save_example(photo, gray, ours, theirs, original)
        if number % 100 == 0:
            print(number, "of", len(photos))

    save_scores(photos, scores)


if __name__ == "__main__":
    main()

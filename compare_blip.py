from src.evaluation.blip_helpers import load_test_data, load_blip, describe_batch, save_results
from src.evaluation.caption_metrics import caption_scores

batch_size = 16


def main():
    photos, references = load_test_data()
    processor, model = load_blip()

    # Describe a few photos at a time.
    captions = []
    for start in range(0, len(photos), batch_size):
        batch = photos[start:start + batch_size]
        captions.extend(describe_batch(batch, processor, model))
        print(len(captions), "of", len(photos))

    # Compare BLIP's captions with the human descriptions.
    scores = caption_scores(captions, references)
    scores["different_captions"] = len(set(captions))
    save_results(photos, captions, references, scores)


if __name__ == "__main__":
    main()

# Cheap bug detector: can the decoder memorise one caption for each of 10 photos?
# If it cannot, something is broken, and full training would only waste time.
# Run: python -m src.training.caption_check
# With attention: python -m src.training.caption_check --attention
import argparse

import torch
from torch import nn

from src.data.caption_dataset import PADDING, UNKNOWN, CaptionDataset, WordList, make_batch, read_captions
from src.models.caption_decoder import CaptionDecoder

DATA_DIR = "classification_data_square_288"
PHOTOS = 10
STEPS = 300


def main():
    parser = argparse.ArgumentParser(description="Check that the decoder can memorise 10 captions.")
    parser.add_argument("--attention", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    captions = read_captions(DATA_DIR, "train")
    word_list = WordList.build([caption for group in captions.values() for caption in group])
    dataset = CaptionDataset(DATA_DIR, "train", word_list)

    # One caption per photo, without rare words, because the decoder never writes UNKNOWN.
    item_of_photo = {}
    for index, (photo, numbers) in enumerate(dataset.items):
        if UNKNOWN not in numbers:
            item_of_photo.setdefault(photo, index)
    items = list(item_of_photo.values())
    gap = len(items) // PHOTOS  # Spread the 10 photos over the whole training set.
    grids, numbers = make_batch([dataset[items[i * gap]] for i in range(PHOTOS)])
    grids, numbers = grids.to(device), numbers.to(device)

    decoder = CaptionDecoder(len(word_list), dropout=0.0, compare_photos=True, attention=args.attention).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=PADDING)
    for step in range(1, STEPS + 1):
        scores = decoder(grids, numbers)
        loss = criterion(scores.flatten(0, 1), numbers[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print("step", step, "loss", round(loss.item(), 4), flush=True)

    decoder.eval()
    correct = 0
    for written, real in zip(decoder.write(grids), numbers):
        written, real = word_list.decode(written), word_list.decode(real)
        correct += written == real
        print("OK   " if written == real else "WRONG", written)
    print(correct, "of", PHOTOS, "captions memorised")


if __name__ == "__main__":
    main()

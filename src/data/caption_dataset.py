# The word list, and the (grid, caption as numbers) pairs the decoder learns from.
# Quick check: python -m src.data.caption_dataset
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PADDING, START, END, UNKNOWN = 0, 1, 2, 3
SPECIAL_WORDS = ["<PADDING>", "<START>", "<END>", "<UNKNOWN>"]


def split_words(caption):
    # "it's a yellow-green bird." -> ["it's", "a", "yellow", "green", "bird"]
    return re.findall(r"[a-z]+(?:'[a-z]+)?", caption.lower())


def read_captions(data_dir, split):
    # {"016.Painted_Bunting/Painted_Bunting_0006_15249": ["the shiny bird ...", ...], ...}
    folder = Path(data_dir) / "captions" / split
    captions = {}
    for path in sorted(folder.rglob("*.txt")):
        name = path.relative_to(folder).with_suffix("").as_posix()
        captions[name] = path.read_text(encoding="utf-8").splitlines()
    if not captions:
        raise ValueError("No captions in " + str(folder) + ". Run python -m src.data.clean_captions first.")
    return captions


class WordList:
    def __init__(self, words):
        self.words = words  # number -> word
        self.numbers = {word: number for number, word in enumerate(words)}  # word -> number

    @classmethod
    def build(cls, captions, min_count=5):
        # Use training captions only, so validation and test stay unseen.
        counts = Counter(word for caption in captions for word in split_words(caption))
        kept = [word for word, count in counts.items() if count >= min_count]
        kept.sort(key=lambda word: (-counts[word], word))  # Most common first.
        return cls(SPECIAL_WORDS + kept)

    def __len__(self):
        return len(self.words)

    def encode(self, caption):
        # "this bird has cpffee feathers" -> [START, 10, 6, 8, UNKNOWN, 35, END]
        numbers = [self.numbers.get(word, UNKNOWN) for word in split_words(caption)]
        return [START] + numbers + [END]

    def decode(self, numbers):
        words = []
        for number in numbers:
            number = int(number)
            if number == END:
                break
            if number not in (PADDING, START):
                words.append(self.words[number])
        return " ".join(words)


class CaptionDataset(Dataset):
    # One item is one caption with its photo's grid, so a photo appears once per caption.
    def __init__(self, data_dir, split, word_list):
        folder = Path(data_dir) / "grids"
        names_file = folder / (split + "_names.json")
        if not names_file.is_file():
            raise ValueError("Run python -m src.data.save_grids first.")
        names = json.loads(names_file.read_text(encoding="utf-8"))
        captions = read_captions(data_dir, split)
        self.grids = np.load(folder / (split + ".npy"), mmap_mode="r")  # Read from disk when needed.
        self.items = [
            (index, torch.tensor(word_list.encode(caption)))
            for index, name in enumerate(names)
            for caption in captions[name]
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        photo, numbers = self.items[index]
        return torch.from_numpy(self.grids[photo].astype(np.float32)), numbers


def make_batch(items):
    # Captions have different lengths, so shorter ones are filled with PADDING.
    grids, captions = zip(*items)
    return torch.stack(grids), pad_sequence(captions, batch_first=True, padding_value=PADDING)


def main():
    data_dir = "classification_data_square_288"
    training = read_captions(data_dir, "train")
    word_list = WordList.build([caption for group in training.values() for caption in group])
    print("Words in the list:", len(word_list))

    examples = {
        "this bird has a blue crown": "this bird has a blue crown",
        "this small bird has cpffee colored feathers.": "this small bird has <UNKNOWN> colored feathers",
    }
    for caption, expected in examples.items():
        numbers = word_list.encode(caption)
        print()
        print("caption:", caption)
        print("numbers:", numbers)
        print("back:   ", word_list.decode(numbers))
        if numbers[0] != START or numbers[-1] != END or word_list.decode(numbers) != expected:
            raise SystemExit("Not right yet. Expected back: " + expected + ", with START first and END last.")

    dataset = CaptionDataset(data_dir, "train", word_list)
    grids, captions = make_batch([dataset[index] for index in range(4)])
    print()
    print("Training captions:", len(dataset))
    print("One batch: grids", tuple(grids.shape), "captions", tuple(captions.shape))
    print("All good.")


if __name__ == "__main__":
    main()

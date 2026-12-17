# Three scores for captions, each from 0 (worst) to 1 (best):
#   BLEU-4:       are the caption's chains of 1 to 4 words in the human captions?
#   ROUGE-L:      how long is the word order shared with a human caption, gaps allowed?
#   Colour check: did a person also give that colour to that body part?
# A caption is a list of words. Each photo has a list of human captions.
import math
from collections import Counter

from src.data.caption_dataset import split_words

# The same sentence for every photo. It ignores the photo, so a useful decoder must beat it.
FIXED_CAPTION = "this bird has wings that are black and has a white belly"

COLOURS = {
    "black", "white", "red", "blue", "yellow", "green", "brown",
    "orange", "grey", "gray", "tan", "purple", "pink",
}
BODY_PARTS = {
    "belly": "belly", "breast": "belly", "chest": "belly", "abdomen": "belly", "underbelly": "belly",
    "wing": "wing", "wings": "wing", "primaries": "wing", "secondaries": "wing", "coverts": "wing",
    "head": "head", "crown": "head", "nape": "head",
    "beak": "beak", "bill": "beak",
    "feet": "feet", "legs": "feet", "tarsus": "feet",
    "throat": "throat", "back": "back", "tail": "tail",
}


def count_chains(words, length):
    return Counter(tuple(words[i : i + length]) for i in range(len(words) - length + 1))


def bleu4(captions, references):
    found = [0] * 4
    total = [0] * 4
    caption_length = 0
    human_length = 0
    for caption, humans in zip(captions, references):
        caption_length += len(caption)
        # The human caption closest in length decides whether ours is too short.
        human_length += min((abs(len(human) - len(caption)), len(human)) for human in humans)[1]
        for n in range(4):
            chains = count_chains(caption, n + 1)
            allowed = Counter()
            for human in humans:
                allowed |= count_chains(human, n + 1)  # Highest count in any one human caption.
            found[n] += sum((chains & allowed).values())
            total[n] += sum(chains.values())
    if min(found) == 0:
        return 0.0
    combined = math.exp(sum(math.log(f / t) for f, t in zip(found, total)) / 4)
    if caption_length < human_length:
        combined *= math.exp(1 - human_length / caption_length)  # Penalty for short captions.
    return combined


def shared_order(first, second):
    # Length of the longest list of words found in both, in the same order.
    previous = [0] * (len(second) + 1)
    for word in first:
        current = [0]
        for i, other in enumerate(second):
            current.append(previous[i] + 1 if word == other else max(previous[i + 1], current[i]))
        previous = current
    return previous[-1]


def rouge_l(captions, references):
    scores = []
    for caption, humans in zip(captions, references):
        shared = [shared_order(caption, human) for human in humans]
        if not caption or max(shared) == 0:
            scores.append(0.0)
            continue
        precision = max(shared) / len(caption)
        recall = max(s / len(human) for s, human in zip(shared, humans))
        # 1.2 is the usual setting for captions: recall counts a little more.
        scores.append((1 + 1.2**2) * precision * recall / (recall + 1.2**2 * precision))
    return sum(scores) / len(scores)


def colour_parts(words):
    # "has a blue and red head" -> {("blue", "head"), ("red", "head")}
    # "wings that are black"    -> {("black", "wing")}
    words = ["grey" if word == "gray" else word for word in words]
    pairs = set()
    for i, word in enumerate(words):
        if word not in BODY_PARTS:
            continue
        # Colours before the part: "black and white wings", "red breast and belly".
        # In "black bill and white belly", stop at "bill": its colour is not the belly's.
        j = i - 1
        found_colour = False
        while j >= 0 and (words[j] in COLOURS or words[j] in BODY_PARTS or words[j] == "and"):
            if words[j] in BODY_PARTS and (found_colour or words[j + 1] != "and"):
                break
            if words[j] in COLOURS:
                found_colour = True
                pairs.add((words[j], BODY_PARTS[word]))
            j -= 1
        j = i + 1  # Colours after the part: "wings are black", "wings that are black and white".
        if words[j : j + 1] == ["that"]:
            j += 1
        if words[j : j + 1] in (["is"], ["are"]):
            j += 1
            while j < len(words) and (words[j] in COLOURS or words[j] == "and"):
                if words[j] in COLOURS:
                    pairs.add((words[j], BODY_PARTS[word]))
                j += 1
    return pairs


def colour_check(captions, references):
    correct = 0
    named = 0
    for caption, humans in zip(captions, references):
        human_pairs = set().union(*(colour_parts(human) for human in humans))
        pairs = colour_parts(caption)
        correct += len(pairs & human_pairs)
        named += len(pairs)
    # Colours named per caption is reported too: naming no colours is an easy way to avoid mistakes.
    return (correct / named if named else 0.0), named / len(captions)


def caption_scores(captions, references):
    # captions: one string per photo. references: a list of human strings per photo.
    captions = [split_words(caption) for caption in captions]
    references = [[split_words(human) for human in humans] for humans in references]
    colour_score, colours_named = colour_check(captions, references)
    return {
        "bleu4": bleu4(captions, references),
        "rouge_l": rouge_l(captions, references),
        "colour_check": colour_score,
        "colours_per_caption": colours_named,
    }

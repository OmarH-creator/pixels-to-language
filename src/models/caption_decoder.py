# The decoder: turns a photo's grid (81 regions x 512 numbers) into a sentence, one word at a time.
import torch
from torch import nn

from src.data.caption_dataset import END, PADDING, START, UNKNOWN


class CaptionDecoder(nn.Module):
    def __init__(
        self, word_count, grid_size=512, embedding_size=256, memory_size=512, dropout=0.5, compare_photos=False
    ):
        super().__init__()
        # Every word's own list of numbers. Starts random and is learned.
        self.embedding = nn.Embedding(word_count, embedding_size, padding_idx=PADDING)
        # Run 1 did not have this step (False), and its first memory was almost the same for every bird.
        # It subtracts what a typical photo has, so what is special about this bird stands out.
        self.compare_photos = nn.BatchNorm1d(grid_size) if compare_photos else None
        # The photo's average fills both memories before the first word.
        self.first_whiteboard = nn.Linear(grid_size, memory_size)
        self.first_notebook = nn.Linear(grid_size, memory_size)
        self.lstm = nn.LSTMCell(embedding_size, memory_size)
        self.dropout = nn.Dropout(dropout)  # Hides random numbers while training, against memorising.
        self.word_scores = nn.Linear(memory_size, word_count)

    def start_memory(self, grids):
        average = grids.mean(dim=1)  # (batch, 81, 512) -> (batch, 512)
        if self.compare_photos is None:
            return torch.tanh(self.first_whiteboard(average)), torch.tanh(self.first_notebook(average))
        average = self.compare_photos(average)
        return self.first_whiteboard(average), self.first_notebook(average)

    def step(self, last_words, memory):
        # One round: last word + old memory -> a score for every word + new memory.
        whiteboard, notebook = self.lstm(self.dropout(self.embedding(last_words)), memory)
        return self.word_scores(self.dropout(whiteboard)), (whiteboard, notebook)

    def forward(self, grids, captions):
        # Learning: the correct previous word goes in at every step (teacher forcing).
        memory = self.start_memory(grids)
        all_scores = []
        for position in range(captions.size(1) - 1):  # Nothing comes after the last word.
            scores, memory = self.step(captions[:, position], memory)
            all_scores.append(scores)
        return torch.stack(all_scores, dim=1)  # (batch, words, word_count)

    @torch.no_grad()
    def write(self, grids, max_words=40):
        # Writing alone: its own last word goes in at every step.
        memory = self.start_memory(grids)
        words = torch.full((grids.size(0),), START, device=grids.device)
        finished = torch.zeros(grids.size(0), dtype=torch.bool, device=grids.device)
        written = []
        for _ in range(max_words):
            scores, memory = self.step(words, memory)
            scores[:, [PADDING, START, UNKNOWN]] = float("-inf")  # Never write these.
            words = scores.argmax(dim=1)  # Pick the highest score.
            written.append(words)
            finished |= words == END
            if finished.all():
                break
        return torch.stack(written, dim=1)  # WordList.decode stops at each END.

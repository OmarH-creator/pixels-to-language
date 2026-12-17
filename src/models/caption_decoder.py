# The decoder: turns a photo's grid (81 regions x 512 numbers) into a sentence, one word at a time.
import torch
from torch import nn

from src.data.caption_dataset import END, PADDING, START, UNKNOWN


class Attention(nn.Module):
    # Before each word: which of the 81 regions matter now? (As in "Show, Attend and Tell", 2015.)
    def __init__(self, grid_size, memory_size, attention_size):
        super().__init__()
        # Puts every region on the same scale: how is it different from a typical region?
        self.compare_regions = nn.BatchNorm1d(grid_size)
        self.read_region = nn.Linear(grid_size, attention_size)
        self.read_whiteboard = nn.Linear(memory_size, attention_size)
        self.score = nn.Linear(attention_size, 1)

    def prepare(self, grids):
        # The photo does not change while writing, so this part is done once per photo.
        regions = self.compare_regions(grids.flatten(0, 1)).view_as(grids)
        return regions, self.read_region(regions)

    def forward(self, prepared, whiteboard):
        regions, region_notes = prepared
        question = self.read_whiteboard(whiteboard).unsqueeze(1)  # (batch, 1, attention_size)
        scores = self.score(torch.tanh(region_notes + question)).squeeze(2)  # (batch, 81)
        percentages = scores.softmax(dim=1)  # 81 positive numbers that add up to 1.
        mix = (regions * percentages.unsqueeze(2)).sum(dim=1)  # (batch, 512)
        return mix, percentages


class CaptionDecoder(nn.Module):
    def __init__(
        self,
        word_count,
        grid_size=512,
        embedding_size=256,
        memory_size=512,
        dropout=0.5,
        compare_photos=False,
        attention=False,
        attention_size=256,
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
        # Without attention only the last word goes in. With it, the last word and the mix of regions.
        self.attention = Attention(grid_size, memory_size, attention_size) if attention else None
        self.lstm = nn.LSTMCell(embedding_size + (grid_size if attention else 0), memory_size)
        self.dropout = nn.Dropout(dropout)  # Hides random numbers while training, against memorising.
        self.word_scores = nn.Linear(memory_size, word_count)

    def start_memory(self, grids):
        average = grids.mean(dim=1)  # (batch, 81, 512) -> (batch, 512)
        if self.compare_photos is None:
            return torch.tanh(self.first_whiteboard(average)), torch.tanh(self.first_notebook(average))
        average = self.compare_photos(average)
        return self.first_whiteboard(average), self.first_notebook(average)

    def prepare_regions(self, grids):
        return None if self.attention is None else self.attention.prepare(grids)

    def step(self, last_words, memory, prepared=None):
        # One round: last word + old memory -> a score for every word + new memory.
        # The third result is where it looked: 81 percentages, or None without attention.
        lstm_input = self.dropout(self.embedding(last_words))
        looked = None
        if self.attention is not None:
            mix, looked = self.attention(prepared, memory[0])
            lstm_input = torch.cat([lstm_input, mix], dim=1)
        whiteboard, notebook = self.lstm(lstm_input, memory)
        return self.word_scores(self.dropout(whiteboard)), (whiteboard, notebook), looked

    def forward(self, grids, captions):
        # Learning: the correct previous word goes in at every step (teacher forcing).
        memory = self.start_memory(grids)
        prepared = self.prepare_regions(grids)
        all_scores = []
        for position in range(captions.size(1) - 1):  # Nothing comes after the last word.
            scores, memory, _ = self.step(captions[:, position], memory, prepared)
            all_scores.append(scores)
        return torch.stack(all_scores, dim=1)  # (batch, words, word_count)

    @torch.no_grad()
    def write(self, grids, max_words=40, return_looks=False):
        # Writing alone: its own last word goes in at every step.
        memory = self.start_memory(grids)
        prepared = self.prepare_regions(grids)
        words = torch.full((grids.size(0),), START, device=grids.device)
        finished = torch.zeros(grids.size(0), dtype=torch.bool, device=grids.device)
        written = []
        looks = []
        for _ in range(max_words):
            scores, memory, looked = self.step(words, memory, prepared)
            scores[:, [PADDING, START, UNKNOWN]] = float("-inf")  # Never write these.
            words = scores.argmax(dim=1)  # Pick the highest score.
            written.append(words)
            looks.append(looked)
            finished |= words == END
            if finished.all():
                break
        written = torch.stack(written, dim=1)  # WordList.decode stops at each END.
        if return_looks:
            return written, torch.stack(looks, dim=1)  # (batch, words, 81). Needs attention.
        return written

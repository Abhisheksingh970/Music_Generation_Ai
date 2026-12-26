"""LSTM with three output heads (pitch, duration, step) and genre conditioning."""
import torch
from torch import nn

import config


class MusicLSTM(nn.Module):
    def __init__(self, sizes: dict, n_genres: int):
        super().__init__()
        self.embed = nn.ModuleDict(
            {k: nn.Embedding(sizes[k], config.EMBED[k]) for k in ("pitch", "dur", "step")})
        self.genre = nn.Embedding(n_genres, config.EMBED["genre"])
        self.lstm = nn.LSTM(sum(config.EMBED.values()), config.HIDDEN, config.LAYERS,
                            batch_first=True, dropout=config.DROPOUT)
        self.drop = nn.Dropout(config.DROPOUT)
        self.heads = nn.ModuleDict(
            {k: nn.Linear(config.HIDDEN, sizes[k]) for k in ("pitch", "dur", "step")})

    def forward(self, x, genre, state=None):
        """x: (batch, time, 3) token ids; genre: (batch,) genre ids."""
        parts = [self.embed[k](x[..., i]) for i, k in enumerate(("pitch", "dur", "step"))]
        parts.append(self.genre(genre)[:, None, :].expand(-1, x.size(1), -1))
        out, state = self.lstm(torch.cat(parts, dim=-1), state)
        out = self.drop(out)
        return [self.heads[k](out) for k in ("pitch", "dur", "step")], state

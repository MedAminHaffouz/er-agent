"""Recurrent risk models over vitals sequences (Block 3, DL half — owner: Amin)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class SeqRiskNet(nn.Module):
    """GRU or LSTM encoder over [B, T, F] (variable length) -> logits over the 4 risk classes.

    The last hidden state summarises the trajectory; we also concatenate the last observed step so the
    classifier sees both the current state and the trend representation.
    """

    def __init__(self, n_features: int = 5, hidden: int = 64, layers: int = 1, n_classes: int = 4,
                 cell: str = "gru", dropout: float = 0.1):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.cell = cell
        self.rnn = rnn(n_features, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden + n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.cell == "lstm":
            h = h[0]
        last = x[torch.arange(x.size(0)), lengths - 1]
        return self.head(torch.cat([h[-1], last], dim=1))

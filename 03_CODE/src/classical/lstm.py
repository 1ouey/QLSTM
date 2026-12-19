"""Small classical LSTM baseline on the same reduced input as the QLSTM."""
import torch
from torch import nn


class SmallLSTM(nn.Module):
    """Single-layer LSTM; classifies from the last hidden state. Input (B,T,F)."""

    def __init__(self, input_size=4, hidden_size=8, num_classes=6):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])

"""Plain (Elman) RNN, the classical twin of the QRNN: no gates, h_t = tanh(W x_t + U h_{t-1} + b), then a linear head."""
from torch import nn


class SmallRNN(nn.Module):
    """Single-layer tanh RNN; classifies from the last hidden state. Input (B,T,F)."""

    def __init__(self, input_size=4, hidden_size=3, num_classes=6):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])

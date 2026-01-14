import torch
from torch import nn
import torch.nn.functional as F


class LSTMEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        proj_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.bidirectional = True

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2
        pooled_dim = lstm_out_dim * 3

        self.proj = nn.Sequential(
            nn.Linear(pooled_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)

        last = out[:, -1, :]
        mean = out.mean(dim=1)
        maxp = out.max(dim=1).values

        h = torch.cat([last, mean, maxp], dim=-1)

        z = self.proj(h)
        return F.normalize(z, dim=-1)

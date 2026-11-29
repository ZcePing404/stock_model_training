import config

import torch
from torch import nn


class MixerBlock(nn.Module):
    # Mix information across time and stocks after channel projection.

    def __init__(self, n_stocks, seq_len, hidden_dim, dropout):
        super().__init__()

        self.time_norm = nn.LayerNorm(seq_len)
        self.time_mixer = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_len),
        )

        self.stock_norm = nn.LayerNorm(n_stocks)
        self.stock_mixer = nn.Sequential(
            nn.Linear(n_stocks, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_stocks),
        )

    def forward(self, x):
        # Time mixing: B, S, T, H -> B, S, H, T
        z = x.permute(0, 1, 3, 2)
        z = z + self.time_mixer(self.time_norm(z))
        x = z.permute(0, 1, 3, 2)

        # Stock mixing: B, S, T, H -> B, T, H, S
        z = x.permute(0, 2, 3, 1)
        z = z + self.stock_mixer(self.stock_norm(z))
        x = z.permute(0, 3, 1, 2)

        return x


class StockMixerRegressor(nn.Module):
    """StockMixer-style synchronized multi-stock model, for either target."""

    def __init__(
        self,
        n_stocks=len(config.TICKERS),
        seq_len=20,
        n_channels=6,
        n_static=8,
        hidden_dim=64,
        n_blocks=2,
        dropout=0.1,
    ):
        super().__init__()

        # Indicator/channel mixing begins with the feature projection.
        self.input_projection = nn.Linear(
            n_channels,
            hidden_dim,
        )

        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    n_stocks=n_stocks,
                    seq_len=seq_len,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(n_blocks)
            ]
        )

        self.sequence_norm = nn.LayerNorm(hidden_dim)
        self.static_projection = nn.Sequential(
            nn.Linear(n_static, hidden_dim),
            nn.GELU(),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequence, static):
        x = self.input_projection(sequence)

        for block in self.blocks:
            x = x + block(x)

        sequence_representation = self.sequence_norm(
            x.mean(dim=2)
        )
        static_representation = self.static_projection(static)

        combined = torch.cat(
            [sequence_representation, static_representation],
            dim=-1,
        )
        return self.regression_head(combined).squeeze(-1)


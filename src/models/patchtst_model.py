import config

import torch
from torch import nn


class PatchTSTRegressor(nn.Module):
    # PatchTST-style network; its output is a logit or return, depending on task.

    def __init__(
        self,
        seq_len=20,
        n_channels=6,
        n_static=8,
        n_stocks=len(config.TICKERS),
        patch_len=5,
        stride=2,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff_dim=128,
        dropout=0.1,
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if patch_len > seq_len:
            raise ValueError(
                "patch_len cannot be greater than seq_len."
            )

        self.patch_len = patch_len
        self.stride = stride
        self.n_channels = n_channels
        self.n_patches = 1 + (
            (seq_len - patch_len) // stride
        )

        self.patch_projection = nn.Linear(
            patch_len * n_channels,
            d_model,
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        nn.init.normal_(
            self.position_embedding,
            mean=0.0,
            std=0.02,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )
        self.output_norm = nn.LayerNorm(d_model)

        self.regression_head = nn.Sequential(
            nn.Linear(
                d_model + n_static + n_stocks,
                64,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, sequence, static, stock_one_hot):
        patches = sequence.unfold(
            dimension=1,
            size=self.patch_len,
            step=self.stride,
        )
        patches = patches.permute(0, 1, 3, 2)
        patches = patches.contiguous().view(
            sequence.size(0),
            -1,
            self.patch_len * self.n_channels,
        )
        patches = patches[:, : self.n_patches]

        encoded = self.patch_projection(patches)
        encoded = encoded + self.position_embedding
        encoded = self.encoder(encoded)
        encoded = self.output_norm(
            encoded.mean(dim=1)
        )

        combined = torch.cat(
            [encoded, static, stock_one_hot],
            dim=1,
        )
        return self.regression_head(combined).squeeze(-1)


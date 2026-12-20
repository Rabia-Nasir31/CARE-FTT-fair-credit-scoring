"""Neural baselines that share the (x_num, x_cat) -> logit interface."""
from __future__ import annotations

import torch
import torch.nn as nn


class _Embed(nn.Module):
    def __init__(self, n_num, cards, d_emb=8):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, min(d_emb, c + 1)) for c in cards])
        self.out_dim = n_num + sum(min(d_emb, c + 1) for c in cards)

    def forward(self, x_num, x_cat=None, x_cat_soft=None):
        parts = [x_num]
        for j, e in enumerate(self.embs):
            parts.append(x_cat_soft[j] @ e.weight if x_cat_soft is not None else e(x_cat[:, j]))
        return torch.cat(parts, 1)


class MLP(nn.Module):
    """Plain MLP with categorical embeddings."""

    def __init__(self, n_num, cards, d=256, n_layers=3, dropout=0.1):
        super().__init__()
        self.embed = _Embed(n_num, cards)
        layers, d_in = [], self.embed.out_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(dropout)]
            d_in = d
        self.net = nn.Sequential(*layers, nn.Linear(d_in, 1))

    def forward(self, x_num, x_cat=None, x_cat_soft=None):
        return self.net(self.embed(x_num, x_cat, x_cat_soft)).squeeze(-1)


class ResNet(nn.Module):
    """Tabular ResNet (Gorishniy et al., 2021)."""

    def __init__(self, n_num, cards, d=192, n_blocks=3, hidden_mult=2, dropout=0.15):
        super().__init__()
        self.embed = _Embed(n_num, cards)
        self.inp = nn.Linear(self.embed.out_dim, d)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, d * hidden_mult), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(d * hidden_mult, d), nn.Dropout(dropout))
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x_num, x_cat=None, x_cat_soft=None):
        x = self.inp(self.embed(x_num, x_cat, x_cat_soft))
        for b in self.blocks:
            x = x + b(x)
        return self.head(x).squeeze(-1)


class TabMWrapper(nn.Module):
    """TabM (Gorishniy et al., ICLR 2025): a parameter-efficient ensemble of k MLPs.

    Returns logits of shape (B, k); the trainer averages the k probabilities.
    """

    ensemble = True

    def __init__(self, n_num, cards, k=32, d_block=256, n_blocks=3, dropout=0.1):
        super().__init__()
        import tabm
        self.model = tabm.TabM.make(n_num_features=n_num, cat_cardinalities=list(cards), d_out=1,
                                    k=k, d_block=d_block, n_blocks=n_blocks, dropout=dropout)

    def forward(self, x_num, x_cat=None, x_cat_soft=None):
        return self.model(x_num, x_cat).squeeze(-1)

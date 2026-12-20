"""FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data").

Every feature becomes a d-dimensional token; a [CLS] token is appended and a stack of
pre-norm Transformer blocks mixes the tokens. The prediction is read from [CLS].

Two additions needed by this project:

* ``x_cat_soft`` - categorical features can be passed as *probability vectors*
  instead of integer codes. The token is then the probability-weighted average of
  the category embeddings. This makes the model differentiable w.r.t. categorical
  inputs, which the counterfactual generator uses.
* ``return_attention`` - the [CLS]->feature attention of every layer is returned,
  which gives a cheap, model-native feature-importance signal for auditing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: list[int], d: int):
        super().__init__()
        self.n_num = n_num
        self.cards = list(cat_cardinalities)
        self.num_weight = nn.Parameter(torch.empty(n_num, d))
        self.num_bias = nn.Parameter(torch.empty(n_num, d))
        self.cat_emb = nn.ModuleList([nn.Embedding(c, d) for c in self.cards])
        self.cat_bias = nn.Parameter(torch.empty(len(self.cards), d))
        for p in (self.num_weight, self.num_bias, self.cat_bias):
            nn.init.uniform_(p, -1 / math.sqrt(d), 1 / math.sqrt(d))
        for e in self.cat_emb:
            nn.init.uniform_(e.weight, -1 / math.sqrt(d), 1 / math.sqrt(d))

    def forward(self, x_num, x_cat=None, x_cat_soft=None):
        tokens = [x_num.unsqueeze(-1) * self.num_weight + self.num_bias]
        if self.cards:
            if x_cat_soft is not None:
                cat_tok = [p @ e.weight for p, e in zip(x_cat_soft, self.cat_emb)]
            else:
                cat_tok = [e(x_cat[:, j]) for j, e in enumerate(self.cat_emb)]
            tokens.append(torch.stack(cat_tok, 1) + self.cat_bias)
        return torch.cat(tokens, 1)


class ReGLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return a * F.relu(b)


class Block(nn.Module):
    def __init__(self, d, n_heads, ffn_mult, attn_drop, ffn_drop, res_drop, first):
        super().__init__()
        self.norm1 = nn.Identity() if first else nn.LayerNorm(d)  # FT-T: no norm before 1st attention
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        h = int(d * ffn_mult)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * h), ReGLU(), nn.Dropout(ffn_drop), nn.Linear(h, d))
        self.drop = nn.Dropout(res_drop)

    def forward(self, x, need_weights=False):
        h = self.norm1(x)
        h, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop(h)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, w


class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d=96, n_layers=3, n_heads=8, ffn_mult=4 / 3,
                 attn_drop=0.2, ffn_drop=0.1, res_drop=0.0):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num, cat_cardinalities, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        nn.init.uniform_(self.cls, -1 / math.sqrt(d), 1 / math.sqrt(d))
        self.blocks = nn.ModuleList([
            Block(d, n_heads, ffn_mult, attn_drop, ffn_drop, res_drop, first=(i == 0))
            for i in range(n_layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x_num, x_cat=None, x_cat_soft=None, return_attention=False):
        x = self.tokenizer(x_num, x_cat, x_cat_soft)
        x = torch.cat([x, self.cls.expand(len(x), -1, -1)], 1)  # [CLS] is the last token
        attn = []
        for blk in self.blocks:
            x, w = blk(x, need_weights=return_attention)
            if return_attention:
                attn.append(w[:, -1, :-1])  # attention from CLS to each feature
        logit = self.head(x[:, -1]).squeeze(-1)
        if return_attention:
            return logit, torch.stack(attn, 1)  # (B, layers, n_features)
        return logit

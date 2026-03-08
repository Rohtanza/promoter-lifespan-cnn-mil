"""
model.py — CNN-based MIL architecture for promoter-level lifespan prediction.

Architecture:
    PromEncoder:   2-layer 1D CNN → AdaptiveAvgPool → Linear projection
    AttnPooling:   Gated attention mechanism (Ilse et al., 2018 variant)
    MILRegressor:  Combines mean-pool and attention-pool heads for regression
"""
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG


class PromEncoder(nn.Module):
    """
    Two-layer 1D CNN encoder for 4-channel one-hot DNA sequences.

    Input:  [batch, 4, 1000]
    Output: [batch, emb_dim]
    """

    def __init__(self, filters=CFG["conv_filters"], k=CFG["conv_kernel"], emb=128):
        super().__init__()
        self.conv1 = nn.Conv1d(4, filters, k, padding=k // 2)
        self.conv2 = nn.Conv1d(filters, filters, k, padding=k // 2)
        self.bn1 = nn.BatchNorm1d(filters)
        self.bn2 = nn.BatchNorm1d(filters)
        self.pool = nn.AdaptiveAvgPool1d(64)
        self.proj = nn.Linear(filters * 64, emb)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.pool(x).flatten(1)
        return self.proj(x)


class AttnPooling(nn.Module):
    """
    Gated attention pooling over instance embeddings.

    Input:  H of shape [n_instances, emb_dim]
    Output: (z, attention_weights) where z is [emb_dim]
    """

    def __init__(self, dim, atten_dim=CFG["atten_dim"]):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, atten_dim),
            nn.Tanh(),
            nn.Linear(atten_dim, 1),
        )

    def forward(self, H):
        a = torch.softmax(self.score(H).squeeze(-1), dim=0)
        z = (a.unsqueeze(-1) * H).sum(0)
        return z, a


class MILRegressor(nn.Module):
    """
    Multiple Instance Learning regressor.

    Combines mean-pooling and attention-pooling heads.
    Each head produces an independent prediction; the final prediction
    is their average (0.5 * mean_pred + 0.5 * attn_pred).

    Input:  bag of shape [n_instances, 4, 1000]
    Output: (mean_pred, attn_pred, attention_weights)
    """

    def __init__(self, enc_dim=128):
        super().__init__()
        self.enc = PromEncoder(emb=enc_dim)
        self.mean_head = nn.Linear(enc_dim, 1)
        self.attn = AttnPooling(enc_dim)
        self.attn_head = nn.Linear(enc_dim, 1)

    def forward(self, bag):
        H = self.enc(bag)                           # [n, emb_dim]
        mean_pred = self.mean_head(H.mean(0)).squeeze()
        z, weights = self.attn(H)
        attn_pred = self.attn_head(z).squeeze()
        return mean_pred, attn_pred, weights

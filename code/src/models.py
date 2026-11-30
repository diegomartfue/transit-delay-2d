"""Models. Both networks see exactly the same numbers; only the arrangement differs.

- LSTM: the P x K grid flattened into one chronological 1D sequence (trip by trip).
- CNN : the same P x K grid kept as a 2D image (trips x stops).
Both add the same 'extra' features (time of day, route position) before the output head.
Sizes are chosen so parameter counts are roughly equal (~75k).
"""
import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, P, K, H, n_extra=3, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_extra, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, grid, extra):
        seq = grid.reshape(grid.shape[0], -1, 1)        # (B, P*K, 1)
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], extra], dim=1))


class LSTMStopsModel(nn.Module):
    """Ablation: same P x K grid, read by an LSTM stop by stop, with the P trips as features
    at each step. It has the 2D information but no convolution. If this matches the CNN,
    the 2D arrangement (not the CNN architecture) is what matters, and vice versa."""

    def __init__(self, P, K, H, n_extra=3, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(P, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_extra, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, grid, extra):
        seq = grid.transpose(1, 2)                       # (B, K stops, P trips)
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], extra], dim=1))


def fit_linear(grid, extra, y, grid_val, extra_val, y_val, alphas=(0.1, 1, 10, 100, 1000)):
    """Ridge (regularized linear) regression baseline; alpha picked on validation MSE."""
    import numpy as np

    def feats(g, e):
        return np.hstack([g.reshape(len(g), -1), e, np.ones((len(g), 1), np.float32)])

    X, Xv = feats(grid, extra), feats(grid_val, extra_val)
    best = None
    for a in alphas:
        W = np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y)
        mse = float(((Xv @ W - y_val) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, a, W)
    mse, a, W = best
    return (lambda g, e: feats(g, e) @ W), a, mse


class CNNModel(nn.Module):
    def __init__(self, P, K, H, n_extra=3, ch=24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, ch, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(ch * P * K + n_extra, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, grid, extra):
        z = self.conv(grid.unsqueeze(1)).flatten(1)     # (B, ch*P*K)
        return self.head(torch.cat([z, extra], dim=1))


def n_params(m):
    return sum(p.numel() for p in m.parameters())

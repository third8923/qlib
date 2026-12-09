"""Market-Guided Temporal Transformer with Diversified Experts (MGT-DEE).

A compact, Qlib-native implementation inspired by:
- MASTER (AAAI 2024): market-guided feature selection + cross-time/cross-stock
  correlation modelling.
- DEE / ICAIF 2026: diversification should happen at the *error* level; a small
  set of heterogeneous experts with IC-protected weighting beats piling capacity
  into one homogeneous network.
- iTransformer / PatchTST: explicit temporal tokenisation and lightweight
  attention instead of flattening the whole history.

The model consumes a ``TSDatasetH`` batch of shape ``(N, step_len, d_feat+1)``:
the last column of the last timestamp is the label, matching Qlib's TS models.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from qlib.data.dataset.handler import DataHandlerLP
from qlib.log import get_module_logger
from qlib.model.base import Model
from qlib.model.utils import ConcatDataset
from qlib.utils import get_or_create_path


class MarketGuidedBlock(nn.Module):
    """Market-state conditioned feature gate + temporal attention."""

    def __init__(self, d_feat: int, hidden_size: int, nhead: int, num_layers: int,
                 dropout: float, step_len: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_feat * 2, d_feat),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(d_feat, hidden_size)
        self.pos = nn.Parameter(torch.randn(1, step_len, hidden_size) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F). Cross-sectional market state at each timestamp.
        market = x.mean(dim=0, keepdim=True).expand_as(x)
        gated = x * self.gate(torch.cat([x, market], dim=-1))
        h = self.proj(gated) + self.pos
        h = self.encoder(h)
        return 0.5 * (h[:, -1, :] + h.mean(dim=1))


class MGTDEENet(nn.Module):
    """Linear + MLP + market-guided Transformer, error-diversified by softmax weights."""

    def __init__(self, d_feat: int, step_len: int, hidden_size: int = 64,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        flat_dim = step_len * d_feat
        self.linear_expert = nn.Linear(flat_dim, 1)
        self.mlp_expert = nn.Sequential(
            nn.Linear(flat_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )
        self.temporal = MarketGuidedBlock(
            d_feat, hidden_size, nhead, num_layers, dropout, step_len
        )
        self.temporal_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )
        # Learnable mixing weights; initialised to favour the temporal expert.
        self.expert_logits = nn.Parameter(torch.tensor([0.0, 0.0, 1.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.size(0), -1)
        pred_linear = self.linear_expert(flat).squeeze(-1)
        pred_mlp = self.mlp_expert(flat).squeeze(-1)
        pred_temporal = self.temporal_head(self.temporal(x)).squeeze(-1)
        w = torch.softmax(self.expert_logits, dim=0)
        return w[0] * pred_linear + w[1] * pred_mlp + w[2] * pred_temporal

    def weights(self) -> list[float]:
        with torch.no_grad():
            return torch.softmax(self.expert_logits, dim=0).cpu().tolist()


class MGTDEEModel(Model):
    """Qlib ``Model`` adapter for MGT-DEE."""

    def __init__(
        self,
        d_feat: int = 20,
        step_len: int = 20,
        hidden_size: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        n_epochs: int = 60,
        lr: float = 0.001,
        batch_size: int = 2048,
        early_stop: int = 10,
        loss: str = "mse",
        optimizer: str = "adam",
        long_bias: float = 0.5,
        n_jobs: int = 0,
        GPU: int = 0,
        seed: int | None = 42,
        **kwargs: Any,
    ):
        self.logger = get_module_logger("MGT-DEE")
        self.d_feat = int(d_feat)
        self.step_len = int(step_len)
        self.hidden_size = int(hidden_size)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.n_epochs = int(n_epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.early_stop = int(early_stop)
        self.loss = loss
        self.long_bias = float(long_bias)
        self.n_jobs = int(n_jobs)
        self.seed = seed
        self.device = torch.device(
            f"cuda:{GPU}" if torch.cuda.is_available() and GPU >= 0 else "cpu"
        )

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.net = MGTDEENet(
            d_feat=self.d_feat,
            step_len=self.step_len,
            hidden_size=self.hidden_size,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)
        if optimizer.lower() == "adam":
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        elif optimizer.lower() == "gd":
            self.optimizer = optim.SGD(self.net.parameters(), lr=self.lr)
        else:
            raise NotImplementedError(f"optimizer {optimizer} is not supported")

        self.fitted = False
        self.logger.info(
            "MGT-DEE | device=%s | params=%d | experts=linear+mlp+market-transformer",
            self.device,
            sum(p.numel() for p in self.net.parameters()),
        )

    @property
    def use_gpu(self) -> bool:
        return self.device.type == "cuda"

    def loss_fn(self, pred: torch.Tensor, label: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        mask = torch.isfinite(label)
        if mask.sum() == 0:
            return torch.zeros((), device=pred.device, requires_grad=True)
        w = weight if weight is not None else torch.ones_like(label)
        if self.long_bias > 0 and mask.sum() > 1:
            center = torch.nanmean(label[mask])
            w = w * (1.0 + self.long_bias * (label > center).float())
        return ((pred[mask] - label[mask]) ** 2 * w[mask]).mean()

    def train_epoch(self, loader: DataLoader) -> float:
        self.net.train()
        total = 0.0
        for data, weight in loader:
            x = data[:, :, 0:-1].float().to(self.device)
            y = data[:, -1, -1].float().to(self.device)
            pred = self.net(x)
            loss = self.loss_fn(pred, y, weight.float().to(self.device))
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
            self.optimizer.step()
            total += loss.item()
        return total / max(1, len(loader))

    def test_epoch(self, loader: DataLoader) -> float:
        self.net.eval()
        losses = []
        with torch.no_grad():
            for data, weight in loader:
                x = data[:, :, 0:-1].float().to(self.device)
                y = data[:, -1, -1].float().to(self.device)
                pred = self.net(x)
                losses.append(self.loss_fn(pred, y, weight.float().to(self.device)).item())
        return float(np.mean(losses)) if losses else 0.0

    @staticmethod
    def _make_loader(dataset, weights, batch_size: int, shuffle: bool, n_jobs: int) -> DataLoader:
        return DataLoader(
            ConcatDataset(dataset, weights),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=n_jobs,
            drop_last=shuffle,
        )

    def fit(self, dataset, evals_result: dict | None = None, save_path: str | None = None,
            reweighter=None) -> None:
        evals_result = evals_result if evals_result is not None else {}
        dl_train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        dl_valid = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        if dl_train.empty or dl_valid.empty:
            raise ValueError("Empty data from MGT-DEE dataset")
        dl_train.config(fillna_type="ffill+bfill")
        dl_valid.config(fillna_type="ffill+bfill")

        if reweighter is None:
            w_train = np.ones(len(dl_train))
            w_valid = np.ones(len(dl_valid))
        else:
            w_train = reweighter.reweight(dl_train)
            w_valid = reweighter.reweight(dl_valid)

        train_loader = self._make_loader(dl_train, w_train, self.batch_size, True, self.n_jobs)
        valid_loader = self._make_loader(dl_valid, w_valid, self.batch_size, False, self.n_jobs)
        save_path = get_or_create_path(save_path)

        evals_result["train"] = []
        evals_result["valid"] = []
        best_score = -np.inf
        best_param = None
        stop = 0

        for epoch in range(self.n_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.test_epoch(valid_loader)
            score = -val_loss
            evals_result["train"].append(-train_loss)
            evals_result["valid"].append(score)
            self.logger.info("epoch=%d train_loss=%.6f valid_loss=%.6f", epoch, train_loss, val_loss)
            if score > best_score:
                best_score = score
                stop = 0
                best_param = copy.deepcopy(self.net.state_dict())
            else:
                stop += 1
                if stop >= self.early_stop:
                    self.logger.info("early stop at epoch=%d", epoch)
                    break

        if best_param is not None:
            self.net.load_state_dict(best_param)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_param or self.net.state_dict(), save_path)
        self.logger.info("best score=%.6f, expert weights=%s", best_score, self.net.weights())
        self.fitted = True
        if self.use_gpu:
            torch.cuda.empty_cache()

    def predict(self, dataset, segment: str = "test") -> pd.Series:
        if not self.fitted:
            raise ValueError("model is not fitted yet")
        dl_test = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
        if dl_test.empty:
            return pd.Series(dtype=float)
        dl_test.config(fillna_type="ffill+bfill")
        loader = DataLoader(dl_test, batch_size=self.batch_size, num_workers=self.n_jobs)
        self.net.eval()
        preds = []
        with torch.no_grad():
            for data in loader:
                x = data[:, :, 0:-1].float().to(self.device)
                preds.append(self.net(x).detach().cpu().numpy())
        return pd.Series(np.concatenate(preds), index=dl_test.get_index())

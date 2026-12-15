"""Finite, zero-state windows for the phase-6 behaviour cloning comparison."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import FEATURES, OUTPUTS, normalized
from .pid_controller import LIMIT, HZ

ROOT = Path("results/phase6")
WEIGHTS = Path("checkpoints/phase6")
LENGTHS = (5, 10, 25)
DEFAULT = WEIGHTS/"LSTM-5_20261214/best.pt"
CONTRACT = dict(features=FEATURES, outputs=OUTPUTS, hz=HZ, limit=LIMIT, label="u",
                order="oldest_first", state="zero_each_window", normalization="per_position")


class WindowLSTM(nn.Module):
    def __init__(self, history_len, input_size=9, hidden_size=32, num_layers=1):
        super().__init__()
        self.length = history_len
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=False)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.length, 9):
            raise ValueError("Expected B x H x 9")
        # No hx argument: PyTorch initializes both h0 and c0 to zero on every call.
        _, (h, _) = self.rnn(x)
        return self.head(h[-1])


class LSTMPredictor:
    """Accept a complete flattened window from History, or a batch of sequences."""
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        if (self.config["contract"] != CONTRACT or self.config["sampling"]["stride"] != 1
                or self.config["sampling"]["padding"] != "first"):
            raise ValueError("Incompatible LSTM contract")
        self.model = WindowLSTM(**self.config["model"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval().requires_grad_(False)
        self.stats = self.config["normalization"]
        self.width = self.model.length*9
        self.affine = {k: {name: np.asarray(v) for name,v in stats.items()}
                       for k,stats in self.stats.items()}

    @torch.inference_mode()
    def raw(self,x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim in (2,3) and x.shape[-2:]==(self.model.length,9):
            x = x.reshape(*x.shape[:-2],self.width)
        if x.ndim not in (1,2) or x.shape[-1]!=self.width or not np.isfinite(x).all():
            raise ValueError("Expected a finite complete window or batch")
        z = normalized(x,self.affine["x"]).reshape(-1,self.model.length,9)
        a = torch.cat([self.model(v) for v in z.split(1024)]).numpy() if len(z)>1024 else self.model(z).numpy()
        u = a*self.affine["u"]["std"] + self.affine["u"]["mean"]
        if not np.isfinite(u).all():
            raise FloatingPointError("Non-finite LSTM output")
        return u[0] if x.ndim==1 else u

    def predict(self,x):
        return np.clip(self.raw(x),-LIMIT,LIMIT)

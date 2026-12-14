"""CPU behaviour cloning. Input frames are ordered from oldest to newest."""
import numpy as np
import torch
from torch import nn

from .pid_controller import HZ, LIMIT

FEATURES = ["roll_rad", "pitch_rad", "yaw_rad", "world_wx_rad_s", "world_wy_rad_s",
            "world_wz_rad_s", "target_roll_rad", "target_pitch_rad", "target_yaw_rad"]
OUTPUTS = ["roll_delta_pwm", "pitch_delta_pwm", "yaw_delta_pwm"]
CONTRACT = dict(features=FEATURES, outputs=OUTPUTS, label="u", limit=LIMIT, hz=HZ,
                history="oldest_first_complete_only", activation="ReLU", output="linear")


class MLP(nn.Module):
    def __init__(self, history_len=1, hidden=(64, 64)):
        super().__init__()
        if history_len < 1:
            raise ValueError("Expected positive history_len")
        self.net = nn.Sequential(nn.Linear(9 * history_len, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                                 nn.Linear(hidden[1], 3))

    def forward(self, x):
        return self.net(x)


def normalized(a, stats):
    return torch.tensor((a - stats["mean"]) / stats["std"], dtype=torch.float32)


class Predictor:
    """predict accepts (9*h,) or (batch, 9*h) and returns bounded PWM increments."""
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        if self.config["contract"] != CONTRACT:
            raise ValueError("Incompatible control contract")
        self.stats = self.config["normalization"]
        self.width = 9 * self.config["model"]["history_len"]
        self.model = MLP(**self.config["model"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def raw(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim not in (1, 2) or x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError(f"Expected finite inputs with {self.width} columns")
        z = self.model(normalized(x, self.stats["x"])).numpy()
        u = z * self.stats["u"]["std"] + self.stats["u"]["mean"]
        if not np.isfinite(u).all():
            raise FloatingPointError("Non-finite prediction")
        return u

    def predict(self, x):
        return np.clip(self.raw(x), -LIMIT, LIMIT)

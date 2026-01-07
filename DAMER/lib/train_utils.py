import random
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class MetricsTracker:
    history: Dict[str, list] = field(default_factory=dict)

    def update(self, **kwargs: float) -> None:
        for k, v in kwargs.items():
            self.history.setdefault(k, []).append(float(v))

    def summary(self) -> Dict[str, float]:
        return {k: float(np.mean(v)) for k, v in self.history.items()}


class GradientScaler:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.enabled)

    def autocast(self):
        return torch.cuda.amp.autocast(enabled=self.enabled)

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return self.scaler.scale(loss) if self.enabled else loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        if self.enabled:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.enabled:
            self.scaler.step(optimizer)
        else:
            optimizer.step()

    def update(self) -> None:
        if self.enabled:
            self.scaler.update()


def compute_dynamic_tradeoff(
    global_gap: torch.Tensor,
    local_gap: torch.Tensor,
    momentum: float = 0.9,
) -> float:
    ratio = (local_gap + 1e-6) / (global_gap + 1e-6)
    value = torch.tanh(ratio).item()
    return float(momentum * value + (1 - momentum) * 0.5)


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """
    Jensen-Shannon divergence between distributions p and q, per sample.
    """
    p = p.clamp(min=1e-8)
    q = q.clamp(min=1e-8)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=1)
    kl_qm = (q * (q / m).log()).sum(dim=1)
    return 0.5 * (kl_pm + kl_qm)


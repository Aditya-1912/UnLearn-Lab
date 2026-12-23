from dataclasses import dataclass
import numpy as np
import torch.nn.functional as F


@dataclass
class Job:
    method: str
    seed: int
    request: str
    retain: np.ndarray
    forget: np.ndarray
    recipe: dict
    start: dict | None = None


@dataclass
class Output:
    state: dict
    stats: dict
    provenance: dict


def objective(method, net, x, y, origin=None, penalty=0.0):
    ce = F.cross_entropy(net(x), y)
    if method == "ascent":
        distance = sum((p - origin[k]).square().sum() for k, p in net.named_parameters())
        return -ce + penalty * distance
    if method not in {"original", "retrain", "finetune", "sisa"}:
        raise ValueError(method)
    return ce

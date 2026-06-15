import torch
from typing import Optional


def expand_t_like_x(t, x):
    """Reshape time vector t to be broadcastable with x."""
    dims = [1] * (len(x.size()) - 1)
    t = t.view(t.size(0), *dims)
    return t


def should_log(t: Optional[torch.Tensor], log_frequency: int) -> bool:
    if t is None:
        return True
    t_value = t.unique().item()
    if isinstance(t_value, int) or abs(t_value - round(t_value)) < 1e-6:
        return int(round(t_value)) % log_frequency == 0
    log_points = 1.0 / log_frequency
    return any(
        abs(t_value - (i * log_points)) < 0.01 * log_points
        for i in range(log_frequency)
    )

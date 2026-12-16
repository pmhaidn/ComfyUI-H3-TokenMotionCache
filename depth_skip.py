"""Phase 2: Selective Partial-Depth Skip & Dynamic Keep-Ratio Decay for Turbo LoRA.

On RTX 5060 Ti 16GB (and consumer GPUs), skipping the inner middle blocks
(e.g. blocks[6..43] out of 50) on 1-2 low-motion middle steps cuts ~75% of GPU
compute AND skips weight prefetch for those 38 blocks, pushing Turbo LoRA
speedup well past the token-pruning ceiling.

To stay phase-accurate on 8-step schedules without running the skipped blocks,
we compute a live step-to-step scale factor `alpha` by comparing the newly
computed prefix residual (blocks[0..skip_start-1]) against the previous step's
prefix residual on a 512-token subsample.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


@torch.no_grad()
def fit_prefix_velocity_scale(
    cur_prefix_res: Tensor,
    prev_prefix_res: Tensor,
    *,
    max_samples: int = 512,
    bounds: Tuple[float, float] = (0.70, 1.35),
    ridge: float = 0.05,
) -> float:
    """Fit scalar alpha minimizing ||alpha * prev_prefix_res - cur_prefix_res||^2."""
    n = cur_prefix_res.shape[0]
    if n < 8 or prev_prefix_res.shape != cur_prefix_res.shape:
        return 1.0

    stride = max(1, n // max_samples)
    p = prev_prefix_res[::stride].float()
    c = cur_prefix_res[::stride].float()

    dots = torch.stack([(p * p).sum(), (p * c).sum()]).tolist()
    pp, pc = float(dots[0]), float(dots[1])
    if pp <= 1e-12:
        return 1.0

    # Ridge-regularized toward 1.0
    shift = ridge * pp + 1e-12
    alpha = (pc + shift) / (pp + shift)
    lo, hi = bounds
    return float(min(hi, max(lo, alpha)))


@torch.no_grad()
def compute_per_token_skip_gate(
    cur_prefix_res: Tensor,
    prev_prefix_res: Tensor,
    base_alpha: float,
    min_gate: float = 0.0,
) -> Tensor:
    """Compute per-token gate [L_vid, 1] in [min_gate, base_alpha] using cosine similarity.

    Tokens where motion changed direction sharply (moving limbs/hands) have low
    cosine similarity between cur and prev prefix residuals -> dampened toward 0
    to prevent double-exposure ghosting from stale spatial positions.
    """
    if cur_prefix_res.shape != prev_prefix_res.shape or cur_prefix_res.shape[0] == 0:
        return torch.full((cur_prefix_res.shape[0], 1), base_alpha, device=cur_prefix_res.device, dtype=cur_prefix_res.dtype)
    c = cur_prefix_res.float()
    p = prev_prefix_res.float()
    cos = torch.nn.functional.cosine_similarity(c, p, dim=-1).clamp(min=0.0, max=1.0)
    # Sharpen: cos < 0.5 drops quickly toward min_gate; static/aligned tokens stay near base_alpha
    gate = (cos * cos) * base_alpha
    if min_gate > 0.0:
        gate = gate.clamp(min=min_gate)
    return gate.unsqueeze(-1).to(cur_prefix_res.dtype)


def compute_decayed_keep_ratio(
    base_keep: float,
    step_idx: int,
    warmup_steps: int,
    decay_per_step: float,
    min_keep: float = 0.35,
) -> float:
    """Linearly decay keep_ratio after warmup_steps, floored at min_keep."""
    if decay_per_step <= 0.0 or step_idx <= warmup_steps:
        return base_keep
    steps_past = step_idx - warmup_steps
    decayed = base_keep - steps_past * decay_per_step
    floor = max(min_keep, base_keep - 0.15)
    return float(max(floor, min(1.0, decayed)))

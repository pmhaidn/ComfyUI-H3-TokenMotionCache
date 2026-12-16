"""LiteCa-inspired 2-Band Residual Cache & Test-Time Correction (TTC) for MiniMax H3.

Instead of copying raw prev_res_vid (zero-order reuse) onto pruned/merged tokens,
this module splits the middle DiT blocks into 2 depth bands (early-mid & late-mid)
and fits optimal per-step weights (w0, w1) via Box-Constrained Ridge Regression (TTC)
on a 256-512 token sample of the live active/anchor tokens computed at the current step.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


class LiteCaResidualCache:
    """Stores 2-band residuals (bank0, bank1) and performs live anchor TTC fitting."""

    def __init__(
        self,
        ridge: float = 0.05,
        bounds: Tuple[float, float] = (0.0, 2.5),
        max_ttc_samples: int = 512,
    ):
        self.ridge = float(ridge)
        self.bounds = bounds
        self.max_ttc_samples = int(max_ttc_samples)

    @torch.no_grad()
    def fit_ttc_weights(
        self,
        bank0: Tensor,
        bank1: Tensor,
        active_idx: Tensor,
        res_act: Tensor,
    ) -> Tuple[float, float]:
        """Fit (w0, w1) minimizing ||w0*b0 + w1*b1 - res_act||^2 + ridge*||w - 1||^2
        subject to bounds, using a uniform subsample of active tokens.
        """
        K = int(active_idx.numel())
        if K < 8:
            return (1.0, 1.0)

        stride = max(1, K // self.max_ttc_samples)
        sel_local = torch.arange(0, K, stride, device=active_idx.device, dtype=torch.long)[: self.max_ttc_samples]
        sel_global = active_idx.index_select(0, sel_local)

        b0 = bank0.index_select(0, sel_global).float()
        b1 = bank1.index_select(0, sel_global).float()
        y = res_act.index_select(0, sel_local).float()

        # 2x2 Gram matrix & RHS with single GPU->CPU sync
        dots = torch.stack([
            (b0 * b0).sum(),
            (b0 * b1).sum(),
            (b1 * b1).sum(),
            (b0 * y).sum(),
            (b1 * y).sum(),
        ]).tolist()
        g00, g01, g11, r0, r1 = (float(v) for v in dots)

        trace = g00 + g11
        if trace <= 1e-12:
            return (1.0, 1.0)

        # Prior centered at (1.0, 1.0): ||w - 1||^2 penalty scaled by trace/2
        shift = self.ridge * (trace * 0.5) + 1e-12
        a00 = g00 + shift
        a01 = g01
        a11 = g11 + shift
        rhs0 = r0 + shift
        rhs1 = r1 + shift

        det = a00 * a11 - a01 * a01
        if abs(det) <= 1e-18:
            return (1.0, 1.0)

        w0 = (a11 * rhs0 - a01 * rhs1) / det
        w1 = (a00 * rhs1 - a01 * rhs0) / det

        low, high = self.bounds
        w0 = min(high, max(low, w0))
        w1 = min(high, max(low, w1))

        # One coordinate-descent pass if either weight hit a box constraint
        if w0 in (low, high) or w1 in (low, high):
            w0 = min(high, max(low, (rhs0 - a01 * w1) / a00))
            w1 = min(high, max(low, (rhs1 - a01 * w0) / a11))

        return (float(w0), float(w1))

    @torch.no_grad()
    def predict_residual(
        self,
        bank0: Tensor,
        bank1: Tensor,
        weights: Tuple[float, float],
        out_dtype: torch.dtype,
    ) -> Tensor:
        w0, w1 = weights
        if abs(w0 - 1.0) < 1e-3 and abs(w1 - 1.0) < 1e-3:
            return (bank0 + bank1).to(out_dtype)
        out = (bank0.to(out_dtype) * w0)
        out.add_(bank1.to(out_dtype), alpha=w1)
        return out

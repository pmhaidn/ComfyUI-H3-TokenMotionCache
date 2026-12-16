"""Crowd-safe saliency, foreground occupancy gate, and 2x2 spatial token merging.

Fixes two major failure modes in multi-person / crowd scenes:
1. Temporal-only L1 diff misses stationary faces/hands; adding fast local spatial
   detail variance protects high-frequency facial/subject regions.
2. Measuring only 35th-percentile bg_motion misses static-camera crowds; measuring
   foreground occupancy across (H_p, W_p) boosts keep_ratio or switches to 2x2
   spatial merging so all subjects remain visible in Self-Attention K/V.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class HybridTokenPlan:
    """Describes how L_vid video tokens map to K_run compacted tokens."""

    full_1x1_idx: Tensor          # [K1] global video indices kept at 1x1
    merge_child_idx: Tensor       # [M * 4] global video indices grouped in 4s
    merge_rep_idx: Tensor         # [M] representative global video indices (for RoPE/mod)
    has_merges: bool
    effective_keep: float
    rel_step_diff: float
    bg_motion: float
    crowd_occupancy: float
    num_shots: int


def fast_quantile_1d(flat: Tensor, q: float) -> float:
    """Fast approximate quantile on CUDA without full-tensor sort overhead."""
    n = flat.numel()
    if n == 0:
        return 0.0
    if n > 8192:
        step = max(1, n // 4096)
        flat = flat[::step]
        n = flat.numel()
    k = max(1, min(n, int(round(q * (n - 1))) + 1))
    return float(torch.kthvalue(flat, k).values.item())


@torch.no_grad()
def compute_spatial_detail_map(x0_vid: Tensor, T: int, H_p: int, W_p: int) -> Tensor:
    """Fast 3x3 spatial high-pass detail map [H_p, W_p] averaged over time."""
    if H_p < 3 or W_p < 3:
        return torch.zeros((H_p, W_p), device=x0_vid.device, dtype=torch.float32)
    # Subsample channels (stride 8) for a fast, low-memory spatial high-pass [1, T, H_p, W_p]
    mag = x0_vid[:, ::8].float().pow(2).mean(dim=-1).sqrt().view(1, T, H_p, W_p)
    local_mean = F.avg_pool2d(mag, kernel_size=3, stride=1, padding=1)
    detail = (mag - local_mean).abs().mean(dim=1).squeeze(0)  # [H_p, W_p]
    scale = float(detail.mean().item())
    if scale > 1e-6:
        detail = detail / scale
    return detail


@torch.no_grad()
def detect_shots_and_bg_motion(
    x0_vid: Tensor,
    T: int,
    H_p: int,
    W_p: int,
    shot_cut_factor: float,
    tube_window_frames: int = 15,
) -> Tuple[List[Tuple[int, int]], float]:
    """Fast shot boundary detection, long-video windowing, and 35th-percentile background motion."""
    if T < 3:
        return [(0, T)], 0.0
    D = x0_vid.shape[-1]
    x0_3d = x0_vid.view(T, H_p, W_p, D)
    x0_scale = x0_3d.abs().mean().float().clamp(min=1e-6)
    ftf_spatial = (x0_3d[1:] - x0_3d[:-1]).abs().mean(dim=-1).float() / x0_scale
    ftf_frame = ftf_spatial.mean(dim=(1, 2))

    cut_indices: List[int] = []
    if shot_cut_factor > 0.0 and T >= 6:
        med = fast_quantile_1d(ftf_frame[1:], 0.5)
        thresh = max(med * shot_cut_factor, 1e-4)
        last_cut = 0
        frame_vals = ftf_frame.tolist()
        for f in range(2, T - 2):
            if frame_vals[f] > thresh and (f + 1 - last_cut) >= 3:
                cut_indices.append(f + 1)
                last_cut = f + 1

    shots: List[Tuple[int, int]] = []
    prev_t = 0
    for c in cut_indices:
        shots.append((prev_t, c))
        prev_t = c
    shots.append((prev_t, T))

    # Phase 3: Subdivide long shots into temporal windows so moving subjects
    # across 5-10s videos do not smear spatial_tube masks across the entire clip.
    if tube_window_frames > 0:
        windowed_shots: List[Tuple[int, int]] = []
        win = max(5, int(tube_window_frames))
        for t_a, t_b in shots:
            if (t_b - t_a) <= win:
                windowed_shots.append((t_a, t_b))
            else:
                cur = t_a
                while cur < t_b:
                    nxt = min(t_b, cur + win)
                    if (t_b - nxt) < 5 and nxt < t_b:
                        nxt = t_b
                    windowed_shots.append((cur, nxt))
                    cur = nxt
        shots = windowed_shots

    non_cut = torch.ones(T - 1, dtype=torch.bool, device=x0_vid.device)
    non_cut[0] = False
    for c in cut_indices:
        if 0 <= c - 1 < T - 1:
            non_cut[c - 1] = False

    if non_cut.any():
        bg_map = ftf_spatial[non_cut].mean(dim=0).view(-1)
    else:
        bg_map = ftf_spatial.mean(dim=0).view(-1)
    bg_motion = fast_quantile_1d(bg_map, 0.35)
    return shots, bg_motion


@torch.no_grad()
def build_hybrid_merge_plan(
    *,
    x0_vid: Tensor,
    prev_x0: Tensor,
    grid_shape: Tuple[int, int, int],
    keep_ratio: float,
    pan_keep_ratio: float,
    adaptive_pan_threshold: float,
    shot_cut_factor: float,
    anchor_stride: int,
    dilate_spatial: bool,
    detail_weight: float = 0.25,
    occupancy_threshold: float = 0.45,
    crowd_keep_ratio: float = 0.80,
    merge_ratio: float = 0.30,
    tube_window_frames: int = 15,
) -> HybridTokenPlan:
    """Build a per-shot 1x1 + 2x2-merged token plan with Crowd Occupancy protection."""
    L_vid = x0_vid.shape[0]
    device = x0_vid.device
    T, H_p, W_p = grid_shape
    has_grid = (T * H_p * W_p == L_vid) and H_p >= 2 and W_p >= 2

    diff = (x0_vid - prev_x0).abs().mean(dim=-1).float()
    prev_scale = prev_x0.abs().mean().float().clamp(min=1e-6)
    rel_step_diff = float((diff.mean() / prev_scale).item())

    if not has_grid:
        K = max(1, min(L_vid, int(round(L_vid * keep_ratio))))
        _, idx = torch.topk(diff, k=K, dim=0, sorted=False)
        idx, _ = torch.sort(idx, dim=0)
        empty = torch.empty(0, device=device, dtype=torch.long)
        return HybridTokenPlan(idx, empty, empty, False, keep_ratio, rel_step_diff, 0.0, 0.0, 1)

    shots, bg_motion = detect_shots_and_bg_motion(
        x0_vid, T, H_p, W_p, shot_cut_factor, tube_window_frames=tube_window_frames
    )
    detail_2d = compute_spatial_detail_map(x0_vid, T, H_p, W_p) if detail_weight > 0.0 else None

    # Measure crowd / foreground occupancy from temporal + spatial salience
    diff_3d = diff.view(T, H_p, W_p)
    global_tube = 0.5 * diff_3d.mean(dim=0) + 0.5 * diff_3d.amax(dim=0)
    g_mean = float(global_tube.mean().item())
    if detail_2d is not None and g_mean > 1e-6:
        combined_2d = global_tube / g_mean + detail_weight * detail_2d
    else:
        combined_2d = global_tube / max(g_mean, 1e-6)
    bg_floor = fast_quantile_1d(combined_2d.view(-1), 0.20)
    occ_thresh = max(bg_floor * 1.30, 0.75)
    crowd_occupancy = float((combined_2d > occ_thresh).float().mean().item())

    # Effective keep budget: max of base, pan boost, and crowd occupancy boost
    effective_keep = keep_ratio
    if adaptive_pan_threshold > 0.0 and bg_motion > adaptive_pan_threshold:
        excess = min(1.0, (bg_motion - adaptive_pan_threshold) / max(adaptive_pan_threshold * 0.5, 1e-4))
        effective_keep = max(effective_keep, keep_ratio + excess * (pan_keep_ratio - keep_ratio))

    if occupancy_threshold > 0.0 and crowd_occupancy > occupancy_threshold:
        c_excess = min(1.0, (crowd_occupancy - occupancy_threshold) / max(1.0 - occupancy_threshold, 0.15))
        effective_keep = max(effective_keep, keep_ratio + c_excess * (crowd_keep_ratio - keep_ratio))

    # Build 2x2 tile grid over even (H_e, W_e)
    H_e = (H_p // 2) * 2
    W_e = (W_p // 2) * 2
    num_ty, num_tx = H_e // 2, W_e // 2
    num_tiles = num_ty * num_tx

    anchor_mask_2d: Optional[Tensor] = None
    if anchor_stride > 0:
        ys = torch.arange(H_p, device=device)
        xs = torch.arange(W_p, device=device)
        anchor_mask_2d = ((ys % anchor_stride == 0) | (ys == H_p - 1)).unsqueeze(1) & (
            (xs % anchor_stride == 0) | (xs == W_p - 1)
        ).unsqueeze(0)

    # Border odd tokens (if H_p or W_p is odd) are always kept 1x1
    border_offsets: List[Tensor] = []
    if H_e < H_p:
        border_offsets.append(torch.arange(H_e * W_p, H_p * W_p, device=device, dtype=torch.long))
    if W_e < W_p:
        ys_e = torch.arange(H_e, device=device, dtype=torch.long) * W_p + W_e
        border_offsets.append(ys_e)
    border_1d = torch.cat(border_offsets) if border_offsets else torch.empty(0, device=device, dtype=torch.long)

    # Precompute [num_tiles, 4] local frame offsets for 2x2 tiles
    ty = torch.arange(num_ty, device=device, dtype=torch.long) * 2
    tx = torch.arange(num_tx, device=device, dtype=torch.long) * 2
    gy, gx = torch.meshgrid(ty, tx, indexing="ij")
    tl = (gy * W_p + gx).reshape(-1)
    tile_quad = torch.stack([tl, tl + 1, tl + W_p, tl + W_p + 1], dim=1)  # [num_tiles, 4]

    anchor_tiles: Optional[Tensor] = None
    if anchor_mask_2d is not None and num_tiles > 0:
        a_sub = anchor_mask_2d[:H_e, :W_e].view(num_ty, 2, num_tx, 2).any(dim=(1, 3)).reshape(-1)
        anchor_tiles = a_sub

    all_1x1: List[Tensor] = []
    all_merge_children: List[Tensor] = []
    all_merge_reps: List[Tensor] = []

    # Allocate 1x1 vs 2x2-merge budgets per shot
    # Note: each 2x2 merged tile costs only 1 token in Attention/MLP (25% of 4 tokens)
    n_1x1_tiles = max(1, min(num_tiles, int(round(num_tiles * effective_keep))))
    n_merge_tiles = max(0, min(num_tiles - n_1x1_tiles, int(round(num_tiles * merge_ratio))))

    for t0, t1 in shots:
        seg_diff = diff_3d[t0:t1]
        tube_score = 0.5 * seg_diff.mean(dim=0) + 0.5 * seg_diff.amax(dim=0)
        t_mean = float(tube_score.mean().item())
        if detail_2d is not None and t_mean > 1e-6:
            tube_score = tube_score / t_mean + detail_weight * detail_2d
        if dilate_spatial and H_p >= 3 and W_p >= 3:
            tube_score = F.max_pool2d(
                tube_score.view(1, 1, H_p, W_p), kernel_size=3, stride=1, padding=1
            ).view(H_p, W_p)

        tile_scores = tube_score[:H_e, :W_e].view(num_ty, 2, num_tx, 2).amax(dim=(1, 3)).reshape(-1)
        if anchor_tiles is not None:
            bonus = float(tile_scores.max().item()) + 1e4
            tile_scores = tile_scores.masked_fill(anchor_tiles, bonus)

        total_keep_tiles = n_1x1_tiles + n_merge_tiles
        if n_1x1_tiles >= num_tiles:
            shot_1x1 = torch.arange(H_p * W_p, device=device, dtype=torch.long)
            shot_m_child = torch.empty(0, device=device, dtype=torch.long)
            shot_m_rep = torch.empty(0, device=device, dtype=torch.long)
        else:
            _, top_tiles = torch.topk(tile_scores, k=total_keep_tiles, dim=0, sorted=True)
            tiles_1x1 = top_tiles[:n_1x1_tiles]
            tiles_merge = top_tiles[n_1x1_tiles:]

            sp_1x1 = tile_quad.index_select(0, tiles_1x1).reshape(-1)
            if border_1d.numel() > 0:
                sp_1x1 = torch.cat([sp_1x1, border_1d], dim=0)
            shot_1x1, _ = torch.sort(sp_1x1, dim=0)

            if tiles_merge.numel() > 0:
                tiles_merge_sorted, _ = torch.sort(tiles_merge, dim=0)
                quads = tile_quad.index_select(0, tiles_merge_sorted)  # [M_sp, 4]
                shot_m_child = quads.reshape(-1)
                shot_m_rep = quads[:, 0]
            else:
                shot_m_child = torch.empty(0, device=device, dtype=torch.long)
                shot_m_rep = torch.empty(0, device=device, dtype=torch.long)

        frame_offsets = (torch.arange(t0, t1, device=device, dtype=torch.long) * (H_p * W_p)).unsqueeze(1)
        all_1x1.append((frame_offsets + shot_1x1.unsqueeze(0)).reshape(-1))
        if shot_m_child.numel() > 0:
            all_merge_children.append((frame_offsets + shot_m_child.unsqueeze(0)).reshape(-1))
            all_merge_reps.append((frame_offsets + shot_m_rep.unsqueeze(0)).reshape(-1))

    full_1x1_idx = torch.cat(all_1x1, dim=0)
    if all_merge_children:
        merge_child_idx = torch.cat(all_merge_children, dim=0)
        merge_rep_idx = torch.cat(all_merge_reps, dim=0)
        has_merges = True
    else:
        merge_child_idx = torch.empty(0, device=device, dtype=torch.long)
        merge_rep_idx = torch.empty(0, device=device, dtype=torch.long)
        has_merges = False

    return HybridTokenPlan(
        full_1x1_idx=full_1x1_idx,
        merge_child_idx=merge_child_idx,
        merge_rep_idx=merge_rep_idx,
        has_merges=has_merges,
        effective_keep=effective_keep,
        rel_step_diff=rel_step_diff,
        bg_motion=bg_motion,
        crowd_occupancy=crowd_occupancy,
        num_shots=len(shots),
    )

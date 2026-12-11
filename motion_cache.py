"""Token-Level Motion Caching for MiniMax H3 (compatible with VDN-H3 & H3-Optimizations).

Core idea:
- Never skip a denoising step (preserves 8-step VDN / distilled trajectories).
- Run Block 0 (and optional extra prefix blocks) on 100% of tokens.
- On pruning steps (after warmup, before cooldown):
  1. Compute per-video-token L1 salience vs. previous step's Block-0 output.
  2. Apply 3D spatial dilation MaxPool3d(1, 3, 3) on [1, 1, T, H, W] to protect
     moving object edges.
  3. Optionally boost keep_ratio if global frame change exceeds adaptive pan threshold.
  4. Select fixed top-K video tokens (sorted for coalesced memory access).
  5. Keep 100% of non-video tokens (text, ref_img, cond, audio, ref_audio) intact.
  6. Gather tokens, 3D RoPE table, and compact mod_segments; run middle blocks on
     active tokens only.
  7. Scatter updated video residuals onto cached residuals and run final block(s)
     on 100% of tokens to blend seams and global lighting.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

import comfy.ldm.minimax.model as minimax_model
import comfy.model_prefetch
from comfy.patcher_extension import WrappersMP

_LOG = logging.getLogger("comfy.h3_token_motion_cache")


class TokenMotionCache:
    """Per-run state & token-selection logic for MiniMax H3 Token-Level Motion Caching."""

    def __init__(
        self,
        keep_ratio: float = 0.60,
        warmup_steps: int = 2,
        cooldown_steps: int = 2,
        start_block: int = 1,
        end_block_offset: int = 2,
        dilate_spatial: bool = True,
        pruning_mode: str = "spatial_tube",
        max_consecutive_prune: int = 2,
        anchor_stride: int = 3,
        shot_cut_factor: float = 1.6,
        adaptive_pan_threshold: float = 0.95,
        pan_keep_ratio: float = 0.80,
        static_motion_threshold: float = 0.0,
        static_keep_ratio: float = 0.45,
        taylor_lambda: float = 0.35,
        cache_device: str = "gpu",
        verbose: bool = True,
    ):
        self.keep_ratio = float(min(max(keep_ratio, 0.05), 1.0))
        self.warmup_steps = max(0, int(warmup_steps))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.start_block = max(1, int(start_block))
        self.end_block_offset = max(1, int(end_block_offset))
        self.dilate_spatial = bool(dilate_spatial)
        self.pruning_mode = str(pruning_mode)
        self.max_consecutive_prune = max(0, int(max_consecutive_prune))
        self.anchor_stride = max(0, int(anchor_stride))
        self.shot_cut_factor = float(max(0.0, shot_cut_factor))
        self.adaptive_pan_threshold = float(max(0.0, adaptive_pan_threshold))
        self.pan_keep_ratio = float(min(max(pan_keep_ratio, self.keep_ratio), 1.0))
        self.static_motion_threshold = float(max(0.0, static_motion_threshold))
        self.static_keep_ratio = float(min(max(static_keep_ratio, 0.10), self.keep_ratio))
        self.taylor_lambda = float(min(max(taylor_lambda, 0.0), 1.0))
        self.cache_device = str(cache_device)
        self.verbose = bool(verbose)
        self.reset()

    def reset(self):
        self.prev_x0_vid: Dict[Any, torch.Tensor] = {}
        self.prev_res_vid: Dict[Any, torch.Tensor] = {}
        self.prev2_res_vid: Dict[Any, torch.Tensor] = {}
        self.prev_sigma: Dict[Any, float] = {}
        self.prev2_sigma: Dict[Any, float] = {}
        self.branch_steps: Dict[Any, int] = {}
        self.consecutive_pruned: Dict[Any, int] = {}
        self.pruned_steps_count: int = 0
        self.full_steps_count: int = 0
        self.total_vid_tokens_full: int = 0
        self.total_vid_tokens_run: int = 0
        self.run_start_time: Optional[float] = None

    def _store_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        t = tensor.detach()
        if self.cache_device == "cpu":
            return t.to("cpu", non_blocking=False)
        return t.clone()

    def _load_tensor(self, tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if tensor.device != device or tensor.dtype != dtype:
            return tensor.to(device=device, dtype=dtype, non_blocking=True)
        return tensor

    def resolve_step(self, transformer_options: dict, branch: Any) -> Tuple[int, int]:
        """Resolve (step_idx, total_steps) from ComfyUI's sample_sigmas / sigmas."""
        sample_sigmas = transformer_options.get("sample_sigmas")
        sigmas = transformer_options.get("sigmas")
        if sample_sigmas is not None and sigmas is not None and sample_sigmas.numel() >= 2:
            total_steps = int(sample_sigmas.numel()) - 1
            cur_sigma = float(sigmas.flatten()[0].item())
            # Find nearest sigma in schedule[:-1]
            sched = sample_sigmas[:-1].detach().float().cpu()
            step_idx = int(torch.argmin((sched - cur_sigma).abs()).item())
            return step_idx, total_steps

        # Fallback counter if sigmas are not present
        step_idx = self.branch_steps.get(branch, 0)
        self.branch_steps[branch] = step_idx + 1
        return step_idx, max(step_idx + 1, self.warmup_steps + self.cooldown_steps + 1)

    def resolve_branch(self, transformer_options: dict) -> Any:
        uuids = transformer_options.get("uuids")
        if uuids:
            return tuple(uuids)
        cond_or_uncond = transformer_options.get("cond_or_uncond")
        if cond_or_uncond:
            return tuple(cond_or_uncond)
        return "default"

    def _build_anchor_mask(self, H_p: int, W_p: int, device: torch.device) -> Optional[torch.Tensor]:
        """Uniform sparse 2D spatial grid mask [H_p, W_p] to anchor straight lines/perspective."""
        if self.anchor_stride <= 0 or H_p < 2 or W_p < 2:
            return None
        ys = torch.arange(H_p, device=device)
        xs = torch.arange(W_p, device=device)
        y_sel = (ys % self.anchor_stride == 0) | (ys == H_p - 1)
        x_sel = (xs % self.anchor_stride == 0) | (xs == W_p - 1)
        return y_sel.unsqueeze(1) & x_sel.unsqueeze(0)

    def _detect_shots_and_bg_motion(
        self, x0_vid: torch.Tensor, T: int, H_p: int, W_p: int
    ) -> Tuple[List[Tuple[int, int]], float]:
        """Detect hard shot boundaries and measure true inter-frame background camera motion.

        Returns:
            (shots: list of (t_start, t_end), bg_motion: float)
        """
        if T < 3:
            return [(0, T)], 0.0
        D = x0_vid.shape[-1]
        x0_3d = x0_vid.view(T, H_p, W_p, D)
        x0_scale = x0_3d.abs().mean().float().clamp(min=1e-6)
        # Inter-frame delta: [T-1, H_p, W_p]
        ftf_spatial = (x0_3d[1:] - x0_3d[:-1]).abs().mean(dim=-1).float() / x0_scale
        ftf_frame = ftf_spatial.mean(dim=(1, 2))  # [T-1]

        # Detect hard shot cuts on interior transitions (skip f=0 which is 1f->4f VAE boundary)
        cut_indices = []
        if self.shot_cut_factor > 0.0 and T >= 6:
            med = float(ftf_frame[1:].median().item()) if T > 2 else float(ftf_frame.median().item())
            thresh = max(med * self.shot_cut_factor, 1e-4)
            last_cut = 0
            for f in range(2, T - 2):
                if float(ftf_frame[f].item()) > thresh and (f + 1 - last_cut) >= 3:
                    cut_indices.append(f + 1)
                    last_cut = f + 1

        shots = []
        prev_t = 0
        for c in cut_indices:
            shots.append((prev_t, c))
            prev_t = c
        shots.append((prev_t, T))

        # Measure true background camera motion on non-cut interior transitions:
        # 35th percentile across spatial (H_p, W_p) reflects background movement, not foreground!
        non_cut = torch.ones(T - 1, dtype=torch.bool, device=x0_vid.device)
        non_cut[0] = False  # skip f=0->1 VAE keyframe stride
        for c in cut_indices:
            if 0 <= c - 1 < T - 1:
                non_cut[c - 1] = False
        if non_cut.any():
            bg_map = ftf_spatial[non_cut].mean(dim=0).view(-1)
            bg_motion = float(torch.quantile(bg_map, 0.35).item())
        else:
            bg_motion = float(torch.quantile(ftf_spatial.mean(dim=0).view(-1), 0.35).item())
        return shots, bg_motion

    def compute_active_video_indices(
        self,
        branch: Any,
        x0_vid: torch.Tensor,
        grid_shape: Tuple[int, int, int],
    ) -> Tuple[torch.Tensor, float, float, float, int]:
        """Compute sorted top-K active indices inside the video segment [0, L_vid).

        Returns:
            (active_vid_idx [K], effective_keep_ratio, rel_step_diff, bg_motion, num_shots)
        """
        L_vid = x0_vid.shape[0]
        prev = self._load_tensor(self.prev_x0_vid[branch], x0_vid.device, x0_vid.dtype)

        # 1. Per-token L1 salience vs previous denoising step: [L_vid]
        diff = (x0_vid - prev).abs().mean(dim=-1).float()
        prev_scale = prev.abs().mean().float().clamp(min=1e-6)
        rel_step_diff = float((diff.mean() / prev_scale).item())

        T, H_p, W_p = grid_shape
        has_grid = (T * H_p * W_p == L_vid) and H_p >= 1 and W_p >= 1

        shots, bg_motion = self._detect_shots_and_bg_motion(x0_vid, T, H_p, W_p) if has_grid else ([(0, 1)], 0.0)

        # Adaptive 2-way keep-ratio driven by true inter-frame background camera motion
        effective_keep = self.keep_ratio
        if self.adaptive_pan_threshold > 0.0 and bg_motion > self.adaptive_pan_threshold:
            # Smooth ramp from keep_ratio -> pan_keep_ratio as bg_motion exceeds threshold
            excess = min(1.0, (bg_motion - self.adaptive_pan_threshold) / max(self.adaptive_pan_threshold * 0.5, 1e-4))
            effective_keep = self.keep_ratio + excess * (self.pan_keep_ratio - self.keep_ratio)
        elif (
            self.static_motion_threshold > 0.0
            and self.static_keep_ratio < self.keep_ratio
            and bg_motion < self.static_motion_threshold
        ):
            # Smooth ramp from keep_ratio -> static_keep_ratio on calm/tripod shots
            calm = min(1.0, (self.static_motion_threshold - bg_motion) / max(self.static_motion_threshold * 0.5, 1e-4))
            effective_keep = self.keep_ratio - calm * (self.keep_ratio - self.static_keep_ratio)

        anchor_mask = self._build_anchor_mask(H_p, W_p, x0_vid.device) if has_grid else None

        if has_grid and self.pruning_mode == "spatial_tube":
            # Shot-aware 2D spatial tube pruning with uniform geometric anchor scaffolding:
            # Each detected shot gets its own spatial mask so hard cuts don't cross-contaminate,
            # while sparse grid anchors preserve straight wall lines & perspective across all blocks.
            diff_3d = diff.view(T, H_p, W_p)
            S = H_p * W_p
            K_sp = max(1, min(S, int(round(S * effective_keep))))
            if K_sp >= S:
                active_idx = torch.arange(L_vid, device=x0_vid.device, dtype=torch.long)
            else:
                shot_indices = []
                for t0, t1 in shots:
                    seg_diff = diff_3d[t0:t1]
                    tube_score = 0.5 * seg_diff.mean(dim=0) + 0.5 * seg_diff.amax(dim=0)  # [H_p, W_p]
                    if self.dilate_spatial and H_p >= 3 and W_p >= 3:
                        tube_score = F.max_pool2d(
                            tube_score.view(1, 1, H_p, W_p), kernel_size=3, stride=1, padding=1
                        ).view(H_p, W_p)
                    if anchor_mask is not None:
                        # Force-include uniform geometric anchor tokens within the K_sp budget
                        bonus = float(tube_score.max().item()) + 1e4
                        tube_score = tube_score.masked_fill(anchor_mask, bonus)
                    _, sp_idx = torch.topk(tube_score.view(S), k=K_sp, dim=0, sorted=False)
                    sp_idx, _ = torch.sort(sp_idx, dim=0)
                    frame_offsets = (torch.arange(t0, t1, device=x0_vid.device, dtype=torch.long) * S).unsqueeze(1)
                    shot_indices.append((frame_offsets + sp_idx.unsqueeze(0)).reshape(-1))
                active_idx = torch.cat(shot_indices, dim=0)
            return active_idx, effective_keep, rel_step_diff, bg_motion, len(shots)

        if has_grid and self.pruning_mode == "per_frame":
            diff_3d = diff.view(T, H_p, W_p)
            if self.dilate_spatial and H_p >= 3 and W_p >= 3:
                diff_3d = F.max_pool3d(
                    diff_3d.view(1, 1, T, H_p, W_p), kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1)
                ).view(T, H_p, W_p)
            if anchor_mask is not None:
                bonus = float(diff_3d.max().item()) + 1e4
                diff_3d = diff_3d.masked_fill(anchor_mask.unsqueeze(0), bonus)
            S = H_p * W_p
            K_sp = max(1, min(S, int(round(S * effective_keep))))
            if K_sp >= S:
                active_idx = torch.arange(L_vid, device=x0_vid.device, dtype=torch.long)
            else:
                _, sp_idx = torch.topk(diff_3d.view(T, S), k=K_sp, dim=1, sorted=False)
                sp_idx, _ = torch.sort(sp_idx, dim=1)
                frame_offsets = (torch.arange(T, device=x0_vid.device, dtype=torch.long) * S).unsqueeze(1)
                active_idx = (frame_offsets + sp_idx).reshape(-1)
            return active_idx, effective_keep, rel_step_diff, bg_motion, len(shots)

        # Default fallback: global_3d
        if self.dilate_spatial and has_grid and H_p >= 3 and W_p >= 3:
            diff_3d = diff.view(1, 1, T, H_p, W_p)
            diff_3d = F.max_pool3d(diff_3d, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
            diff = diff_3d.view(L_vid)

        K = max(1, min(L_vid, int(round(L_vid * effective_keep))))
        if K >= L_vid:
            active_idx = torch.arange(L_vid, device=x0_vid.device, dtype=torch.long)
        else:
            _, active_idx = torch.topk(diff, k=K, dim=0, sorted=False)
            active_idx, _ = torch.sort(active_idx, dim=0)
        return active_idx, effective_keep, rel_step_diff, bg_motion, len(shots)


def _compact_mod_segments(
    mod_segments: List[Tuple[int, int, Any]],
    va: int,
    vb: int,
    active_vid_idx: torch.Tensor,
) -> List[Tuple[int, int, Any]]:
    """Compact MiniMax H3 mod_segments after pruning video slice [va, vb) to K tokens."""
    K = int(active_vid_idx.numel())
    delta = K - (vb - va)
    out = []
    for a, b, selector in mod_segments:
        if b <= va:
            out.append((a, b, selector))
        elif a >= vb:
            out.append((a + delta, b + delta, selector))
        elif a == va and b == vb:
            if isinstance(selector, torch.Tensor):
                out.append((va, va + K, selector.index_select(0, active_vid_idx.to(selector.device))))
            else:
                out.append((va, va + K, selector))
        else:
            # General fallback if a mod_segment partially overlaps [va, vb)
            lo = max(a, va) - va
            hi = min(b, vb) - va
            mask = (active_vid_idx >= lo) & (active_vid_idx < hi)
            count = int(mask.sum().item())
            if count == 0:
                continue
            new_start = va + int(mask.nonzero(as_tuple=False)[0].item())
            if isinstance(selector, torch.Tensor):
                local_idx = active_vid_idx[mask] - lo
                out.append((new_start, new_start + count, selector.index_select(0, local_idx.to(selector.device))))
            else:
                out.append((new_start, new_start + count, selector))
    return out


def _find_vdn_states(blocks) -> List[Any]:
    """Locate any ComfyUI-VDN-H3 VDNState attached to block.attn.forward closures."""
    found = []
    seen_ids = set()
    for blk in blocks:
        fwd = getattr(getattr(blk, "attn", None), "forward", None)
        if fwd is None or not getattr(fwd, "_vdn_forward", False):
            continue
        closure = getattr(fwd, "__closure__", None) or ()
        for cell in closure:
            try:
                obj = cell.cell_contents
            except ValueError:
                continue
            if id(obj) not in seen_ids and hasattr(obj, "layout") and hasattr(obj, "branches"):
                seen_ids.add(id(obj))
                found.append(obj)
    return found


def make_outer_sample_wrapper(cache: TokenMotionCache):
    """Reset cache cleanly at the start and end of every sampling run."""

    def outer_sample_wrap(executor, *args, **kwargs):
        cache.reset()
        cache.run_start_time = time.perf_counter()
        try:
            return executor(*args, **kwargs)
        finally:
            if cache.verbose and (cache.pruned_steps_count > 0 or cache.full_steps_count > 0):
                elapsed = time.perf_counter() - (cache.run_start_time or time.perf_counter())
                avg_keep = (
                    (cache.total_vid_tokens_run / cache.total_vid_tokens_full * 100.0)
                    if cache.total_vid_tokens_full > 0
                    else 100.0
                )
                _LOG.info(
                    "[H3TokenMotionCache] Sampling done in %.2fs | full_steps=%d, pruned_steps=%d | "
                    "avg video tokens run=%.1f%%",
                    elapsed,
                    cache.full_steps_count,
                    cache.pruned_steps_count,
                    avg_keep,
                )
            # Release cached tensors promptly to avoid holding VRAM between runs
            cache.prev_x0_vid.clear()
            cache.prev_res_vid.clear()
            cache.prev2_res_vid.clear()
            cache.prev_sigma.clear()
            cache.prev2_sigma.clear()

    return outer_sample_wrap


def make_run_blocks_patch(dm, cache: TokenMotionCache):
    """Return a bound replacement for MiniMaxH3Model._run_blocks."""

    def run_blocks_with_motion_cache(h, t_emb, mod_segments, layout, transformer_options):
        device = h.device
        rope_freqs = minimax_model.rope_rotation_table(dm.rope_freqs(layout.position_ids, device), h.dtype)

        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        blocks = list(dm.blocks)
        num_blocks = len(blocks)

        start_blk = min(cache.start_block, max(1, num_blocks - 1))
        end_blk = max(start_blk, num_blocks - cache.end_block_offset)

        # Locate target video segment in PackedLayout
        video_seg = next((s for s in layout.segments if s[2] == "video"), None)
        can_prune_layout = (
            video_seg is not None
            and end_blk > start_blk
            and cache.keep_ratio < 0.999
        )

        branch = cache.resolve_branch(transformer_options)
        step_idx, total_steps = cache.resolve_step(transformer_options, branch)
        sigmas_t = transformer_options.get("sigmas")
        cur_sigma = float(sigmas_t.flatten()[0].item()) if sigmas_t is not None else float(max(total_steps - step_idx, 0))

        va, vb = (video_seg[0], video_seg[1]) if video_seg is not None else (0, 0)
        L_vid = vb - va
        seq_len = h.shape[0]

        # Derive 3D patch grid (T, H_p, W_p) from layout.signature = (text_len, latent_t, lat_h, lat_w, audio_t)
        sig = getattr(layout, "signature", None)
        if sig is not None and len(sig) >= 4:
            grid_shape = (int(sig[1]), int(sig[2]) // 2, int(sig[3]) // 2)
        else:
            grid_shape = (1, 1, L_vid)

        prev_x0 = cache.prev_x0_vid.get(branch)
        shape_matches = prev_x0 is not None and prev_x0.shape[0] == L_vid and prev_x0.shape[1] == h.shape[1]

        consec = cache.consecutive_pruned.get(branch, 0)
        needs_refresh = (cache.max_consecutive_prune > 0) and (consec >= cache.max_consecutive_prune)

        is_pruning_step = (
            can_prune_layout
            and shape_matches
            and branch in cache.prev_res_vid
            and not needs_refresh
            and step_idx >= cache.warmup_steps
            and step_idx < (total_steps - cache.cooldown_steps)
        )

        def _exec_block(i, block, cur_h, cur_mod, cur_rope):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return {
                        "img": block(
                            args["img"],
                            args["t_emb"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            transformer_options=args["transformer_options"],
                            attention=args.get("attention"),
                        )
                    }
                return blocks_replace[("double_block", i)](
                    {
                        "img": cur_h,
                        "t_emb": t_emb,
                        "mod_segments": cur_mod,
                        "rope_freqs": cur_rope,
                        "layout": layout,
                        "transformer_options": transformer_options,
                    },
                    {"original_block": block_wrap},
                )["img"]
            return block(cur_h, t_emb, cur_mod, cur_rope, transformer_options=transformer_options)

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(blocks, device, transformer_options)

        # ------------------------------------------------------------------
        # Phase 1: Prefix full-token blocks [0 .. start_blk - 1]
        # ------------------------------------------------------------------
        for i in range(start_blk):
            block = blocks[i]
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            h = _exec_block(i, block, h, mod_segments, rope_freqs)

        x0_vid = h[va:vb].clone() if video_seg is not None else None

        # ------------------------------------------------------------------
        # Phase 2: Middle blocks [start_blk .. end_blk - 1]
        # ------------------------------------------------------------------
        did_prune = False
        if is_pruning_step and x0_vid is not None:
            active_vid_idx, eff_keep, rel_diff, bg_motion, num_shots = cache.compute_active_video_indices(
                branch, x0_vid, grid_shape
            )
            K = int(active_vid_idx.numel())
            if K < L_vid:
                did_prune = True
                # Build full keep_idx: [0..va) + (va + active_vid_idx) + [vb..seq_len)
                parts = []
                if va > 0:
                    parts.append(torch.arange(0, va, device=device, dtype=torch.long))
                parts.append(active_vid_idx + va)
                if vb < seq_len:
                    parts.append(torch.arange(vb, seq_len, device=device, dtype=torch.long))
                keep_idx = torch.cat(parts, dim=0)

                h_act = h.index_select(0, keep_idx)
                x_act_vid = h_act[va : va + K].clone()
                rope_act = rope_freqs.index_select(1, keep_idx)
                mod_act = _compact_mod_segments(mod_segments, va, vb, active_vid_idx)

                # VDN-H3 compatibility: temporarily switch any VDNState.layout to full_cover=True
                # during pruned middle blocks so VDN runs dense attention + learned softmax_gate
                # on the compacted active tokens without reshaping pruned video tokens into (F, H, W).
                vdn_states = _find_vdn_states(blocks[start_blk:end_blk])
                saved_vdn_flags = []
                for st in vdn_states:
                    lay = getattr(st, "layout", None)
                    if lay is not None and hasattr(lay, "full_cover"):
                        saved_vdn_flags.append((lay, lay.full_cover))
                        lay.full_cover = True

                try:
                    cur_h = h_act
                    for i in range(start_blk, end_blk):
                        block = blocks[i]
                        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                        cur_h = _exec_block(i, block, cur_h, mod_act, rope_act)
                finally:
                    for lay, old_val in saved_vdn_flags:
                        lay.full_cover = old_val

                # Reassemble full sequence:
                # - Non-video tokens take fresh outputs from cur_h directly.
                # - Static video tokens use zero-order hold or damped Taylor-1D extrapolation.
                res_act_vid = cur_h[va : va + K] - x_act_vid
                prev1_res = cache._load_tensor(cache.prev_res_vid[branch], device, h.dtype)
                prev2_res = cache.prev2_res_vid.get(branch)
                s1 = cache.prev_sigma.get(branch)
                s2 = cache.prev2_sigma.get(branch)
                if (
                    cache.taylor_lambda > 0.0
                    and prev2_res is not None
                    and prev2_res.shape == prev1_res.shape
                    and s1 is not None
                    and s2 is not None
                    and abs(s1 - s2) > 1e-5
                ):
                    sigma_ratio = max(0.0, min(2.0, (cur_sigma - s1) / (s1 - s2)))
                    alpha = cache.taylor_lambda * sigma_ratio
                    prev2_dev = cache._load_tensor(prev2_res, device, h.dtype)
                    full_res_vid = prev1_res + alpha * (prev1_res - prev2_dev)
                else:
                    full_res_vid = prev1_res.clone()
                full_res_vid.index_copy_(0, active_vid_idx, res_act_vid)

                h_next = torch.empty_like(h)
                if va > 0:
                    h_next[:va] = cur_h[:va]
                h_next[va:vb] = x0_vid + full_res_vid
                if vb < seq_len:
                    h_next[vb:] = cur_h[va + K :]
                h = h_next

                cache.prev2_res_vid[branch] = cache.prev_res_vid[branch]
                if branch in cache.prev_sigma:
                    cache.prev2_sigma[branch] = cache.prev_sigma[branch]
                cache.prev_x0_vid[branch] = cache._store_tensor(x0_vid)
                cache.prev_res_vid[branch] = cache._store_tensor(full_res_vid)
                cache.prev_sigma[branch] = cur_sigma
                cache.consecutive_pruned[branch] = consec + 1

                cache.pruned_steps_count += 1
                cache.total_vid_tokens_full += L_vid
                cache.total_vid_tokens_run += K
                if cache.verbose:
                    _LOG.info(
                        "[H3TokenMotionCache] step %d/%d | PRUNED %d/%d video tokens (%.1f%%) "
                        "| non-video=%d | shots=%d | bg_motion=%.4f | step_diff=%.4f",
                        step_idx,
                        total_steps,
                        K,
                        L_vid,
                        (K / float(L_vid)) * 100.0,
                        seq_len - L_vid,
                        num_shots,
                        bg_motion,
                        rel_diff,
                    )

        if not did_prune:
            for i in range(start_blk, end_blk):
                block = blocks[i]
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                h = _exec_block(i, block, h, mod_segments, rope_freqs)

            if x0_vid is not None and can_prune_layout:
                full_res_vid = h[va:vb] - x0_vid
                if branch in cache.prev_res_vid:
                    cache.prev2_res_vid[branch] = cache.prev_res_vid[branch]
                if branch in cache.prev_sigma:
                    cache.prev2_sigma[branch] = cache.prev_sigma[branch]
                cache.prev_x0_vid[branch] = cache._store_tensor(x0_vid)
                cache.prev_res_vid[branch] = cache._store_tensor(full_res_vid)
                cache.prev_sigma[branch] = cur_sigma
                cache.consecutive_pruned[branch] = 0
                cache.full_steps_count += 1
                cache.total_vid_tokens_full += L_vid
                cache.total_vid_tokens_run += L_vid
                if cache.verbose:
                    phase = (
                        "WARMUP" if step_idx < cache.warmup_steps
                        else "COOLDOWN" if step_idx >= (total_steps - cache.cooldown_steps)
                        else "REFRESH" if needs_refresh
                        else "FULL"
                    )
                    _LOG.info(
                        "[H3TokenMotionCache] step %d/%d | %s 100%% (%d video tokens, %d non-video)",
                        step_idx,
                        total_steps,
                        phase,
                        L_vid,
                        seq_len - L_vid,
                    )

        # ------------------------------------------------------------------
        # Phase 3: Tail full-token blocks [end_blk .. num_blocks - 1]
        # ------------------------------------------------------------------
        for i in range(end_blk, num_blocks):
            block = blocks[i]
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            h = _exec_block(i, block, h, mod_segments, rope_freqs)

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    return run_blocks_with_motion_cache


def apply_token_motion_cache(model, cache: TokenMotionCache):
    """Clone ModelPatcher and install Token-Level Motion Caching on MiniMax H3."""
    new_model = model.clone()
    dm = new_model.get_model_object("diffusion_model")
    if dm is None or not hasattr(dm, "_run_blocks") or not hasattr(dm, "blocks"):
        raise RuntimeError(
            "ApplyH3TokenMotionCache: loaded model does not look like a ComfyUI MiniMax H3 "
            "diffusion model (missing _run_blocks / blocks)."
        )
    new_model.add_object_patch(
        "diffusion_model._run_blocks",
        make_run_blocks_patch(dm, cache),
    )
    new_model.add_wrapper_with_key(
        WrappersMP.OUTER_SAMPLE,
        "h3_token_motion_cache",
        make_outer_sample_wrapper(cache),
    )
    return new_model

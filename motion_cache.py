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

from .depth_skip import (
    compute_decayed_keep_ratio,
    compute_per_token_skip_gate,
    fit_prefix_velocity_scale,
)
from .liteca_residual import LiteCaResidualCache
from .profiler import RunProfiler
from .saliency import (
    HybridTokenPlan,
    build_hybrid_merge_plan,
    detect_shots_and_bg_motion,
    fast_quantile_1d,
)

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
        cache_device: str = "gpu",
        verbose: bool = True,
        profile_bottleneck: bool = False,
        use_liteca_ttc: bool = True,
        merge_ratio: float = 0.25,
        crowd_occupancy_threshold: float = 0.45,
        crowd_keep_ratio: float = 0.80,
        detail_weight: float = 0.25,
        depth_skip_enabled: bool = False,
        depth_skip_start: int = 10,
        depth_skip_end_offset: int = 10,
        depth_skip_max_diff: float = 0.25,
        max_depth_skips: int = 1,
        keep_decay_per_step: float = 0.0,
        tube_window_frames: int = 15,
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
        self.cache_device = str(cache_device)
        self.verbose = bool(verbose)
        self.use_liteca_ttc = bool(use_liteca_ttc)
        self.merge_ratio = float(min(max(merge_ratio, 0.0), 0.90))
        self.crowd_occupancy_threshold = float(max(0.0, crowd_occupancy_threshold))
        self.crowd_keep_ratio = float(min(max(crowd_keep_ratio, self.keep_ratio), 1.0))
        self.detail_weight = float(max(0.0, detail_weight))
        self.depth_skip_enabled = bool(depth_skip_enabled)
        self.depth_skip_start = max(1, int(depth_skip_start))
        self.depth_skip_end_offset = max(1, int(depth_skip_end_offset))
        self.depth_skip_max_diff = float(max(0.0, depth_skip_max_diff))
        self.max_depth_skips = max(0, int(max_depth_skips))
        self.keep_decay_per_step = float(max(0.0, keep_decay_per_step))
        self.tube_window_frames = max(0, int(tube_window_frames))
        self.liteca = LiteCaResidualCache()
        self.profiler = RunProfiler(enabled=profile_bottleneck)
        self.reset()

    def reset(self):
        self.prev_x0_vid: Dict[Any, torch.Tensor] = {}
        self.prev_res_vid: Dict[Any, torch.Tensor] = {}
        self.prev_bank0: Dict[Any, torch.Tensor] = {}
        self.prev_bank1: Dict[Any, torch.Tensor] = {}
        self.prev_prefix_res_vid: Dict[Any, torch.Tensor] = {}
        self.prev_skip_res_full: Dict[Any, torch.Tensor] = {}
        self.last_step_diff: Dict[Any, float] = {}
        self.last_crowd_occ: Dict[Any, float] = {}
        self.consecutive_depth_skips: Dict[Any, int] = {}
        self.total_depth_skips_branch: Dict[Any, int] = {}
        self.branch_steps: Dict[Any, int] = {}
        self.consecutive_pruned: Dict[Any, int] = {}
        self.pruned_steps_count: int = 0
        self.depth_skipped_steps_count: int = 0
        self.full_steps_count: int = 0
        self.total_vid_tokens_full: int = 0
        self.total_vid_tokens_run: int = 0
        self.run_start_time: Optional[float] = None
        self.profiler.reset()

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
        return detect_shots_and_bg_motion(
            x0_vid, T, H_p, W_p, self.shot_cut_factor, tube_window_frames=self.tube_window_frames
        )

    def compute_hybrid_plan(
        self,
        branch: Any,
        x0_vid: torch.Tensor,
        grid_shape: Tuple[int, int, int],
        step_idx: int = 0,
    ) -> HybridTokenPlan:
        prev = self._load_tensor(self.prev_x0_vid[branch], x0_vid.device, x0_vid.dtype)
        base_keep = compute_decayed_keep_ratio(
            self.keep_ratio, step_idx, self.warmup_steps, self.keep_decay_per_step
        )
        return build_hybrid_merge_plan(
            x0_vid=x0_vid,
            prev_x0=prev,
            grid_shape=grid_shape,
            keep_ratio=base_keep,
            pan_keep_ratio=self.pan_keep_ratio,
            adaptive_pan_threshold=self.adaptive_pan_threshold,
            shot_cut_factor=self.shot_cut_factor,
            anchor_stride=self.anchor_stride,
            dilate_spatial=self.dilate_spatial,
            detail_weight=self.detail_weight,
            occupancy_threshold=self.crowd_occupancy_threshold,
            crowd_keep_ratio=self.crowd_keep_ratio,
            merge_ratio=self.merge_ratio,
            tube_window_frames=self.tube_window_frames,
        )

    def compute_active_video_indices(
        self,
        branch: Any,
        x0_vid: torch.Tensor,
        grid_shape: Tuple[int, int, int],
        step_idx: int = 0,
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

        # Adaptive keep-ratio boost driven by true inter-frame background camera motion
        effective_keep = compute_decayed_keep_ratio(
            self.keep_ratio, step_idx, self.warmup_steps, self.keep_decay_per_step
        )
        if self.adaptive_pan_threshold > 0.0 and bg_motion > self.adaptive_pan_threshold:
            # Smooth ramp from keep_ratio -> pan_keep_ratio as bg_motion exceeds threshold
            excess = min(1.0, (bg_motion - self.adaptive_pan_threshold) / max(self.adaptive_pan_threshold * 0.5, 1e-4))
            effective_keep = effective_keep + excess * (self.pan_keep_ratio - effective_keep)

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


def _swap_h3_sparse_to_dense(blocks) -> List[Tuple[Any, Any]]:
    """Temporarily restore native dense Attention.forward on pruned middle blocks when H3-Optimizations is active."""
    saved: List[Tuple[Any, Any]] = []
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        fwd = getattr(attn, "forward", None)
        if attn is None or fwd is None:
            continue
        if not getattr(fwd, "_h3_optimizations_attention", False):
            continue
        orig = minimax_model.Attention.forward.__get__(attn, type(attn))
        saved.append((attn, fwd))
        attn.forward = orig
    return saved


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
                    "[H3TokenMotionCache] Sampling done in %.2fs | full_steps=%d, pruned_steps=%d, depth_skip=%d | "
                    "avg video tokens run=%.1f%%",
                    elapsed,
                    cache.full_steps_count,
                    cache.pruned_steps_count,
                    cache.depth_skipped_steps_count,
                    avg_keep,
                )
            cache.profiler.log_summary()
            # Release cached tensors promptly to avoid holding VRAM between runs
            cache.prev_x0_vid.clear()
            cache.prev_res_vid.clear()
            cache.prev_bank0.clear()
            cache.prev_bank1.clear()
            cache.prev_prefix_res_vid.clear()
            cache.prev_skip_res_full.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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

        has_cached_res = (
            (branch in cache.prev_bank0 and branch in cache.prev_bank1)
            if cache.use_liteca_ttc
            else (branch in cache.prev_res_vid)
        )
        skip_start = max(start_blk, min(cache.depth_skip_start, num_blocks - 2))
        skip_end = max(skip_start + 1, min(end_blk, num_blocks - cache.depth_skip_end_offset))
        can_depth_skip = (
            cache.depth_skip_enabled
            and can_prune_layout
            and shape_matches
            and not needs_refresh
            and step_idx >= cache.warmup_steps
            and step_idx < (total_steps - cache.cooldown_steps - 1)
            and skip_end > skip_start
            and branch in cache.prev_skip_res_full
            and branch in cache.prev_prefix_res_vid
            and cache.prev_skip_res_full[branch].shape == h.shape
            and cache.consecutive_depth_skips.get(branch, 0) < 1
            and (
                cache.max_depth_skips == 0
                or cache.total_depth_skips_branch.get(branch, 0) < cache.max_depth_skips
            )
            and cache.last_step_diff.get(branch, 0.0) <= cache.depth_skip_max_diff
            and (
                cache.crowd_occupancy_threshold <= 0.0
                or cache.last_crowd_occ.get(branch, 0.0) < cache.crowd_occupancy_threshold
            )
        )

        is_pruning_step = (
            can_prune_layout
            and shape_matches
            and has_cached_res
            and not needs_refresh
            and not can_depth_skip
            and step_idx >= cache.warmup_steps
            and step_idx < (total_steps - cache.cooldown_steps)
        )

        def _exec_block(i, block, cur_h, cur_mod, cur_rope, opts=None):
            run_opts = transformer_options if opts is None else opts
            run_opts["block_index"] = i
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
                        "transformer_options": run_opts,
                    },
                    {"original_block": block_wrap},
                )["img"]
            return block(cur_h, t_emb, cur_mod, cur_rope, transformer_options=run_opts)

        sched_blocks = (
            blocks[:skip_start] + blocks[skip_end:]
            if can_depth_skip
            else blocks
        )
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(sched_blocks, device, transformer_options)
        rec = cache.profiler.start_step(device)
        mid_blk = start_blk + max(1, (end_blk - start_blk) // 2)
        active_vid_count = L_vid
        step_phase = (
            "DEPTH_SKIP" if can_depth_skip
            else "WARMUP" if step_idx < cache.warmup_steps
            else "COOLDOWN" if step_idx >= (total_steps - cache.cooldown_steps)
            else "REFRESH" if needs_refresh
            else "FULL"
        )

        with rec.instrument_blocks(blocks):
            # ------------------------------------------------------------------
            # Phase 1: Prefix full-token blocks [0 .. start_blk - 1]
            # ------------------------------------------------------------------
            for i in range(start_blk):
                block = blocks[i]
                with rec.time_prefetch():
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                h = _exec_block(i, block, h, mod_segments, rope_freqs)

            x0_vid = h[va:vb].clone() if video_seg is not None else None

            # ------------------------------------------------------------------
            # Phase 2: Depth-Skip / Pruned / Full Middle Blocks
            # ------------------------------------------------------------------
            did_prune = False
            if can_depth_skip and x0_vid is not None:
                for i in range(start_blk, skip_start):
                    block = blocks[i]
                    with rec.time_prefetch():
                        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h = _exec_block(i, block, h, mod_segments, rope_freqs)

                with rec.time_cache():
                    cur_prefix_res_vid = h[va:vb] - x0_vid
                    prev_prefix_res = cache._load_tensor(cache.prev_prefix_res_vid[branch], device, h.dtype)
                    alpha_vid = fit_prefix_velocity_scale(cur_prefix_res_vid, prev_prefix_res)
                    vid_gate = compute_per_token_skip_gate(cur_prefix_res_vid, prev_prefix_res, alpha_vid)
                    skip_res = cache._load_tensor(cache.prev_skip_res_full[branch], device, h.dtype)
                    h_next_ds = h.clone()
                    if va > 0:
                        h_next_ds[:va] = h[:va] + skip_res[:va] * alpha_vid
                    h_next_ds[va:vb] = h[va:vb] + skip_res[va:vb] * vid_gate
                    if vb < seq_len:
                        h_next_ds[vb:] = h[vb:] + skip_res[vb:] * alpha_vid
                    h = h_next_ds

                    cache.prev_x0_vid[branch] = cache._store_tensor(x0_vid)
                    cache.consecutive_depth_skips[branch] = cache.consecutive_depth_skips.get(branch, 0) + 1
                    cache.total_depth_skips_branch[branch] = cache.total_depth_skips_branch.get(branch, 0) + 1
                    cache.consecutive_pruned[branch] = consec + 1

                for i in range(skip_end, end_blk):
                    block = blocks[i]
                    with rec.time_prefetch():
                        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h = _exec_block(i, block, h, mod_segments, rope_freqs)

                cache.depth_skipped_steps_count += 1
                cache.total_vid_tokens_full += L_vid
                cache.total_vid_tokens_run += int(L_vid * ((num_blocks - (skip_end - skip_start)) / float(num_blocks)))
                if cache.verbose:
                    _LOG.info(
                        "[H3TokenMotionCache] step %d/%d | DEPTH_SKIP blocks[%d..%d] (%d/%d skipped) | alpha=%.2f",
                        step_idx,
                        total_steps,
                        skip_start,
                        skip_end - 1,
                        skip_end - skip_start,
                        num_blocks,
                        alpha_vid,
                    )
            elif is_pruning_step and x0_vid is not None:
                # If H3-Optimizations cube_order (1x8x8) is active, video tokens are not in raster order,
                # so use permutation-invariant global_3d salience instead of 2D raster/hybrid_merge.
                is_cube_ordered = bool(getattr(getattr(dm, "_forward", None), "_h3_cube_order", False))
                use_hybrid = (cache.pruning_mode == "hybrid_merge") and not is_cube_ordered
                with rec.time_cache():
                    if use_hybrid:
                        plan = cache.compute_hybrid_plan(branch, x0_vid, grid_shape, step_idx=step_idx)
                        active_1x1_idx = plan.full_1x1_idx
                        merge_child_idx = plan.merge_child_idx
                        merge_rep_idx = plan.merge_rep_idx
                        K1 = int(active_1x1_idx.numel())
                        M_merge = int(merge_rep_idx.numel())
                        K_run = K1 + M_merge
                        eff_keep = plan.effective_keep
                        rel_diff = plan.rel_step_diff
                        bg_motion = plan.bg_motion
                        crowd_occ = plan.crowd_occupancy
                        num_shots = plan.num_shots
                    else:
                        saved_mode = cache.pruning_mode
                        if is_cube_ordered:
                            cache.pruning_mode = "global_3d"
                        try:
                            active_1x1_idx, eff_keep, rel_diff, bg_motion, num_shots = cache.compute_active_video_indices(
                                branch, x0_vid, grid_shape, step_idx=step_idx
                            )
                        finally:
                            cache.pruning_mode = saved_mode
                        merge_child_idx = torch.empty(0, device=device, dtype=torch.long)
                        merge_rep_idx = torch.empty(0, device=device, dtype=torch.long)
                        K1 = int(active_1x1_idx.numel())
                        M_merge = 0
                        K_run = K1
                        crowd_occ = 0.0

                if K_run < L_vid:
                    did_prune = True
                    active_vid_count = K_run
                    step_phase = "PRUNED"
                    with rec.time_cache():
                        # Build compact keep_idx for RoPE / mod_segments / non-video tokens
                        parts_rope = []
                        if va > 0:
                            parts_rope.append(torch.arange(0, va, device=device, dtype=torch.long))
                        parts_rope.append(active_1x1_idx + va)
                        if M_merge > 0:
                            parts_rope.append(merge_rep_idx + va)
                        if vb < seq_len:
                            parts_rope.append(torch.arange(vb, seq_len, device=device, dtype=torch.long))
                        keep_rope_idx = torch.cat(parts_rope, dim=0)

                        if M_merge > 0:
                            # Gather 1x1 tokens and average 2x2 child groups into M_merge tokens
                            h_parts = []
                            if va > 0:
                                h_parts.append(h[:va])
                            h_1x1 = h[va:vb].index_select(0, active_1x1_idx)
                            h_m = (
                                h[va:vb]
                                .index_select(0, merge_child_idx)
                                .view(M_merge, 4, h.shape[1])
                                .mean(dim=1)
                            )
                            h_parts.append(h_1x1)
                            h_parts.append(h_m)
                            if vb < seq_len:
                                h_parts.append(h[vb:])
                            h_act = torch.cat(h_parts, dim=0)
                            vid_compact_idx = torch.cat([active_1x1_idx, merge_rep_idx], dim=0)
                        else:
                            h_act = h.index_select(0, keep_rope_idx)
                            vid_compact_idx = active_1x1_idx

                        x_act_vid = h_act[va : va + K_run].clone()
                        rope_act = rope_freqs.index_select(1, keep_rope_idx)
                        mod_act = _compact_mod_segments(mod_segments, va, vb, vid_compact_idx)

                    # VDN-H3 compatibility: temporarily switch any VDNState.layout to full_cover=True
                    vdn_states = _find_vdn_states(blocks[start_blk:end_blk])
                    saved_vdn_flags = []
                    for st in vdn_states:
                        lay = getattr(st, "layout", None)
                        if lay is not None and hasattr(lay, "full_cover"):
                            saved_vdn_flags.append((lay, lay.full_cover))
                            lay.full_cover = True

                    saved_sparse_fwds = (
                        _swap_h3_sparse_to_dense(blocks[start_blk:end_blk])
                        if "h3_optimizations_runtime" in transformer_options
                        else []
                    )

                    x_mid_act_vid = None
                    try:
                        cur_h = h_act
                        for i in range(start_blk, end_blk):
                            block = blocks[i]
                            with rec.time_prefetch():
                                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                            cur_h = _exec_block(i, block, cur_h, mod_act, rope_act)
                            if i == mid_blk - 1:
                                x_mid_act_vid = cur_h[va : va + K_run].clone()
                    finally:
                        for attn_mod, orig_fwd in saved_sparse_fwds:
                            attn_mod.forward = orig_fwd
                        for lay, old_val in saved_vdn_flags:
                            lay.full_cover = old_val

                    with rec.time_cache():
                        res_act_1x1 = cur_h[va : va + K1] - x_act_vid[:K1]

                        has_banks = (
                            cache.use_liteca_ttc
                            and branch in cache.prev_bank0
                            and branch in cache.prev_bank1
                        )
                        if has_banks:
                            b0 = cache._load_tensor(cache.prev_bank0[branch], device, h.dtype)
                            b1 = cache._load_tensor(cache.prev_bank1[branch], device, h.dtype)
                            ttc_w = cache.liteca.fit_ttc_weights(b0, b1, active_1x1_idx, res_act_1x1)
                            full_res_vid = cache.liteca.predict_residual(b0, b1, ttc_w, h.dtype)
                        else:
                            ttc_w = (1.0, 1.0)
                            full_res_vid = cache._load_tensor(cache.prev_res_vid[branch], device, h.dtype).clone()

                        # Update 2x2 merged tokens: live low-freq residual + cached high-freq detail
                        if M_merge > 0:
                            res_merged = cur_h[va + K1 : va + K_run] - x_act_vid[K1:]
                            child_pred = full_res_vid.index_select(0, merge_child_idx).view(M_merge, 4, h.shape[1])
                            group_mean = child_pred.mean(dim=1, keepdim=True)
                            updated_children = res_merged.unsqueeze(1) + (child_pred - group_mean)
                            full_res_vid.index_copy_(0, merge_child_idx, updated_children.reshape(M_merge * 4, h.shape[1]))

                        # Overwrite 1x1 active tokens with exact live residuals
                        full_res_vid.index_copy_(0, active_1x1_idx, res_act_1x1)

                        h_next = torch.empty_like(h)
                        if va > 0:
                            h_next[:va] = cur_h[:va]
                        h_next[va:vb] = x0_vid + full_res_vid
                        if vb < seq_len:
                            h_next[vb:] = cur_h[va + K_run :]
                        h = h_next

                        cache.prev_x0_vid[branch] = cache._store_tensor(x0_vid)
                        cache.last_step_diff[branch] = rel_diff
                        cache.last_crowd_occ[branch] = crowd_occ
                        cache.consecutive_depth_skips[branch] = 0
                        if has_banks and x_mid_act_vid is not None:
                            b0_new = (b0 * ttc_w[0]) if abs(ttc_w[0] - 1.0) > 1e-3 else b0.clone()
                            b1_new = (b1 * ttc_w[1]) if abs(ttc_w[1] - 1.0) > 1e-3 else b1.clone()
                            b0_new.index_copy_(0, active_1x1_idx, x_mid_act_vid[:K1] - x_act_vid[:K1])
                            b1_new.index_copy_(0, active_1x1_idx, cur_h[va : va + K1] - x_mid_act_vid[:K1])
                            cache.prev_bank0[branch] = cache._store_tensor(b0_new)
                            cache.prev_bank1[branch] = cache._store_tensor(b1_new)
                        else:
                            cache.prev_res_vid[branch] = cache._store_tensor(full_res_vid)
                        cache.consecutive_pruned[branch] = consec + 1

                    cache.pruned_steps_count += 1
                    cache.total_vid_tokens_full += L_vid
                    cache.total_vid_tokens_run += K_run
                    if cache.verbose:
                        _LOG.info(
                            "[H3TokenMotionCache] step %d/%d | PRUNED %d/%d video tokens (%.1f%%, 1x1=%d, 2x2=%d) "
                            "| ttc=(%.2f,%.2f) | occ=%.2f | bg_motion=%.4f | step_diff=%.4f",
                            step_idx,
                            total_steps,
                            K_run,
                            L_vid,
                            (K_run / float(L_vid)) * 100.0,
                            K1,
                            M_merge,
                            ttc_w[0],
                            ttc_w[1],
                            crowd_occ,
                            bg_motion,
                            rel_diff,
                        )

            if not can_depth_skip and not did_prune:
                x_mid_vid = None
                h_before_skip = None
                h_after_skip = None
                for i in range(start_blk, end_blk):
                    if i == skip_start and cache.depth_skip_enabled and can_prune_layout:
                        h_before_skip = h.clone()
                    block = blocks[i]
                    with rec.time_prefetch():
                        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    h = _exec_block(i, block, h, mod_segments, rope_freqs)
                    if i == mid_blk - 1 and video_seg is not None and can_prune_layout:
                        x_mid_vid = h[va:vb].clone()
                    if i == skip_end - 1 and h_before_skip is not None:
                        h_after_skip = h.clone()

                if x0_vid is not None and can_prune_layout:
                    with rec.time_cache():
                        cache.prev_x0_vid[branch] = cache._store_tensor(x0_vid)
                        if cache.use_liteca_ttc and x_mid_vid is not None:
                            cache.prev_bank0[branch] = cache._store_tensor(x_mid_vid - x0_vid)
                            cache.prev_bank1[branch] = cache._store_tensor(h[va:vb] - x_mid_vid)
                        else:
                            full_res_vid = h[va:vb] - x0_vid
                            cache.prev_res_vid[branch] = cache._store_tensor(full_res_vid)
                        if h_before_skip is not None and h_after_skip is not None:
                            cache.prev_prefix_res_vid[branch] = cache._store_tensor(h_before_skip[va:vb] - x0_vid)
                            cache.prev_skip_res_full[branch] = cache._store_tensor(h_after_skip - h_before_skip)
                        cache.consecutive_pruned[branch] = 0
                        cache.consecutive_depth_skips[branch] = 0
                    cache.full_steps_count += 1
                    cache.total_vid_tokens_full += L_vid
                    cache.total_vid_tokens_run += L_vid
                    if cache.verbose:
                        _LOG.info(
                            "[H3TokenMotionCache] step %d/%d | %s 100%% (%d video tokens, %d non-video)",
                            step_idx,
                            total_steps,
                            step_phase,
                            L_vid,
                            seq_len - L_vid,
                        )

            # ------------------------------------------------------------------
            # Phase 3: Tail full-token blocks [end_blk .. num_blocks - 1]
            # ------------------------------------------------------------------
            for i in range(end_blk, num_blocks):
                block = blocks[i]
                with rec.time_prefetch():
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                h = _exec_block(i, block, h, mod_segments, rope_freqs)

            with rec.time_prefetch():
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

        cache.profiler.record(
            rec.finalize(
                step_idx=step_idx,
                total_steps=total_steps,
                phase=step_phase,
                active_vid_tokens=active_vid_count,
                total_vid_tokens=L_vid,
                non_vid_tokens=seq_len - L_vid,
            )
        )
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

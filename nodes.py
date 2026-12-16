"""ComfyUI node definitions for MiniMax H3 Token-Level Motion Caching."""

from .motion_cache import TokenMotionCache, apply_token_motion_cache


class ApplyH3TokenMotionCache:
    """Apply Token-Level Motion Caching to a MiniMax H3 (or VDN-H3) MODEL."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable or bypass Token-Level Motion Caching (handy for A/B speed/quality tests).",
                }),
                "keep_ratio": ("FLOAT", {
                    "default": 0.60,
                    "min": 0.10,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Fraction of video tokens kept active in middle DiT blocks during pruning steps (0.55-0.65 recommended for 8-step VDN).",
                }),
                "warmup_steps": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 50,
                    "step": 1,
                    "tooltip": "Initial steps run at 100% tokens to establish layout, lighting, and motion trajectory (2 recommended for 8 steps).",
                }),
                "cooldown_steps": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 50,
                    "step": 1,
                    "tooltip": "Final steps run at 100% tokens to refine fine background details and eliminate seams (2 recommended for 8 steps).",
                }),
                "dilate_spatial": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Apply MaxPool3d(1, 3, 3) spatial dilation on the motion map to protect edges of moving objects.",
                }),
                "adaptive_pan_threshold": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.00,
                    "max": 2.00,
                    "step": 0.05,
                    "tooltip": "Inter-frame background motion threshold (35th percentile across frame) above which keep_ratio smoothly boosts toward pan_keep_ratio (0.95 = calibrated default; 0.0 disables).",
                }),
                "pan_keep_ratio": ("FLOAT", {
                    "default": 0.80,
                    "min": 0.10,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Boosted keep_ratio used automatically on steps with heavy camera pan/shake.",
                }),
            },
            "optional": {
                "start_block": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 20,
                    "step": 1,
                    "tooltip": "Number of leading DiT blocks run at 100% tokens (default 1 = Block 0 only).",
                }),
                "end_block_offset": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 20,
                    "step": 1,
                    "tooltip": "Number of trailing DiT blocks run at 100% tokens to blend seams (default 2 = last 2 blocks).",
                }),
                "pruning_mode": (["spatial_tube", "hybrid_merge", "per_frame", "global_3d"], {
                    "default": "spatial_tube",
                    "tooltip": "spatial_tube: keeps identical (y, x) patches across all T frames. hybrid_merge: keeps top 1x1 tokens + 2x2-merges warm/crowd tokens so faces stay in Attention K/V. per_frame / global_3d: legacy modes.",
                }),
                "max_consecutive_prune": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 20,
                    "step": 1,
                    "tooltip": "Insert a full-token refresh step after this many consecutive pruned steps (prevents stale residual drift/flicker in 8-step VDN; 0 = never refresh).",
                }),
                "anchor_stride": ("INT", {
                    "default": 3,
                    "min": 0,
                    "max": 8,
                    "step": 1,
                    "tooltip": "Uniform 2D spatial anchor grid stride kept active inside the keep_ratio budget to prevent wall/perspective warping on moving cameras (3 = ~11% anchors, 0 = off).",
                }),
                "shot_cut_factor": ("FLOAT", {
                    "default": 1.6,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.1,
                    "tooltip": "Auto-split multi-shot videos when inter-frame delta exceeds this multiple of median delta, running spatial_tube independently per shot (0.0 = off).",
                }),
                "cache_device": (["gpu", "cpu"], {
                    "default": "gpu",
                    "tooltip": "Where to store the two cached video-token tensors (~200-400 MB total). Use 'cpu' only if VRAM is extremely tight.",
                }),
                "verbose": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Log per-step active token counts, relative motion diff, and total sampling time.",
                }),
                "use_liteca_ttc": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Phase 1: Use 2-band LiteCa residual + live anchor Test-Time Correction (TTC) instead of raw previous residual.",
                }),
                "merge_ratio": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.00,
                    "max": 0.80,
                    "step": 0.05,
                    "tooltip": "Fraction of video tiles merged 2x2 (1/4 token cost) in hybrid_merge mode to preserve crowd/background context.",
                }),
                "crowd_occupancy_threshold": ("FLOAT", {
                    "default": 0.45,
                    "min": 0.00,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Foreground occupancy ratio above which keep_ratio boosts toward crowd_keep_ratio (0.0 = off).",
                }),
                "crowd_keep_ratio": ("FLOAT", {
                    "default": 0.80,
                    "min": 0.10,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Boosted 1x1 keep_ratio for dense multi-person / crowd scenes.",
                }),
                "detail_weight": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.00,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Weight of 3x3 spatial detail variance in saliency (protects stationary faces/hands).",
                }),
                "depth_skip_enabled": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Phase 2 (Turbo LoRA Max Speed): Skip inner middle blocks on low-motion middle steps using live prefix-calibrated scaling.",
                }),
                "depth_skip_start": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 25,
                    "step": 1,
                    "tooltip": "First block index skipped during a DEPTH_SKIP step (blocks 0..start-1 always run).",
                }),
                "depth_skip_end_offset": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 25,
                    "step": 1,
                    "tooltip": "Number of trailing blocks kept active during a DEPTH_SKIP step.",
                }),
                "depth_skip_max_diff": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.05,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Maximum previous step_diff allowed to trigger DEPTH_SKIP.",
                }),
                "max_depth_skips": ("INT", {
                    "default": 1,
                    "min": 0,
                    "max": 10,
                    "step": 1,
                    "tooltip": "Max DEPTH_SKIP steps per run (1 recommended to prevent limb/motion ghosting; 0 = unlimited).",
                }),
                "keep_decay_per_step": ("FLOAT", {
                    "default": 0.00,
                    "min": 0.00,
                    "max": 0.20,
                    "step": 0.01,
                    "tooltip": "Decay keep_ratio per step after warmup (e.g. 0.05 decays 0.60 -> 0.55 -> 0.50).",
                }),
                "tube_window_frames": ("INT", {
                    "default": 15,
                    "min": 0,
                    "max": 60,
                    "step": 5,
                    "tooltip": "Phase 3 (Long Video): Subdivide shots longer than this many latent frames into temporal windows (15 ~ 2s; 0 = off).",
                }),
                "profile_bottleneck": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Phase 0 profiler: measure per-step CUDA time (attn, mlp, adaln) and prefetch/cache overhead, saving JSON to output/.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/minimax_h3"
    DESCRIPTION = (
        "Accelerates MiniMax H3 (including 8-step VDN-H3) by pruning static video tokens "
        "in middle DiT blocks while keeping 100% of audio/text/reference tokens and running "
        "Block 0, final block, warmup steps, and cooldown steps at full resolution."
    )

    def apply(
        self,
        model,
        enabled=True,
        keep_ratio=0.60,
        warmup_steps=2,
        cooldown_steps=2,
        dilate_spatial=True,
        adaptive_pan_threshold=0.95,
        pan_keep_ratio=0.80,
        start_block=1,
        end_block_offset=2,
        pruning_mode="spatial_tube",
        max_consecutive_prune=2,
        anchor_stride=3,
        shot_cut_factor=1.6,
        cache_device="gpu",
        verbose=True,
        use_liteca_ttc=True,
        merge_ratio=0.25,
        crowd_occupancy_threshold=0.45,
        crowd_keep_ratio=0.80,
        detail_weight=0.25,
        depth_skip_enabled=False,
        depth_skip_start=10,
        depth_skip_end_offset=10,
        depth_skip_max_diff=0.25,
        max_depth_skips=1,
        keep_decay_per_step=0.0,
        tube_window_frames=15,
        profile_bottleneck=False,
    ):
        from .profiler import is_env_profile_enabled
        prof_active = bool(profile_bottleneck) or is_env_profile_enabled()
        if not enabled or (keep_ratio >= 0.999 and not prof_active):
            return (model,)

        cache = TokenMotionCache(
            keep_ratio=keep_ratio,
            warmup_steps=warmup_steps,
            cooldown_steps=cooldown_steps,
            start_block=start_block,
            end_block_offset=end_block_offset,
            dilate_spatial=dilate_spatial,
            pruning_mode=pruning_mode,
            max_consecutive_prune=max_consecutive_prune,
            anchor_stride=anchor_stride,
            shot_cut_factor=shot_cut_factor,
            adaptive_pan_threshold=adaptive_pan_threshold,
            pan_keep_ratio=pan_keep_ratio,
            cache_device=cache_device,
            verbose=verbose,
            use_liteca_ttc=use_liteca_ttc,
            merge_ratio=merge_ratio,
            crowd_occupancy_threshold=crowd_occupancy_threshold,
            crowd_keep_ratio=crowd_keep_ratio,
            detail_weight=detail_weight,
            depth_skip_enabled=depth_skip_enabled,
            depth_skip_start=depth_skip_start,
            depth_skip_end_offset=depth_skip_end_offset,
            depth_skip_max_diff=depth_skip_max_diff,
            max_depth_skips=max_depth_skips,
            keep_decay_per_step=keep_decay_per_step,
            tube_window_frames=tube_window_frames,
            profile_bottleneck=profile_bottleneck,
        )
        return (apply_token_motion_cache(model, cache),)


NODE_CLASS_MAPPINGS = {
    "ApplyH3TokenMotionCache": ApplyH3TokenMotionCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ApplyH3TokenMotionCache": "MiniMax H3 Token Motion Cache",
}

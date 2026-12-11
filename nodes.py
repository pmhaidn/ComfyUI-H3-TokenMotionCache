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
                "pruning_mode": (["spatial_tube", "per_frame", "global_3d"], {
                    "default": "spatial_tube",
                    "tooltip": "spatial_tube: keeps identical (y, x) patches across all T frames (best temporal stability, zero flicker). per_frame: fixed top-K per frame. global_3d: top-K across entire 3D volume.",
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
                    "tooltip": "Where to store the cached video-token tensors (~200-600 MB total). Use 'cpu' only if VRAM is extremely tight.",
                }),
                "static_motion_threshold": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.00,
                    "max": 2.00,
                    "step": 0.05,
                    "tooltip": "Inter-frame background motion threshold below which keep_ratio smoothly lowers toward static_keep_ratio (0.0 disables; typical tripod bg_motion is ~0.90-1.10).",
                }),
                "static_keep_ratio": ("FLOAT", {
                    "default": 0.45,
                    "min": 0.10,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Lower keep_ratio used automatically on calm/tripod steps when bg_motion < static_motion_threshold.",
                }),
                "taylor_lambda": ("FLOAT", {
                    "default": 0.35,
                    "min": 0.00,
                    "max": 1.00,
                    "step": 0.05,
                    "tooltip": "Damped 1st-order Taylor extrapolation weight for static video tokens (0.0 = zero-order hold, 0.3-0.5 recommended).",
                }),
                "verbose": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Log per-step active token counts, relative motion diff, and total sampling time.",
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
        static_motion_threshold=0.0,
        static_keep_ratio=0.45,
        taylor_lambda=0.35,
        verbose=True,
    ):
        if not enabled or keep_ratio >= 0.999:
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
            static_motion_threshold=static_motion_threshold,
            static_keep_ratio=static_keep_ratio,
            taylor_lambda=taylor_lambda,
            cache_device=cache_device,
            verbose=verbose,
        )
        return (apply_token_motion_cache(model, cache),)


NODE_CLASS_MAPPINGS = {
    "ApplyH3TokenMotionCache": ApplyH3TokenMotionCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ApplyH3TokenMotionCache": "MiniMax H3 Token Motion Cache",
}

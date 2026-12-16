"""Phase 0 Bottleneck Profiler for MiniMax H3 TokenMotionCache.

Measures per-step breakdown of:
- prefetch_wall_ms: CPU/H2D staging time in comfy.model_prefetch.prefetch_queue_pop
- adaln_cuda_ms: GPU time in block.adaln_proj
- attn_cuda_ms: GPU time in block.attn (QKV + RoPE + Attention + OutProj)
- mlp_cuda_ms: GPU time in block.mlp
- cache_wall_ms: salience, gather, scatter, mod_segments compaction, tensor store/load
- total_wall_ms & total_cuda_ms
- peak_vram_mb

Zero overhead when disabled (enabled via H3_TMC_PROFILE=1 or profile_bottleneck=True).
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

_LOG = logging.getLogger("comfy.h3_token_motion_cache.profiler")


def is_env_profile_enabled() -> bool:
    return os.environ.get("H3_TMC_PROFILE", "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class StepProfile:
    step_idx: int
    total_steps: int
    phase: str
    active_vid_tokens: int
    total_vid_tokens: int
    non_vid_tokens: int
    wall_ms: float = 0.0
    cuda_ms: float = 0.0
    prefetch_wall_ms: float = 0.0
    cache_wall_ms: float = 0.0
    adaln_cuda_ms: float = 0.0
    attn_cuda_ms: float = 0.0
    mlp_cuda_ms: float = 0.0
    other_cuda_ms: float = 0.0
    peak_vram_mb: float = 0.0


class StepRecorder:
    """Collects CUDA Event pairs and wall-clock timers for a single _run_blocks call."""

    def __init__(self, device: torch.device, active: bool):
        self.active = active and (device.type == "cuda") and torch.cuda.is_available()
        self.device = device
        self.wall_start: float = time.perf_counter()
        self.prefetch_wall_ms: float = 0.0
        self.cache_wall_ms: float = 0.0
        self._events: Dict[str, List[Tuple[torch.cuda.Event, torch.cuda.Event]]] = {
            "adaln": [],
            "attn": [],
            "mlp": [],
        }
        self._step_start_ev: Optional[torch.cuda.Event] = None
        self._step_end_ev: Optional[torch.cuda.Event] = None
        if self.active:
            torch.cuda.reset_peak_memory_stats(self.device)
            self._step_start_ev = torch.cuda.Event(enable_timing=True)
            self._step_end_ev = torch.cuda.Event(enable_timing=True)
            self._step_start_ev.record()

    @contextmanager
    def time_prefetch(self):
        if not self.active:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.prefetch_wall_ms += (time.perf_counter() - t0) * 1000.0

    @contextmanager
    def time_cache(self):
        if not self.active:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.cache_wall_ms += (time.perf_counter() - t0) * 1000.0

    @contextmanager
    def instrument_blocks(self, blocks: list):
        """Temporarily wrap adaln_proj, attn, mlp forwards with CUDA events."""
        if not self.active:
            yield
            return

        saved: List[Tuple[Any, Any]] = []

        def _wrap_module(mod: Any, bucket: str):
            if mod is None or not hasattr(mod, "forward"):
                return
            orig_fwd = mod.forward
            saved.append((mod, orig_fwd))
            events_list = self._events[bucket]

            def wrapped_fwd(*args, **kwargs):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                try:
                    return orig_fwd(*args, **kwargs)
                finally:
                    ev_e.record()
                    events_list.append((ev_s, ev_e))

            mod.forward = wrapped_fwd

        for blk in blocks:
            _wrap_module(getattr(blk, "adaln_proj", None), "adaln")
            _wrap_module(getattr(blk, "attn", None), "attn")
            _wrap_module(getattr(blk, "mlp", None), "mlp")

        try:
            yield
        finally:
            for mod, orig_fwd in saved:
                mod.forward = orig_fwd

    def finalize(
        self,
        *,
        step_idx: int,
        total_steps: int,
        phase: str,
        active_vid_tokens: int,
        total_vid_tokens: int,
        non_vid_tokens: int,
    ) -> Optional[StepProfile]:
        if not self.active:
            return None
        assert self._step_end_ev is not None and self._step_start_ev is not None
        self._step_end_ev.record()
        torch.cuda.synchronize(self.device)
        wall_ms = (time.perf_counter() - self.wall_start) * 1000.0
        cuda_ms = float(self._step_start_ev.elapsed_time(self._step_end_ev))

        def _sum_bucket(name: str) -> float:
            return float(sum(s.elapsed_time(e) for s, e in self._events[name]))

        adaln_ms = _sum_bucket("adaln")
        attn_ms = _sum_bucket("attn")
        mlp_ms = _sum_bucket("mlp")
        other_ms = max(0.0, cuda_ms - (adaln_ms + attn_ms + mlp_ms))
        peak_mb = float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)

        return StepProfile(
            step_idx=step_idx,
            total_steps=total_steps,
            phase=phase,
            active_vid_tokens=active_vid_tokens,
            total_vid_tokens=total_vid_tokens,
            non_vid_tokens=non_vid_tokens,
            wall_ms=wall_ms,
            cuda_ms=cuda_ms,
            prefetch_wall_ms=self.prefetch_wall_ms,
            cache_wall_ms=self.cache_wall_ms,
            adaln_cuda_ms=adaln_ms,
            attn_cuda_ms=attn_ms,
            mlp_cuda_ms=mlp_ms,
            other_cuda_ms=other_ms,
            peak_vram_mb=peak_mb,
        )


class RunProfiler:
    """Aggregates StepProfile records across a full sampling run and emits summary."""

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled) or is_env_profile_enabled()
        self.steps: List[StepProfile] = []

    def reset(self) -> None:
        self.steps.clear()

    def start_step(self, device: torch.device) -> StepRecorder:
        return StepRecorder(device, active=self.enabled)

    def record(self, prof: Optional[StepProfile]) -> None:
        if prof is not None:
            self.steps.append(prof)

    def log_summary(self) -> Optional[str]:
        if not self.enabled or not self.steps:
            return None

        full_steps = [s for s in self.steps if s.phase != "PRUNED"]
        pruned_steps = [s for s in self.steps if s.phase == "PRUNED"]

        def _avg(items: List[StepProfile], attr: str) -> float:
            return sum(getattr(x, attr) for x in items) / len(items) if items else 0.0

        lines = [
            "[H3TMC-Profiler] ================= PHASE 0 BOTTLENECK SUMMARY =================",
            "[H3TMC-Profiler] step | phase    | vid_tok (pct)    | wall_ms | cuda_ms | prefetch | attn_ms | mlp_ms  | adaln   | cache_ms | vram_MB",
        ]
        for s in self.steps:
            pct = (s.active_vid_tokens / s.total_vid_tokens * 100.0) if s.total_vid_tokens > 0 else 100.0
            lines.append(
                f"[H3TMC-Profiler] {s.step_idx:4d} | {s.phase:<8s} | "
                f"{s.active_vid_tokens:6d} ({pct:5.1f}%) | "
                f"{s.wall_ms:7.1f} | {s.cuda_ms:7.1f} | {s.prefetch_wall_ms:8.1f} | "
                f"{s.attn_cuda_ms:7.1f} | {s.mlp_cuda_ms:7.1f} | {s.adaln_cuda_ms:7.1f} | "
                f"{s.cache_wall_ms:8.1f} | {s.peak_vram_mb:7.0f}"
            )

        for label, group in (("FULL_AVG", full_steps), ("PRUNED_AVG", pruned_steps)):
            if not group:
                continue
            w = _avg(group, "wall_ms")
            c = _avg(group, "cuda_ms")
            pf = _avg(group, "prefetch_wall_ms")
            at = _avg(group, "attn_cuda_ms")
            ml = _avg(group, "mlp_cuda_ms")
            ad = _avg(group, "adaln_cuda_ms")
            ca = _avg(group, "cache_wall_ms")
            ot = _avg(group, "other_cuda_ms")
            denom = max(w, 1e-6)
            lines.append(
                f"[H3TMC-Profiler] {label:<10s} (n={len(group)}): "
                f"wall={w:.1f}ms | cuda={c:.1f}ms | "
                f"prefetch={pf:.1f}ms ({pf/denom*100:.1f}%) | "
                f"attn={at:.1f}ms ({at/denom*100:.1f}%) | "
                f"mlp={ml:.1f}ms ({ml/denom*100:.1f}%) | "
                f"adaln={ad:.1f}ms ({ad/denom*100:.1f}%) | "
                f"other_cuda={ot:.1f}ms | cache={ca:.1f}ms"
            )

        if full_steps and pruned_steps:
            fw = _avg(full_steps, "wall_ms")
            pw = _avg(pruned_steps, "wall_ms")
            fa = _avg(full_steps, "attn_cuda_ms")
            pa = _avg(pruned_steps, "attn_cuda_ms")
            fm = _avg(full_steps, "mlp_cuda_ms")
            pm = _avg(pruned_steps, "mlp_cuda_ms")
            lines.append(
                f"[H3TMC-Profiler] Step Speedup: wall={fw/max(pw,1e-6):.2f}x | "
                f"attn={fa/max(pa,1e-6):.2f}x | mlp={fm/max(pm,1e-6):.2f}x"
            )
        lines.append("[H3TMC-Profiler] ==============================================================")

        for ln in lines:
            _LOG.info(ln)

        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "output")
        try:
            os.makedirs(out_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(out_dir, f"h3_tmc_profile_{ts}.json")
            payload = {
                "timestamp": ts,
                "steps": [asdict(s) for s in self.steps],
                "summary": {
                    "full_count": len(full_steps),
                    "pruned_count": len(pruned_steps),
                    "full_avg_wall_ms": _avg(full_steps, "wall_ms"),
                    "pruned_avg_wall_ms": _avg(pruned_steps, "wall_ms"),
                    "full_avg_prefetch_ms": _avg(full_steps, "prefetch_wall_ms"),
                    "pruned_avg_prefetch_ms": _avg(pruned_steps, "prefetch_wall_ms"),
                    "full_avg_attn_ms": _avg(full_steps, "attn_cuda_ms"),
                    "pruned_avg_attn_ms": _avg(pruned_steps, "attn_cuda_ms"),
                    "full_avg_mlp_ms": _avg(full_steps, "mlp_cuda_ms"),
                    "pruned_avg_mlp_ms": _avg(pruned_steps, "mlp_cuda_ms"),
                },
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            _LOG.info("[H3TMC-Profiler] Saved profile JSON -> %s", out_path)
            return out_path
        except Exception as exc:
            _LOG.warning("[H3TMC-Profiler] Failed to write JSON report: %s", exc)
            return None

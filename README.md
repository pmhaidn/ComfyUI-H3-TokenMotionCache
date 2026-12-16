# ComfyUI-H3-TokenMotionCache

**Token-Level Motion Caching** for **MiniMax H3** in ComfyUI — accelerating **8-step VDN-H3** (and **Turbo LoRA**) without skipping a single denoising step.

---

## Why Token-Level Motion Caching?

In distilled 8-step video diffusion (such as **VDN-H3** or **Turbo LoRA**), step-skipping caches (EasyCache / TeaCache) easily break the denoising trajectory because every step covers a large $\Delta\sigma$ jump.

Instead of skipping steps, **Token-Level Motion Caching** executes **all 8 steps** while pruning redundant static background video tokens inside the heavy middle DiT blocks (`blocks[1 ... N-3]`):

- **Zero step skipping** — preserves the full 8-step denoising trajectory.
- **100% non-video tokens preserved** — `text`, `audio`, `ref_img`, `ref_audio`, and `cond` tokens are **never pruned**, keeping audio sync and `ref2va` character identity intact.
- **Shot-Aware Spatial Tube Pruning (`spatial_tube`)** — keeps a temporally consistent 2D spatial mask `(H, W)` across all frames within each detected shot so latent keyframes (`FRAME_PER_TOKEN = (1, 4, 4, 4, 4)`) are never starved and frame-to-frame flicker is eliminated.
- **Sparse Geometric Anchor Grid (`anchor_stride = 3`)** — reserves a uniform 2D scaffolding grid (~11% of tokens inside the `keep_ratio` budget) so walls, horizons, and perspective stay straight even under camera shake or panning.
- **Periodic Full-Token Refresh (`max_consecutive_prune = 2`)** — inserts a mid-trajectory 100% refresh step (Step 4) so static residuals never go stale across large $\Delta\sigma$ jumps.
- **Quality-First 2-Step Cooldown (`cooldown_steps = 2`)** — runs both Step 6 and Step 7 at 100% full tokens to eliminate fine-detail background noise (glassware, chrome reflections, brick textures).
- **Compatible with `ComfyUI-VDN-H3` & `H3MemoryOptimization`** — automatically handles VDN's `VDNLayout.full_cover` on pruned middle blocks and avoids in-place tensor aliasing with `H3MemoryOptimization`.

---

## Architecture Overview (Default 8-Step Quality-First Schedule)

| Step | Phase | Active Video Tokens | Role |
| :---: | :---: | :---: | --- |
| **0 – 1** | **Warmup** | `100%` | Establish global composition, lighting, and motion trajectory; populate initial residual cache. |
| **2 – 3** | **Motion Pruning** | `64% – 73%` *(depending on `keep_ratio` & `bg_motion`)* | Run middle blocks (`blocks[1..47]`) on top-K active spatial tubes + sparse geometric anchors. |
| **4** | **Mid-Refresh** | `100%` | Re-sync all static tokens and refresh cached residuals to the current $\sigma$. |
| **5** | **Motion Pruning** | `60% – 70%` | Prune static background tokens using fresh Step-4 residuals. |
| **6 – 7** | **2-Step Cooldown** | `100%` | Two full-token refinement steps to sharpen fine background textures and eliminate seams/noise. |

---

## Installation

### Option 1: ComfyUI Registry / `comfy-cli`
```bash
comfy node registry-install comfyui-h3-tokenmotioncache
```

### Option 2: Manual / Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/pmhaidn/ComfyUI-H3-TokenMotionCache.git
```

Restart ComfyUI. The node appears under **`model_patches/minimax_h3`** as **`MiniMax H3 Token Motion Cache`** (`ApplyH3TokenMotionCache`).

> **Note for ComfyUI Dynamic VRAM / Compiler users:** When combining `ComfyUI-VDN-H3` with custom block/attention patches on recent ComfyUI builds, launch ComfyUI with `--disable-comfy-compiler` to avoid `aimdo memory compile error`.

---

## Node Parameters

Place **`MiniMax H3 Token Motion Cache`** in your `MODEL` chain right after `ApplyVDNH3Advanced` / `MiniMaxH3TurboLoRA` / `LoraLoaderModelOnly` / `H3MemoryOptimization` and before `BasicGuider` & `BasicScheduler`.

### Sample Workflows

Download and drag-and-drop into ComfyUI:
- **[`workflows/minimax_h3_turbo_token_motion_cache_hard_scene.json`](workflows/minimax_h3_turbo_token_motion_cache_hard_scene.json)** — Exact 1.0 MP (`1184×896`, 73 frames) Suite 2 Hard Scene benchmark workflow (`MiniMaxH3HybridLoader` + `LoraLoaderModelOnly` + `H3MemoryOptimization` + `MiniMaxH3UnifiedToVideo` + `MiniMax H3 Token Motion Cache`).
- **[`workflows/minimax_h3_turbo_liteca_phase2_max_speed.json`](workflows/minimax_h3_turbo_liteca_phase2_max_speed.json)** — 8-step Turbo workflow using LiteCa TTC + `hybrid_merge` + `depth_skip` for maximum speed.
- **[`workflows/minimax_h3_turbo_liteca_sparse_highres.json`](workflows/minimax_h3_turbo_liteca_sparse_highres.json)** — High-res / long-video sample workflow (`tube_window_frames = 15`).

| Parameter | Default | Description |
| --- | :---: | --- |
| `enabled` | `True` | Toggle caching on/off for quick A/B comparisons. |
| `keep_ratio` | `0.60` | Base fraction of video tokens kept active on pruned steps (`0.55–0.60` for static scenes; `0.65–0.70` for fast moving-camera scenes). |
| `warmup_steps` | `2` | Initial 100% full-token steps. |
| `cooldown_steps` | `2` | Final 100% full-token steps (`2` = clean fine background details & zero ghosting; `1` = faster). |
| `dilate_spatial` | `True` | Applies `MaxPool3d(1, 3, 3)` dilation to protect edges of moving subjects. |
| `pruning_mode` | `spatial_tube` | `spatial_tube` (cleanest edges), `hybrid_merge` (top 1×1 + 2×2-merged crowd/background context), `per_frame`, or `global_3d`. |
| `max_consecutive_prune` | `2` | Forces a 100% refresh step after this many consecutive pruned steps (`0` = off). |
| `anchor_stride` | `3` | Uniform 2D geometric anchor grid stride (~11% anchors inside `keep_ratio`) to prevent wall/perspective warping (`0` = off). |
| `shot_cut_factor` | `1.6` | Auto-splits multi-shot sequences when inter-frame delta exceeds this multiple of median delta (`0.0` = off). |
| `adaptive_pan_threshold` | `0.95` | Inter-frame background motion threshold (35th percentile) above which `keep_ratio` smoothly ramps toward `pan_keep_ratio` (`0.0` = off). |
| `pan_keep_ratio` | `0.80` | Boosted `keep_ratio` for heavy camera pan / early noisy steps. |
| `start_block` / `end_block_offset` | `1` / `2` | Number of leading/trailing DiT blocks kept at 100% tokens. |
| `cache_device` | `gpu` | Store cached `prev_x0` & `prev_residual` on `gpu` (~200–400 MB) or `cpu`. |
| `use_liteca_ttc` | `True` | Use 2-band LiteCa residual + live anchor Test-Time Correction (TTC) instead of raw previous-step residual. |
| `merge_ratio` | `0.25` | Fraction of tiles merged 2×2 (1/4 token cost) in `hybrid_merge` mode to preserve crowd/background context. |
| `crowd_occupancy_threshold` | `0.45` | Foreground occupancy ratio above which `keep_ratio` boosts toward `crowd_keep_ratio` (`0.0` = off). |
| `crowd_keep_ratio` | `0.80` | Boosted 1×1 `keep_ratio` for dense multi-person / crowd scenes. |
| `detail_weight` | `0.25` | Weight of 3×3 spatial detail variance in saliency (protects stationary faces/hands). |
| `depth_skip_enabled` | `False` | Skip middle DiT blocks (`depth_skip_start`..`N-depth_skip_end_offset`) on low-motion steps using live prefix-calibrated scaling. |
| `depth_skip_start` / `depth_skip_end_offset` | `10` / `10` | Block range preserved at start/end during a `DEPTH_SKIP` step. |
| `depth_skip_max_diff` | `0.25` | Maximum previous `step_diff` allowed to trigger `DEPTH_SKIP`. |
| `max_depth_skips` | `1` | Max `DEPTH_SKIP` steps per run (`1` recommended to prevent limb/motion ghosting; `0` = unlimited). |
| `keep_decay_per_step` | `0.00` | Decay `keep_ratio` per step after warmup (e.g. `0.05` decays `0.60 -> 0.55 -> 0.50`). |
| `tube_window_frames` | `15` | Subdivide shots longer than this many latent frames into temporal windows (`15` ≈ 2s; `0` = off). |
| `profile_bottleneck` | `False` | Measure per-step CUDA time (`attn`, `mlp`, `adaln`) and cache overhead, saving JSON to `output/`. |

---

## Recommended Configurations

| Use Case | Recommended Settings | Notes |
| --- | --- | --- |
| **8-Step Turbo / VDN — Balanced (Recommended Default)** | `warmup_steps=2`, `cooldown_steps=2`, `keep_ratio=0.60`, `max_consecutive_prune=2`, `use_liteca_ttc=True`, `dilate_spatial=True`, `pruning_mode="hybrid_merge"` (`merge_ratio=0.25`), `depth_skip_enabled=False` | Sweet spot for speed + clean edges/hands without ghosting. Switch `pruning_mode` to `"spatial_tube"` for ultra-fast limb motion. |
| **8-Step Turbo — Dense Crowd / Fast Action** | `keep_ratio=0.65`, `crowd_occupancy_threshold=0.45`, `crowd_keep_ratio=0.80`, `detail_weight=0.35`, `pruning_mode="spatial_tube"` (or `hybrid_merge` with `merge_ratio=0.15`), `depth_skip_enabled=False` | Prevents face/limb blurring and ghosting in multi-person or fast-motion shots. |
| **8-Step Turbo — Max Speed (Static / Slow Camera)** | `keep_ratio=0.55`, `pruning_mode="hybrid_merge"` (`merge_ratio=0.25`), `depth_skip_enabled=True`, `max_depth_skips=1`, `depth_skip_start=10`, `depth_skip_end_offset=10` | Adds 1 calibrated middle-block skip on low-motion steps for maximum speedup. |
| **6-Step Turbo** | `enabled=False` *(recommended)* — or `warmup_steps=3`, `cooldown_steps=2`, `max_consecutive_prune=1`, `keep_ratio=0.75–0.80`, `depth_skip_enabled=False` | At 6 steps, $\Delta\sigma$ per step is very large; pruning only 1 middle step saves ~3–4% while risking ghosting. **8 steps + Motion Cache** is generally a better speed/quality trade-off. |
| **High-Res / Long Video (≥ 1.0 MP or ≥ 5s)** | `tube_window_frames=15`, `cache_device="gpu"`, `H3MemoryOptimization` with **Sparse Attention OFF** | Do **not** enable `H3 Sparse Attention` (`kitchen_sparse`) together with `TokenMotionCache` — token pruning dynamically alters sequence length and will trigger a sequence mismatch error. |

---

## Benchmarks

All benchmarks were executed on ComfyUI (Windows, `SageAttention`, `H3MemoryOptimization`, default `ApplyVDNH3Advanced` with `window_chunk=5`, `turbo_strength=1.0`, `fast_kernels=False`), **`73 frames` (`3.04s` @ 24 fps)**, **`8 steps`** (`euler / beta`), fixed seed **`98`**, pure T2VA (no reference images, no extra content LoRAs).

### Suite 1 — Easy Static-Camera Scene (`keep_ratio = 0.60`, `1024×768` 4:3, `16,896` Video Tokens)

*Barista pouring latte art with a locked-off tripod camera, fine architectural shelf/tile lines, and rising steam.*

**Side-by-Side Video Previews:**

- **VDN-H3 (Baseline vs. Motion Cache `0.60`)** — [Download / Watch Full Side-by-Side MP4](assets/videos/suite1_easy_vdn_compare.mp4):

![Suite 1 VDN Side-by-Side Animated Preview](assets/suite1_easy_vdn_compare.webp)

- **Turbo LoRA (Baseline vs. Motion Cache `0.60`)** — [Download / Watch Full Side-by-Side MP4](assets/videos/suite1_easy_turbo_compare.mp4):

![Suite 1 Turbo Side-by-Side Animated Preview](assets/suite1_easy_turbo_compare.webp)

| Configuration | Pruned Step Speed | 8-Step Sampling | Speedup vs Same-Branch Baseline | Total Execution (incl. VAE) | Temporal Smoothness `ftf` (mean / max) | PSNR vs Baseline | Sample Video |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turbo LoRA** (`100%`) | `11.83 s/it` *(full)* | `94.6s` | 1.00× | — *(cold load)* | `2.44` / `5.78` | — | [MP4](assets/videos/suite1_easy_turbo_base.mp4) |
| **Turbo LoRA + Motion Cache (`0.60`)** | `~9.1 s/it` | **`87.1s`** (`10.94 s/it`) | **1.09× (-7.9%)** | **`98.2s`** | `2.56` / `6.06` | `15.53 dB` | [MP4](assets/videos/suite1_easy_turbo_mc060.mp4) |
| **VDN Default** (`100%`) | `18.47 s/it` *(full)* | `147.8s` | 1.00× | `184.5s` | `2.61` / `6.69` | — | [MP4](assets/videos/suite1_easy_vdn_base.mp4) |
| **VDN Default + Motion Cache (`0.60`)** | **`8.6–9.1 s/it`** *(2.1×/step)* | **`120.5s`** (`15.06 s/it`) | **1.23× (-18.5%)** | **`131.4s`** | `2.66` / **`6.08`** | **`17.49 dB`** | [MP4](assets/videos/suite1_easy_vdn_mc060.mp4) |

*Rows (top to bottom): `Turbo Base`, `Turbo + MC (0.60)`, `VDN Base`, `VDN + MC (0.60)` across Frames `0, 14, 28, 42, 56, 72`:*

![Suite 1 Easy Static Benchmark](assets/benchmark_easy_060.png)

*1:1 zoomed background & chrome reflection crop (`Top: Turbo Base | Turbo + MC 0.60`, `Bottom: VDN Base | VDN + MC 0.60`):*

![Suite 1 Easy 1:1 Crop](assets/benchmark_easy_060_crop.png)

---

### Suite 2 — Hard 3-Shot Moving-Camera Action (`1.0 MP`, `keep_ratio = 0.60`, `1184×896` 4:3, `22,792` Video Tokens)

*High-motion 3-shot urban combat (`0s / 1s / 2s` hard cuts, camera shake, brick alley perspective lines, rapid strikes), using `MiniMaxH3HybridLoader` with `overlay_preset = block_range_adaln`.*

**Side-by-Side Video Previews:**

- **VDN-H3 (Baseline vs. Motion Cache `0.60`)** — [Download / Watch Full Side-by-Side MP4](assets/videos/suite2_hard_1mp_vdn_compare.mp4):

![Suite 2 VDN Side-by-Side Animated Preview](assets/suite2_hard_1mp_vdn_compare.webp)

- **Turbo LoRA (Baseline vs. Motion Cache `0.60`)** — [Download / Watch Full Side-by-Side MP4](assets/videos/suite2_hard_1mp_turbo_compare.mp4):

![Suite 2 Turbo Side-by-Side Animated Preview](assets/suite2_hard_1mp_turbo_compare.webp)

| Configuration | Pruned Step Speed | 8-Step Sampling | Speedup vs Same-Branch Baseline | Total Execution (incl. VAE) | Temporal Smoothness `ftf` (mean / p95 / max) | PSNR vs Baseline | Sample Video |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turbo LoRA** (`100%`) | `16.76 s/it` *(full)* | `134.1s` | 1.00× | `200.3s` | `18.67` / `30.10` / `58.99` | — | [MP4](assets/videos/suite2_hard_1mp_turbo_base.mp4) |
| **Turbo LoRA + Motion Cache (`0.60`)** | `~11.3 s/it` | **`120.0s`** (`15.00 s/it`) | **1.12× (-10.5%)** | **`137.0s`** | **`16.18` / `22.03` / `51.51`** | **`15.06 dB`** | [MP4](assets/videos/suite2_hard_1mp_turbo_mc060.mp4) |
| **VDN Default** (`100%`) | `25.66 s/it` *(full)* | `205.3s` | 1.00× | `222.1s` | `17.28` / `21.57` / `61.16` | — | [MP4](assets/videos/suite2_hard_1mp_vdn_base.mp4) |
| **VDN Default + Motion Cache (`0.60`)** | **`12.20 s/it`** *(2.10×/step)* | **`165.8s`** (`20.73 s/it`) | **1.24× (-19.2%)** | **`185.4s`** | `18.07` / `25.39` / **`57.66`** | `14.66 dB` | [MP4](assets/videos/suite2_hard_1mp_vdn_mc060.mp4) |

*Rows (top to bottom): `Turbo Base`, `Turbo + MC (0.60)`, `VDN Base`, `VDN + MC (0.60)` at `1184×896` across Frames `0, 14, 28, 42, 56, 72`:*

![Suite 2 Hard 1MP 0.60 Benchmark](assets/benchmark_hard_1mp_060.png)

*1:1 zoomed brick-wall & punch crop at Frame 56 (`Top: Turbo Base | Turbo + MC 0.60`, `Bottom: VDN Base | VDN + MC 0.60`):*

![Suite 2 Hard 1MP 0.60 Crop](assets/benchmark_hard_1mp_060_crop.png)

---

### Suite 3 — LiteCa TTC + `hybrid_merge` + `tube_window_frames` (8-Step Turbo, 0.8 MP / 5s & 1.0 MP / 3s)

*Measured end-to-end in ComfyUI (including VAE encode/decode) on RTX 5060 Ti 16 GB (`SageAttention`, `H3MemoryOptimization`, 8-step Turbo):*

| Test Case | Resolution & Length | Baseline End-to-End | LiteCa + Hybrid Merge End-to-End | End-to-End Speedup | PSNR / SSIM vs Baseline | Sharpness Ratio | Temporal `ftf` mean (Base → Opt) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Scene (Barista)** | `0.8 MP` (`121f / 5s`) | `348.7s` *(cold load)* | **`186.4s`** | *(warm ~1.2×–1.4×)* | `16.47 dB` / `0.5995` | `0.894` | `3.62 → 3.32` |
| **Dense Crowd / Multi-Person** | `0.8 MP` (`121f / 5s`) | `221.9s` | **`186.0s`** | **`1.19×`** | `13.92 dB` / `0.4121` | **`0.999`** | `4.41 → 4.53` |
| **Hard 3-Shot Action** | `1.0 MP` (`73f / 3s`) | `154.4s` | **`128.2s`** | **`1.21×`** | `14.15 dB` / `0.4080` | `0.811` | `18.68 → 15.64` |

> **Compatibility Note (`H3 Sparse Attention`):** Keep `H3 Sparse Attention` (`kitchen_sparse`) **disabled** when `ApplyH3TokenMotionCache` is active. Token pruning dynamically changes the active video sequence length across steps, which triggers a `SparseKitchenError` layout sequence mismatch.

---

## Practical Takeaways

1. **Best paired with VDN-H3:** With `cooldown_steps = 2`, individual pruned steps on VDN-H3 run **1.9×–2.1× faster**, yielding **~17%–19% end-to-end sampling speedup** at 73 frames while keeping brick walls straight, chrome/background textures clean, and fast action faces sharp (`keep_ratio = 0.60` for static scenes, `0.70` for heavy moving-camera action).
2. **Spatial Anchors + `spatial_tube` are essential:** Naive global 3D top-K starves MiniMax H3's 1-frame VAE keyframes (`FRAME_PER_TOKEN = (1, 4, 4, 4, 4)`) and causes severe flicker; `spatial_tube` + `anchor_stride = 3` + mid-refresh resolves both flicker and moving-camera wall warping.
3. **Preserves `ref2va` & Audio:** Because non-video segments (`ref_img`, `text`, `audio`) are never pruned, character identity and audio-video alignment remain locked across the entire sequence.

---

## Recent Updates & Commit Info

- **Current working tree (uncommitted local updates on top of `93f7aa3`):**
  - **Phase 0 Profiler (`profiler.py`):** Per-step CUDA timing (`attn`, `mlp`, `adaln`) and cache overhead profiling (`profile_bottleneck`).
  - **Phase 1 — LiteCa Residual + Saliency (`liteca_residual.py`, `saliency.py`):** 2-band low/high-frequency residual caching with live anchor Test-Time Correction (`use_liteca_ttc`), 3×3 detail-variance saliency (`detail_weight`), crowd occupancy auto-boost (`crowd_occupancy_threshold`, `crowd_keep_ratio`), and `hybrid_merge` (top 1×1 + 2×2-merged context tiles via `merge_ratio`).
  - **Phase 2 — Calibrated Depth Skip (`depth_skip.py`):** Optional middle-block skip on low-motion steps (`depth_skip_enabled`, `depth_skip_start`, `depth_skip_end_offset`, `depth_skip_max_diff`, `max_depth_skips`, `keep_decay_per_step`).
  - **Phase 3 — Long-Video Temporal Windowing:** Shot-aware windowing (`tube_window_frames = 15`) for long clips and high-res workflows.
- **Latest git commits:**
  - `93f7aa3` — Revert Taylor-1D and static keep-ratio; keep Suite 2 sample workflow
  - `5ce9552` — Add Taylor-1D extrapolation, 2-way adaptive keep-ratio, and MiniMaxH3TurboLoRA sample workflow
  - `2e99bb0` — Update Suite 2 Turbo 0.60 inline WebP preview
  - `241bdb6` — Set sample workflow default keep_ratio to 0.60

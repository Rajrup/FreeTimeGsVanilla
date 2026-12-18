# Exploiting FreeTimeGS 4D Structure in LiVoGS: Architecture & Future Ablation Plan

> **Purpose:** Self-contained technical reference and future ablation roadmap explaining (1) how FreeTimeGS represents and trains 4D Gaussians on SelfCap & N3DV, (2) why baseline per-frame `LiVoGS inter_w8` suffers motion-induced voxel churn at fine octree depths, and (3) detailed encoder/decoder algorithms for **Option A (Native 4D-LiVoGS)** and **Option B (Velocity-Warped Motion-Compensated LiVoGS)** — ready to present to collaborators or implement as a controlled ablation study.

---

## Table of Contents

1. [Executive Summary & Benchmarking Tracks](#1-executive-summary--benchmarking-tracks)
2. [FreeTimeGS Checkpoint Anatomy: Attributes, Math & SelfCap Distributions](#2-freetimegs-checkpoint-anatomy-attributes-math--selfcap-distributions)
3. [How FreeTimeGS Is Trained on SelfCap (and N3DV)](#3-how-freetimegs-is-trained-on-selfcap-and-n3dv)
4. [Diagnosis: Why Baseline LiVoGS `inter_w8` Loses Efficiency on FreeTimeGS (and How TSOG Compares)](#4-diagnosis-why-baseline-livogs-inter_w8-loses-efficiency-on-freetimegs-and-how-tsog-compares)
5. [Option A (Detailed Algorithm): Native 4D-LiVoGS (TSOG-Continuous Equivalent)](#5-option-a-detailed-algorithm-native-4d-livogs-tsog-continuous-equivalent)
6. [Option B (Detailed Algorithm): Velocity-Warped Motion-Compensated LiVoGS (MC-LiVoGS)](#6-option-b-detailed-algorithm-velocity-warped-motion-compensated-livogs-mc-livogs)
7. [Planned Ablation Study Matrix & Metrics](#7-planned-ablation-study-matrix--metrics)

---

## 1. Executive Summary & Benchmarking Tracks

When compressing dynamic 3D Gaussian Splatting scenes trained by **FreeTimeGS** ([CVPR 2025, arXiv:2506.05348](https://arxiv.org/abs/2506.05348)), there is a fundamental split between **trainer-agnostic per-frame 3DGS coding** and **representation-aware 4DGS coding**:

| Approach | Input | Decoder Output | Exploits Checkpoint? | Est. Bitrate on `corgi1` (`J=13`, 60f) | Generalizes to QUEEN / VideoGS? | Fair Comparison Baseline |
| --- | --- | --- | :---: | --- | :---: | --- |
| **Baseline: LiVoGS `inter_w8`** | 60 per-frame PLYs | Streaming 3DGS / frame | No | ~2,380 KB/f | Yes | All 12 per-frame codecs + TSOG-Discrete |
| **TSOG Discrete (`type: 0`)** | 60 per-frame PLYs | Per-GOP `.tsog` (no motion) | No | Multi-MB/f | Yes | All 12 per-frame codecs |
| **TSOG Continuous (`type: 1`)** | 1 FreeTimeGS checkpoint | Native 4D `.tsog` (WebP) | **Yes** | ~250–500 KB/f (amortized) | No (4D parametric only) | **Option A (Native 4D-LiVoGS)** |
| **Option A: Native 4D-LiVoGS** | 1 checkpoint (or per-GOP union) | Native 4D splats (GPU decode once) | **Yes** | **~180–220 KB/f** (~11× vs. `inter_w8`) | No (4D parametric only) | **TSOG Continuous (`type: 1`)** |
| **Option B: Velocity-Warped MC-LiVoGS** | Per-frame PLYs + I-frame velocity | Streaming 3DGS / frame | Encoder hint (optional) | **~800–1,400 KB/f** (~1.5–3× at fine `J`) | **Yes** (same decoder!) | Baseline `inter_w8` & all per-frame codecs |

> **Critical Compression Rule:** The **decoder never sees the training checkpoint**. Any correspondence, velocity, or temporal parameter used during decoding **must either be deterministically recomputed from previously decoded data (0 bits) or explicitly transmitted and counted in the bitstream**. That is why naive "use checkpoint matching inside unmodified `inter_w8`" does not work without changing the bitstream — `morton_window_nn` is 0-bit implicit on the decoder side.

---

## 2. FreeTimeGS Checkpoint Anatomy: Attributes, Math & SelfCap Distributions

### 2.1 Core 4D Representation (FreeTimeGS, CVPR 2025)

Unlike canonical-space 4DGS methods that deform a static canonical cloud through a neural MLP, **FreeTimeGS** represents a dynamic scene as a single unordered set of $N$ **free 4D Gaussian primitives** that can appear at any time $\mu_t$, persist for any learned duration $s$, and translate linearly with constant 3D velocity $\mathbf{v}$.

Each primitive $i \in \{1, \dots, N\}$ carries the 6 standard 3DGS attributes plus **3 temporal/motion attributes** (5 extra floats total). At any continuous normalized query time $t \in [0, 1]$ (where $t = \text{frame} / (N_{\text{frames}} - 1)$), its instantaneous 3D position and effective opacity are evaluated via two closed-form equations (implemented in [src/freetime_ops.py](src/freetime_ops.py) and [src/simple_trainer.py](src/simple_trainer.py)):

$$\text{(Eq. 1 — Linear Motion)} \qquad \boldsymbol{\mu}_i(t) = \boldsymbol{\mu}_i + \mathbf{v}_i \cdot (t - \mu_{t,i})$$

$$\text{(Eq. 4 — Temporal Opacity)} \qquad \sigma_{\text{temp},i}(t) = \exp\!\left(-\frac{1}{2} \left(\frac{t - \mu_{t,i}}{s_i}\right)^2\right), \quad s_i = \exp(\text{log\_dur}_i)$$

$$\text{(Effective Opacity)} \qquad \sigma_i(t) = \text{clamp}\!\Big(\text{sigmoid}(\alpha^{\text{logit}}_i) \cdot \sigma_{\text{temp},i}(t),\; \min=10^{-4}\Big)$$

**Crucial structural consequence for compression:** Across a primitive's entire visible lifespan, **34 out of its 38 standard 3DGS floats are mathematically constant (`Δ = 0.000000`)** — quaternion $\mathbf{q}_i$ (4), log-scales $\mathbf{s}_i$ (3), SH DC (3), and SH degree-2 AC (24) **never change with time**. Only its 3D center moves linearly along $\mathbf{v}_i$ and its opacity follows a smooth 1D Gaussian bell curve.

### 2.2 Exact Tensor Layout Inside `ckpt_29999.pt`

A saved SelfCap checkpoint (`/synology/rajrup/FreeTimeGsVanilla/train_output/SelfCap/<scene>/ckpts/ckpt_29999.pt`) is a Python dict containing top-level metadata (`step=29999`, `use_velocity=True`, `n_frames=60`) and `ckpt["splats"]`, a dictionary of **9 float32 tensors**. Below are the exact shapes, domains, and empirical quantiles measured directly on `corgi1/ckpts/ckpt_29999.pt` ($N = 1{,}682{,}601$, 854 MB on disk with optimizer states; 289 MB raw splat floats):

| Tensor Key | Shape (`SH2`) | Stored Domain | Runtime Activation | Time-Varying? | `corgi1` Empirical Range `[min / p05 / med / p95 / max]` |
| --- | --- | --- | --- | :---: | --- |
| `means` | `(N, 3)` | Normalized 3D world coords at $t=\mu_t$ | Eq. 1: $\boldsymbol{\mu} + \mathbf{v}(t - \mu_t)$ | **Linear** | `-10.38 / -1.44 / -0.14 / +0.90 / +7.89` |
| `scales` | `(N, 3)` | Log-scale $\log \mathbf{s}$ | $\exp(\cdot)$ | Constant | `-21.78 / -10.19 / -7.00 / -4.49 / +1.78` |
| `quats` | `(N, 4)` | Unnormalized `(w, x, y, z)` | L2-normalized in `gsplat` | Constant | `-2.11 / -0.35 / +0.06 / +1.21 / +3.81` |
| `opacities` | `(N,)` | Base opacity logit $\alpha^{\text{logit}}$ | $\text{sigmoid}(\cdot) \cdot \sigma_{\text{temp}}(t)$ | **Gaussian bell** | `-6.80 / -5.37 / -3.90 / +11.25 / +18.77` |
| `sh0` | `(N, 1, 3)` | SH band-0 DC coefficients | Direct SH eval | Constant | `-2.36 / -1.78 / +0.06 / +1.96 / +11.31` |
| `shN` | `(N, 8, 3)` | SH degree 1–2 AC coeffs (`sh_degree=2`) | Direct SH eval | Constant | `-1.69 / -0.09 / 0.00 / +0.10 / +1.63` |
| `times` | `(N, 1)` | Temporal center $\mu_t$ (normalized clip units) | Direct in Eq. 1 & 4 | Metadata | `-3.83 / +0.14 / +0.50 / +0.87 / +3.57` |
| `durations` | `(N, 1)` | Log temporal std $\log s$ (`MIN_DURATION=0.02`) | $\exp(\cdot)$ in Eq. 4 | Metadata | `-3.91 / -2.98 / +0.67 / +2.14 / +7.95` |
| `velocities` | `(N, 3)` | 3D velocity $\mathbf{v}$ (scene units / full clip) | Direct in Eq. 1 | Metadata | `-0.52 / -0.023 / 0.000 / +0.027 / +0.57` |

> **Subtle detail to note in `times`:** Notice `times` can optimize outside $[0, 1]$ (`min = -3.83`, `max = +3.57`) for long-duration static background Gaussians whose wide Gaussian bell ($s \gg 1$) still covers $[0, 1]$. For such primitives, `means` is stored at $t = \mu_t$, NOT at $t = 0$ — which becomes critical in **Option A** (Section 5.2, Midpoint Re-Anchoring).

![FreeTimeGS 4D Checkpoint Anatomy & SelfCap Empirical Statistics](docs/figures/fig1_freetimegs_checkpoint_and_model.png)

*Figure 1: (A) How a single FreeTimeGS primitive traces a linear trajectory with a Gaussian temporal opacity envelope and slices into discrete per-frame PLYs. (B) Real learned durations ($59 \cdot s$ frames) show a sharp bimodal split between static background ($s \ge 60$ frames) and short-lived dynamic primitives ($2$–$15$ frames). (C) Velocity magnitudes are strongly peaked near zero (`64%–91%` have $\|\mathbf{v}\| < 0.05$), making velocity ideal for RAHT + dead-zone quantization. (D) A single 4D cloud covers all 60 frames with only `1.19×–1.71×` the points of frame 0 (vs. `60×` for stacked per-frame PLYs).*

---

## 3. How FreeTimeGS Is Trained on SelfCap (and N3DV)

All 6 official **SelfCap** sequences (`corgi1`, `corgi2`, `dance1`, `dance2`, `bike1`, `bike2`, 60 frames each at 60 FPS) are trained with a single uniform recipe (`paper_selfcap` `v9` in [scripts/02_prepare_selfcap.sh](scripts/02_prepare_selfcap.sh) and [scripts/03_train_selfcap.sh](scripts/03_train_selfcap.sh)):

1. **Undistortion, Normalization & Temporal Sync (`prepare_selfcap.py`):**
   - Multi-view frames (`23–24` cameras; 1 held-out test view) are undistorted (`blank_pixels=0`) and resized (`1920×1080` for `corgi*`/`dance*`, `1080×1080` for `bike*`).
   - COLMAP camera poses are similarity-normalized (`scene_scale ≈ 1.1`) and saved to `cameras_normalized.json`.
   - Hardware clock offsets from `sync.json` (spanning `1.48–4.35` frames across cameras) shift every train/val timestamp continuously: $t = (\text{frame} - 60 \cdot \text{sync}[\text{cam}]) / 59$.
2. **Dense RoMa 4D Initialization (`init_4d.npz`):**
   - Using strictly training views (test view excluded), RoMa dense correspondences triangulate **`150k` static anchor points** (long initial duration) + **`250k` dynamic points** across 21 keyframes (`pcd_step=3`, `dyn_dur=2.4f`) with spatially median-denoised `kf → kf+3` velocities.
3. **Differentiable 4D Optimization (`30,000` steps, `gsplat==1.5.3`):**
   - Renders with `gsplat.rasterization(..., sh_degree=2, rasterize_mode="antialiased", near_plane=0.2, far_plane=1e10, packed=True)`.
   - Total training objective:
     $$\mathcal{L} = 0.8\,\mathcal{L}_1 + 0.2\,(1 - \text{SSIM}) + \lambda_{\text{4D}} \cdot \frac{1}{|V_t|} \sum_{i \in V_t} \sigma_{\text{base},i} \cdot \text{stopgrad}\!\big(\sigma_{\text{temp},i}(t)\big), \quad \lambda_{\text{4D}} = 10^{-2}$$
     where $V_t$ is the set of **visible Gaussians** in the current view (`mask_4d_reg_to_visible=True`, preventing inactive dynamic Gaussians from suffering opacity collapse).
   - **Densification & Periodic Relocation:** Runs `gsplat`'s `DefaultStrategy` (`grow_grad2d=3.5e-4`, `prune_scale3d=0.15`, 5 opacity resets every `3000` steps up to `15k`, stopping refinement at `16.5k`) paired with FreeTimeGS's periodic relocation of dead low-opacity Gaussians ($\sigma_{\text{base}} < 0.005$) toward high-score Gaussians ($s_i = 0.5\,\nabla g_i + 0.5\,\sigma_i$).
   - **Balanced temporal learning rates:** `velocity_lr: 6e-4 → 2e-5`, `times_lr: 5e-4`, `durations_lr: 2e-3`, preserving high static stability (`dur ≥ 1.0`: `58.6%` avg, `|v| < 0.05`: `83.3%` avg).
4. **Lossless Per-Frame PLY Export (`_export_ply_full`):**
   - For each frame $f \in \{0, \dots, 59\}$, evaluates Eq. 1 and Eq. 4 at test-camera-aligned time $t_f = (f - 60\cdot\text{sync}[\text{test\_cam}]) / 59$, keeps all primitives with $\sigma_i(t_f) > 0.0039$ (`1/255`, matching `gsplat`'s alpha cull), stores `logit(opacities_t)` + raw log-scales + `wxyz` quats + channel-major SH2 (`f_dc_0..2`, `f_rest_0..23`), and writes `<result_dir>/frames/<f:04d>/point_cloud/iteration_30000/point_cloud.ply` (**no `nx,ny,nz`, no `vertex_id`, varying $N$ per frame**). Standalone PLY rendering matches the checkpoint to **`+0.0000 dB`**.

*(N3DV uses the isolated `paper_n3dv` preset: `300` frames at 30 FPS, `1352×1014`, `cam00` held out, `near_plane=0.5`, `35,000` steps = 30k main + 5k low-LR polish, exporting `300/300` SH2 PLYs at `iteration_35000`.)*

---

## 4. Diagnosis: Why Baseline LiVoGS `inter_w8` Loses Efficiency on FreeTimeGS (and How TSOG Compares)

### 4.1 How Current LiVoGS `inter_w8` Works

In `LiVoGS/compression/compress_decompress.py`, closed-loop inter-frame coding processes a GOP on a fixed bounding-box octree grid of depth $J$ (voxel size $h = \text{span} / (2^J - 1)$):

1. **Stage 1 — Exact-Voxel Static Keep Mask (`match_voxels_closed_loop`):** Finds voxels whose integer Morton code is **identical** to frame $t-1$ (`m_curr == m_prev`). If every attribute difference is within `tol_scale × Q`, the voxel is marked `1` in `keep_prev_mask` (compressed via GPU nvCOMP ANS at ~`0.1 bits/voxel`) — paying **0 geometry bytes and 0 attribute bytes**.
2. **Stage 2 — Changed/Moved Voxel Coding (`morton_window_nn` + Octree + RAHT/KLT/RLGR):** Every voxel **not** in `keep_prev_mask` (either newly born, modified beyond `tol_scale × Q`, **or moved by even 1 voxel**) must:
   - Re-encode its 3D position via **Octree + ANS** (~2–3 bytes/voxel),
   - Look up its temporal attribute predictor via **0-bit `morton_window_nn`**: binary-search `p_morton` in sorted `ref_frame['morton']`, pick the nearest Euclidean neighbor among the `2W = 16` adjacent Morton indices, subtract its attributes, and encode the residual via **RAHT + KLT + RLGR**.

### 4.2 How TSOG ([arXiv:2607.28049](https://arxiv.org/abs/2607.28049)) Compares

- **TSOG Discrete (`timeline.type = 0`, used in `4DGS/codecs/tsog/worker.py`):** Concatenates all per-frame PLYs in a GOP ($T \times N$ points), tags each with `frame_id`, clusters scales/SH, and packs WebP images. No cross-frame sharing.
- **TSOG Continuous (`timeline.type = 1`, native FreeTimeGS format):** Compresses the **single 4D checkpoint cloud once** by adding two 16-bit/8-bit WebP attribute groups: `timeline` ($\mu_t, \sigma_t$) and `temporal.means` ($\mathbf{v}$). Every static or smoothly moving Gaussian is stored **once** instead of 60 or 300 times.

### 4.3 Empirical Diagnosis on Your SelfCap Checkpoints

Measuring real frame-to-frame transitions (`f29 → f30` and `f0 → f19`) on your trained SelfCap checkpoints exposes the exact bottleneck of static-reference `inter_w8`:

| Scene | 1f Persistence (`f29→30`) | 20f Persistence (`f0→19`) | `|\Delta\alpha| < 0.05` (1f) | Exact Same Voxel (`dv=0`) at `J = 12 / 13 / 14 / 15` | Moved `1–4` Voxels at `J = 14 / 15` | GOP-20 / 60f Cloud Multiplier |
| --- | ---: | ---: | ---: | :---: | :---: | :---: |
| `corgi1` | 99.7% | 94.8% | 99.0% | `91.5% / 83.9% / 71.6% / 55.3%` | `28.4% / 44.5%` | `1.07× / 1.19×` |
| `dance1` | 99.4% | 90.7% | 98.5% | `93.4% / 87.5% / 77.3% / 62.0%` | `22.6% / 37.9%` | `1.15× / 1.39×` |
| `bike1` | 99.4% | 91.5% | 98.5% | `88.0% / 78.6% / 64.8% / 48.7%` | `35.0% / 50.3%` | `1.12× / 1.35×` |
| `bike2` | 98.8% | 85.7% | 97.1% | `82.7% / 72.2% / 58.0% / 42.4%` | `39.4% / 52.5%` | `1.27× / 1.71×` |

**Takeaway:** `98.8%–99.7%` of Gaussians persist from frame to frame with **zero change** in `quats/scales/sh0/shN` and tiny opacity deltas — yet at `J=14..15`, **`23%–58%` drift by `1–4` voxels every single frame**, ejecting them from `keep_prev_mask`, forcing full Octree re-coding, and risking wrong-neighbor mismatches in 1D Morton-window NN.

![Empirical Motivation: Voxel Churn and Continuous Velocity Advection](docs/figures/fig2_voxel_churn_and_velocity_warp.png)

*Figure 2: (A) Even though 99% of Gaussians persist with unchanged appearance, smooth linear motion causes `23%–58%` to cross voxel boundaries each frame at `J=14–15`. (B) Over a full 20-frame GOP (`f0 → f19`, `J=14`), static matching drops to `24%–32%` and naive grid-snapped velocity warping still loses >50% to voxel-grid rounding phase — whereas **continuous float advection** with $q_v \le h / \Delta t_{\text{GOP}}$ recovers **`94.5%–100.0%`** match accuracy.*

![Architecture Comparison: Baseline vs Option A vs Option B](docs/figures/fig3_optionA_vs_optionB_pipelines.png)

*Figure 3: Side-by-side dataflow of Baseline per-frame `LiVoGS inter_w8`, Option A (Native 4D-LiVoGS), and Option B (Velocity-Warped MC-LiVoGS).*

---

## 5. Option A (Detailed Algorithm): Native 4D-LiVoGS (TSOG-Continuous Equivalent)

### 5.1 Core Idea (How to Explain It in One Sentence)

> *"Just as TSOG-continuous packs the entire 4D FreeTimeGS checkpoint once into WebP textures, **Native 4D-LiVoGS** packs the 4D FreeTimeGS cloud (clip-level or per-GOP active union) **once** into LiVoGS's GPU Octree + RAHT + KLT + RLGR pipeline by adding 5 temporal attribute channels $(\mu_t, \log s, v_x, v_y, v_z)$ — turning spatial coherence across moving objects into massive RAHT decorrelation while amortizing one ~11 MB bitstream across all 60 (or 300) frames."*

### 5.2 Key Algorithmic Ingredient: Midpoint Re-Anchoring

Before voxelizing the 4D cloud for a clip or GOP $[t_{\text{start}}, t_{\text{end}}]$ with midpoint $t_{\text{mid}} = \frac{1}{2}(t_{\text{start}} + t_{\text{end}})$:

1. **Active-Union Filtering:** Keep only primitives $i$ that reach $\sigma_i(t) > \tau_{\text{vis}}$ (`0.0039`) for at least one frame $t \in [t_{\text{start}}, t_{\text{end}}]$.
   - For GOP=20, this retains only `1.07×–1.27×` of a single frame's point count; for the full 60-frame SelfCap clip, `1.19×–1.71×` (pruning dead/invisible checkpoint splats).
2. **Midpoint Position Re-Anchoring (Crucial!):** Recall from Section 2.2 that `means` in `ckpt_29999.pt` is defined at $t = \mu_{t,i}$, which can lie far outside $[0, 1]$ (`[-3.8, +3.6]`). If you voxelize raw `means`, two adjacent static points with $\mu_{t,1}=-2$ and $\mu_{t,2}=+3$ and tiny non-zero velocities would scatter apart, inflating the bounding box and destroying RAHT spatial correlation.
   - Instead, **re-parameterize each Gaussian at $t_{\text{mid}}$** (algebraically exact, zero distortion!):
     $$\boldsymbol{\mu}_{\text{mid}, i} = \boldsymbol{\mu}_i + \mathbf{v}_i \cdot (t_{\text{mid}} - \mu_{t,i})$$
   - At decode time, Eq. 1 simply evaluates relative to $t_{\text{mid}}$ instead of $\mu_{t,i}$:
     $$\hat{\boldsymbol{\mu}}_i(t) = \hat{\boldsymbol{\mu}}_{\text{mid}, i} + \hat{\mathbf{v}}_i \cdot (t - t_{\text{mid}})$$
   - **Bonus benefit:** Not only is the octree bounding box minimal and RAHT locality maximal, **temporal-center quantization error $\delta \mu_t$ is completely decoupled from spatial position $\hat{\boldsymbol{\mu}}_i(t)$!** (Quantizing $\mu_t$ now affects *only* opacity envelope $\sigma_{\text{temp}}(t)$, never spatial trajectory!)

### 5.3 Exact 43-Channel Layout & Quantization Sensitivity Analysis

Once re-anchored at $t_{\text{mid}}$, we voxelize $\boldsymbol{\mu}_{\text{mid}}$ on a single octree of depth $J$ (merging colliding voxels via opacity-weighted averaging, identical to intra LiVoGS) and pass a **43-channel attribute tensor** (`SH2`: `38 + 5`; `SH3`: `59 + 5`) into existing `raht_cuda` + `rlgr_gpu`:

| Channel Range | Attribute | Transform Before RAHT | Physical QP (`quantize_step`) | Analytical Sensitivity / Recommended Range |
| --- | --- | --- | --- | --- |
| `0..3` | `quats` (4) | Canonical sign ($w \ge 0$) | $q_q$ | Standard LiVoGS ladder (`0.005–0.15`) |
| `4..6` | `scales` (3) | Linear scale $\exp(\text{log\_s})$ | $q_s$ | Standard LiVoGS ladder (`0.0005–0.02`) |
| `7` | `base_opacity` (1) | $\text{sigmoid}(\alpha^{\text{logit}})$ | $q_o$ | Standard LiVoGS ladder (`0.01–0.20`) |
| `8..34` | `sh_dc` + `sh_rest` (27) | `rgb_to_klt15` (existing) | $q_{\text{dc}}, q_{\text{ac}}, \text{uv}$ | Standard LiVoGS KLT15 ladder |
| `35` | `times` $\mu_t$ (1) | Clamped to `[-1.5, 2.5]` (if $s \gg 1$, exact tail preserved) | $q_t$ | To keep opacity error small for shortest dynamic GS ($s_{\min} \approx 0.034 \approx 2\text{f}$): $q_t \in [0.002, 0.02]$ (~`0.1–1.2` frames) |
| `36` | `log_duration` $\log s$ (1) | Raw $\log s$ (clipped $\ge \log(0.02)$) | $q_{\log s}$ | Relative duration error $\Delta s / s \approx \Delta(\log s) \le q_{\log s}/2 \implies q_{\log s} \in [0.02, 0.25]$ |
| `37..39` | `velocities` $\mathbf{v}$ (3) | Raw $(v_x, v_y, v_z)$ | $q_v$ | Max endpoint position drift across GOP half-span $\Delta t_{\text{half}} = \frac{\Delta t_{\text{GOP}}}{2}$ is $\frac{1}{2} q_v \Delta t_{\text{half}}$; match to $\frac{h}{2}$ via **$q_v \approx \frac{h}{\Delta t_{\text{half}}} = \frac{2h}{\Delta t_{\text{GOP}}}$** (`0.002–0.02`) |

> **Why RAHT shines on channels `35..39`:** Spatially adjacent Gaussians on a moving object (e.g., a dancer's sleeve or a corgi's leg) share nearly identical velocity $\mathbf{v}$, temporal center $\mu_t$, and lifespan $\log s$. RAHT's Haar-like spatial wavelet concentrates that locally smooth motion field into a few coarse DC/low-frequency coefficients, leaving most high-frequency RAHT coefficients zero for RLGR!

### 5.4 Step-by-Step Encoder & Decoder Pseudocode (Option A)

```text
ENCODER (Option A — Native 4D-LiVoGS, per clip or per GOP [t_start, t_end]):
  1. Filter checkpoint splats to active union M = {i : max_{t in GOP} sigma_i(t) > 0.0039}.
  2. Re-anchor positions to GOP midpoint t_mid = 0.5 * (t_start + t_end):
       mu_mid[i] = means[i] + vel[i] * (t_mid - times[i])
  3. Voxelize mu_mid at octree depth J -> unique Morton-sorted voxels (morton, V_int, vmin, h).
     Average attributes inside each occupied voxel (standard LiVoGS merge; note: merge
     short-lived dynamic Gaussians only if they share similar times, or keep J >= 13 so
     4D collisions are rare — ablation check!).
  4. Encode geometry: compress_positions_gpu_resident(morton, J, nvCOMP ANS) -> B_pos.
  5. Transform SH colors via rgb_to_klt15 -> colors_klt.
  6. Concatenate 43-channel attribute matrix:
       A = [quats(4), scales(3), base_opacity(1), colors_klt(27), times(1), log_dur(1), vel(3)]
  7. Run raht_prelude(morton, J) + raht_transform(A, forward) -> Coeff.
  8. Dead-zone uniform quantization per channel (offset = 0.25 * Q) + order_RAGFT reorder.
  9. Run rlgr_gpu.EncoderGPU -> B_attr.
 10. Emit bitstream: header(J, vmin, h, t_start, t_end, t_mid, Q, klt_info) + B_pos + B_attr.
     Amortized bitrate = (sizeof(header) + B_pos + B_attr) / N_frames_in_GOP.

DECODER (Option A — runs ONCE per clip/GOP in ~40–60 ms on GPU!):
  1. Decode positions (Octree + ANS) -> (mu_mid_hat, morton).
  2. Decode 43-ch coefficients (RLGR -> dequant -> iRAHT -> inv_KLT):
       (quats_hat, scales_hat, base_opa_hat, sh_hat, times_hat, log_dur_hat, vel_hat).
  3. Normalize quats, clamp scales >= 0, base_opa in [0, 1], log_dur >= log(MIN_DURATION).
  4. Render at ANY timestamp t in [t_start, t_end] directly on GPU (zero re-decoding!):
       pos(t) = mu_mid_hat + vel_hat * (t - t_mid)
       opa(t) = clamp(base_opa_hat * exp(-0.5 * ((t - times_hat) / exp(log_dur_hat))^2), 1e-4)
       (Optionally filter opa(t) > 0.0039 to export standalone per-frame PLYs for unified eval.)
```

### 5.5 Subtle Edge Case to Watch in Option A (Important for Ablation!)

**4D Spatial-Voxel Collisions When Merging Across Time:** Suppose a fast-moving object passes through voxel `v` at frame 5, and a *different* moving object passes through the exact same 3D coordinate `v` at frame 50! If you encode the whole 60-frame clip in one 3D octree, those two Gaussians have different `times` ($\mu_t = 0.08$ vs. $0.85$) yet might land in the same 3D voxel `v` and get averaged!
- **Two clean solutions to ablate:**
  1. **GOP-chunked 4D-LiVoGS (`GOP = 20` or `10`):** Shorter temporal window drastically lowers cross-time 3D collisions while keeping union size tiny (`1.07×–1.27×` of 1 frame) AND enabling random-access seeking!
  2. **Temporal-bucketed or duplicate-preserving octree / finer `J` (`J=14..15`):** Since you only pay for **1** octree per 20–60 frames, bumping `J` from `13` to `15` adds almost negligible amortized KB/frame while slashing 3D collisions by `64×`!

---

## 6. Option B (Detailed Algorithm): Velocity-Warped Motion-Compensated LiVoGS (MC-LiVoGS)

### 6.1 Core Idea (How to Explain It in One Sentence)

> *"Keep LiVoGS's exact streaming I/P-frame 3DGS codec, but encode a sparse 3D velocity channel $(v_x, v_y, v_z)$ on the I-frame (and on newly born P-frame Gaussians). On every P-frame, **both encoder and decoder continuously advect the reference Gaussians forward in float32** without per-step grid snapping — eliminating the `23%–58%` motion-induced voxel churn at fine $J$ with **zero extra motion bits on P-frames**."*

### 6.2 The Critical Insight: Why Naive Grid-Snapped Warping Fails & Continuous Advection Works

When we tested velocity warping empirically on your SelfCap checkpoints (Figure 2B), we discovered a subtle but decisive effect:

- **Why naive grid-snapping fails:** Suppose a Gaussian sits at continuous position $x_0 = 100.49$ voxels (quantized on the I-frame to voxel center $\hat{x}_0 = 100.0$, error $-0.49$ voxels) with velocity $+0.02$ voxels/frame. At frame 1, ground truth moves to $x_1 = 100.51 \to$ rounds to **voxel `101`**, while the decoder predicts $\hat{x}_1 = 100.0 + 0.02 = 100.02 \to$ rounds to **voxel `100`**. Comparing rounded voxel indices (`100 == 101`) triggers a **false voxel miss**, even though the true 3D error $|\hat{x}_1 - x_1| = 0.49$ voxels is still *strictly smaller than half a voxel*! Even worse, if the decoder snaps $\hat{x}_1$ back to voxel center `100.0` at every step, sub-voxel velocity ($< 0.5$ voxels/frame) gets permanently rounded to zero and never moves!
- **The fix — Continuous Float Advection + Exact Quantization Error Bound:**
  Both encoder and decoder maintain each reference Gaussian's **anchor position** $\hat{\mathbf{x}}_{0,j}$ (decoded when it was encoded on the I-frame or born on a P-frame), its **anchor time** $t_{0,j}$, and its **decoded velocity** $\hat{\mathbf{v}}_j$. At P-frame $t$:
  $$\hat{\mathbf{x}}_{\text{ref}, j}(t) = \hat{\mathbf{x}}_{0,j} + \hat{\mathbf{v}}_j \cdot (t - t_{0,j})$$
  No per-step rounding occurs! Across a GOP of span $\Delta t_{\text{GOP}} = (G-1)/(N_{\text{frames}}-1)$, the worst-case continuous 3D error of an advected Gaussian is bounded strictly by:
  $$\|\hat{\mathbf{x}}_{\text{ref}, j}(t) - \mathbf{x}_{\text{gt}, j}(t)\|_\infty \;\le\; \underbrace{\frac{h}{2}}_{\text{I-frame octree quant}} + \underbrace{\frac{q_v \cdot \Delta t_{\text{GOP}}}{2}}_{\text{velocity quant error}}$$
  Setting the velocity quantization step to **$q_v \le \frac{h}{\Delta t_{\text{GOP}}}$** guarantees $\|\hat{\mathbf{x}}_{\text{ref}}(t) - \mathbf{x}_{\text{gt}}(t)\|_\infty \le h$ (**$\le 1$ voxel across all 20 frames!**). As verified in Figure 2B at `J=14`, this jumps 20-frame match survival from `24%–32%` (static) and `39%–44%` (naive grid-snapped) all the way to **`94.5%–100.0%`**!

### 6.3 Closed-Loop Reference State (Identical on Encoder & Decoder)

At every frame $t$ in a GOP, both encoder and decoder maintain the exact same GPU dictionary `ref_state` of length $M_{\text{ref}}$:
- `anchor_pos`: `[M_ref, 3]` float32 (decoded voxel center when created on I-frame or P-frame birth)
- `anchor_t`: `[M_ref]` float32 (normalized timestamp $t_0$ when created)
- `vel`: `[M_ref, 3]` float32 (decoded quantized velocity $\hat{\mathbf{v}}$)
- `quats`, `scales`, `opacities`, `colors`, `colors_yuv`: standard decoded LiVoGS attributes.

### 6.4 Step-by-Step Encoder & Decoder Pseudocode (Option B)

```text
=== I-FRAME (frame t = t_I, start of GOP) ===
ENCODER:
  1. Obtain per-point velocity v_in for I-frame Gaussians:
       - FreeTimeGS: directly from checkpoint splats["velocities"][vis_mask_tI] (0 ms!)
       - QUEEN:      finite diff via vertex_id across [t_I, t_I + k] (generalization!)
       - VideoGS:    optional 3D NN flow across [t_I, t_I + 1] (or v = 0 fallback)
  2. Voxelize frame t_I on GOP bounding box (gop_vmin, gop_width, J) -> merge attributes & vel.
  3. Encode positions via Octree + ANS -> B_pos.
  4. Encode 41-channel attributes (38 standard + 3 velocity channels) via RAHT + KLT + RLGR:
       - Choose velocity QP q_v = alpha_v * (h / dt_GOP)  (default alpha_v = 1.0).
       - Because 64%–91% of SelfCap velocities are near zero, dead-zone quantizer zeroes
         most velocity coefficients -> compact RLGR stream!
  5. Reconstruct closed-loop ref_state identically to receiver:
       anchor_pos = recon_means,  anchor_t = full(t_I),  vel = recon_vel,  attrs = recon_attrs.

DECODER (I-frame):
  1. Decode Octree + 41-channel RLGR/iRAHT -> (recon_means, recon_attrs, recon_vel).
  2. Initialize ref_state(anchor_pos=recon_means, anchor_t=t_I, vel=recon_vel, attrs=recon_attrs).
  3. Output frame t_I = (recon_means, recon_attrs).


=== P-FRAME (frame t = t_I + k, for k = 1 .. G - 1) ===
STEP 1 — ZERO-BIT CONTINUOUS ADVECTION (BOTH Encoder & Decoder):
  1. Advect every reference Gaussian in float32 (0 bits transmitted!):
       warped_pos[j] = ref_state.anchor_pos[j] + ref_state.vel[j] * (t - ref_state.anchor_t[j])
  2. Compute warped integer voxel coordinates and sort by warped Morton code:
       warped_v_int = clamp(floor((warped_pos - gop_vmin) / h), 0, 2^J - 1)
       warped_morton = morton3d(warped_v_int)
       Sort ref_state by warped_morton -> sorted_warped_ref.
       (Note: keep exact float warped_pos[j] — DO NOT snap warped_pos back to voxel center!)

STEP 2 — ENCODER CONTINUOUS-TOLERANCE MATCHING (Encoder Only):
  1. Voxelize current raw frame t on the same GOP grid -> curr_vox (N_c voxels).
  2. Match each current voxel c against sorted_warped_ref using a fast 3×3×3-voxel
     (or Morton-window) spatial lookup in warped_pos space:
       Find closest warped reference j* with ||curr_pos[c] - warped_pos[j*]||_inf <= tau_x * h
       (e.g., tau_x = 1.0 voxel, matching the analytical error bound h/2 + q_v*dt_GOP/2 <= h).
  3. Check attribute tolerances (exact same closed-loop rule as existing LiVoGS):
       |Δq| <= q_tol, |Δs| <= s_tol, |Δo| <= o_tol, |Δyuv_dc| <= dc_tol, |Δyuv_ac| <= ac_tol.
  4. Resolve 1-to-1 assignment (if two current voxels claim the same j*, keep the closer one):
       - Matched & within tolerance -> keep_prev_mask[j*] = 1, changed_curr_mask[c] = 0.
       - Unmatched, newly born, or opacity/attr drifted beyond tol -> changed_curr_mask[c] = 1.
  5. Compress 1-bit keep_prev_mask (over sorted_warped_ref) via GPU nvCOMP ANS -> B_mask.

STEP 3 — SPARSE P-FRAME RESIDUAL CODING (Encoder Only, on changed_curr_mask only!):
  1. For the tiny subset of changed/born voxels P_changed (typically ~2%–10% of frame):
       - Predict 38 standard attributes via 0-bit morton_window_nn(p_morton, sorted_warped_ref)
         (now searching the MOTION-COMPENSATED warped_ref — far more accurate than static ref!).
       - Attach velocity v_new for each changed/born voxel (either raw v_new or residual
         v_new - warped_ref.vel[nn_idx] — both 0-bit deterministic on decoder!).
       - Encode p_morton via Octree + ANS -> B_pos.
       - Encode 41-channel residuals via RAHT + KLT + RLGR -> B_attr.
  2. Closed-loop state update (identical to receiver):
       - Keep survivors: kept = slice(sorted_warped_ref, keep_prev_mask)
         (preserving their original anchor_pos, anchor_t, and vel untouched!).
       - Newly decoded P voxels get anchor_pos = p_recon.means, anchor_t = t, vel = p_recon.vel.
       - Merge kept + p_recon into next ref_state.

DECODER (P-frame):
  1. Perform Step 1 (identical deterministic advection -> sorted_warped_ref).
  2. Decode keep_prev_mask via nvCOMP ANS -> slice kept survivors from sorted_warped_ref.
  3. Decode sparse P-frame Octree + 41-ch RLGR/iRAHT -> add morton_window_nn predictor from
     sorted_warped_ref -> p_dec (with anchor_pos = p_dec.means, anchor_t = t, vel = p_dec.vel).
  4. Merge kept + p_dec -> next ref_state.
  5. Output frame t for rendering using:
       means_out = concat(kept.warped_pos, p_dec.means)   # <-- smooth continuous motion!
       attrs_out = concat(kept.attrs,      p_dec.attrs)
```

### 6.5 Why Option B Output Looks *Even Cleaner* Visually Than Static `inter_w8`

Notice line 5 of the P-frame decoder: `means_out` uses `kept.warped_pos` (continuous float advection), **not** snapped voxel centers. That means moving surfaces glide smoothly across sub-voxel positions instead of "stair-stepping" 1 voxel at a time between frames, reducing temporal flicker/popping while cutting bitrate!

### 6.6 Key Engineering Trade-offs & Pitfalls to Monitor in Option B

1. **I-Frame Velocity Tax vs. 19-Frame P-Frame Savings:**
   - Encoding 3 extra velocity channels on the I-frame adds an upfront cost (~5%–15% of one I-frame depending on $q_v$). Over `GOP = 5` the payback is modest; over **`GOP = 20` or `GOP = 60`**, paying once on frame 0 to save 20–50% of every P-frame `1..19` yields large net bitrate savings, especially at `J=14..15`.
2. **Continuous-Tolerance Matching Speed on GPU:**
   - In `compress_decompress.py`, exact Morton matching is a single `torch.searchsorted` (~0.3 ms). For `tau_x = 1.0` voxel continuous matching, we can check a small Morton window (`±W` around `searchsorted(sorted_warped_ref.morton, curr_morton)` — reusing `morton_window_nn`!) or a 27-neighbor `(dx, dy, dz) in {-1, 0, +1}^3` Morton lookup in ~1–2 ms on GPU — **zero CPU overhead and zero heavy k-d tree builds!**
3. **Opacity-Only Drift on Short-Lived Gaussians:**
   - Recall that for dynamic Gaussians fading in/out along the Gaussian bell $\sigma(t)$, `quats/scales/sh` don't change, only `opacity` changes. In Option B, when `|Δopacity| > o_tol`, that voxel enters `changed_curr_mask`, its `morton_window_nn` match against `warped_ref` gives **exact `0.0000` residual on all 34 SH/scale/quat channels**, and RLGR compresses those all-zero channels to nearly nothing while transmitting only the small opacity update!

---

## 7. Planned Ablation Study Matrix & Metrics

When implementing this ablation later (after completing the standard trainer-agnostic 13-codec SelfCap RD benchmark), we will evaluate on **2 representative SelfCap scenes first** (`corgi1` = high-static / 1.41M GS, `bike2` = high-motion / 0.55M GS) plus `dance1` (largest / 1.72M GS), and optionally `flame_salmon_1` (300f N3DV) to measure long-clip amortization:

| Exp ID | Variant | Track | What It Tests | Key Knobs to Sweep |
| :---: | --- | --- | --- | --- |
| **B0** | Baseline `LiVoGS inter_w8` | Per-Frame | Reference trainer-agnostic inter-frame curve (`GOP=20`) | `J ∈ {12..15}`, standard QP ladder |
| **B1** | **Option B (MC-LiVoGS)** — Naive grid-snapped warp | Per-Frame | Isolates the voxel-grid phase-mismatch bug empirically | Same `J`, `q_v = h / dt_GOP` |
| **B2** | **Option B (MC-LiVoGS)** — Continuous float advection | Per-Frame | Full Option B (`tau_x = 1.0`, `q_v = h / dt_GOP`, `GOP=20`) | `J ∈ {12..15}`, `alpha_v ∈ {0.5, 1.0, 2.0}` |
| **B3** | **Option B** — GOP scaling (`GOP=10, 20, 60`) | Per-Frame | Amortizing I-frame velocity tax over longer GOPs | `GOP ∈ {10, 20, 60}` |
| **B4** | **Option B** on QUEEN (`vertex_id` finite-diff velocity) | Per-Frame | Proves Option B generalizes beyond FreeTimeGS with same decoder | `cook_spinach`, `flame_salmon_1` |
| **A0** | **TSOG Continuous (`type: 1`)** (native `.ftgs.ply`) | Native 4D | Official paper reference for FreeTimeGS 4D compression | TSOG `rp1..rp5` |
| **A1** | **Option A (Native 4D-LiVoGS)** — Clip-level (`GOP=60`) | Native 4D | Single 4D cloud for whole 60f clip, midpoint-anchored | `J ∈ {13..16}`, `(q_t, q_logs, q_v)` |
| **A2** | **Option A (Native 4D-LiVoGS)** — Per-GOP (`GOP=20`) | Native 4D | Tests 4D collision reduction & random-access seeking vs. A1 | `J ∈ {13..16}`, `GOP = 20` |
| **A3** | **Option A** w/o Midpoint Re-Anchoring | Native 4D | Isolates the bitrate & PSNR gain of midpoint re-anchoring | Same as A1 (`raw means` vs. `mu_mid`) |

**Metrics to report for every operating point:**
- **Rate:** Amortized `KB/frame` and `Mbps` (at 60 FPS for SelfCap, 30 FPS for N3DV), strictly including all headers, `keep_mask`, KLT matrices, octree positions, and extra temporal/velocity channels.
- **Quality:** Full 60-frame (or 300-frame) test-view `PSNR`, `SSIM` (`TorchMetrics data_range=1.0`, `gsplat` antialiased renderer matching `cameras_normalized.json`), and `BD-Rate` vs. `B0` (per-frame track) and vs. `A0` (native-4D track).
- **Speed:** GPU encode/decode latency (`ms/frame`, excluding disk I/O), plus per-component byte breakdown (`position`, `keep_mask`, `quats`, `scales`, `opacity`, `sh_dc`, `sh_ac`, `velocity`, `time/dur`).

---

### Reproducing the Figures in This Document

All three figures under [`docs/figures/`](docs/figures/) are generated directly from the trained SelfCap checkpoints on NAS via:

```bash
conda run --no-capture-output -n livogs_cu12 \
  python /home/rajrup/Project/FreeTimeGsVanilla/docs/figures/generate_ablation_figures.py
```

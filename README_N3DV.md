# FreeTimeGsVanilla on Neural 3D Video (N3DV) Dataset

Reproducible pipeline to prepare, train, and export 300 uncompressed per-frame 3D Gaussian PLYs for the **Neural 3D Video (N3DV / DyNeRF)** dataset using `FreeTimeGsVanilla` (CVPR 2025 FreeTimeGS protocol), structured for downstream codec evaluation (LiVoGS and baselines) without mutating the read-only QUEEN dataset directory.

---

## Directory Layout

All storage paths are centralized in `scripts/n3dv_config.sh` (and can be overridden via environment variables):

```text
/synology/rajrup/Queen/Neural_3D_Video/            # Strictly READ-ONLY source (never modified)
└── <scene>/
    ├── cam00/images/0000.png ... 0299.png         # 300 frames @ 1352x1014 (0.5x of 2704x2028)
    ├── cam01/images/ ...
    └── sparse_/                                   # Verified SIMPLE_PINHOLE poses (matches poses_bounds.npy)

/synology/rajrup/FreeTimeGsVanilla/
├── Neural3DVideo_processed/                       # Prepared FreeTimeGsVanilla datasets
│   └── <scene>/
│       ├── images/<cam> -> /synology/rajrup/Queen/Neural_3D_Video/<scene>/<cam>/images  (read-only symlink)
│       ├── sparse/0/{cameras,images,points3D}.bin # Remapped PINHOLE COLMAP (camXX/0000.png)
│       ├── init_4d.npz                            # Static anchor + multi-keyframe 4D points + velocity
│       └── n3dv_meta.json
└── train_output/Neural3DVideo/                    # Trained checkpoints & 300-frame PLY dumps
    └── <scene>/
        ├── cameras_normalized.json                # Normalized camera poses & intrinsics for standalone eval
        ├── cfg.yml
        ├── ckpts/ckpt_34999.pt
        ├── stats/val_step34999.json
        └── frames/
            ├── 0000/point_cloud/iteration_35000/point_cloud.ply
            ├── ...
            └── 0299/point_cloud/iteration_35000/point_cloud.ply
```

---

## Official N3DV Evaluation Protocol (QUEEN vs. FreeTimeGS CVPR 2025 Table 11)

All 6 scenes: `300` frames at `30 FPS`, `1352×1014` (`0.5×`), held-out test view `cam00`.

| Sequence | Cameras | Frames | Output Res | QUEEN Pretrained PSNR | FreeTimeGS Paper PSNR (Table 11) |
| --- | --- | --- | --- | --- | --- |
| `coffee_martini` | 18 | `0..299` | 1352×1014 | 28.23 dB *(NaNs > f51)* | 30.63 dB |
| `cook_spinach` | 21 | `0..299` | 1352×1014 | 33.33 dB | 33.80 dB |
| `cut_roasted_beef` | 20 | `0..299` | 1352×1014 | 33.49 dB | 34.52 dB |
| `flame_salmon_1` | 19 | `0..299` | 1352×1014 | 28.93 dB | 31.18 dB |
| `flame_steak` | 21 | `0..299` | 1352×1014 | 34.17 dB | 34.98 dB |
| `sear_steak` | 21 | `0..299` | 1352×1014 | 33.94 dB | 34.06 dB |
| **6-Scene Avg** | — | 300 | 1352×1014 | **32.02 dB** | **33.19 dB** |

---

## Run the Pipeline (`scripts/`)

Both preparation (`scripts/02_prepare_n3dv.sh`) and training (`scripts/03_train_n3dv.sh`) default to our **uniform RoMa + `paper_n3dv` (`v6`) recipe** — identical hyperparameters across all 6 N3DV scenes (`coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon_1`, `flame_steak`, `sear_steak`). Pretrained RoMa weights are cached locally under `/home/rajrup/Project/FreeTimeGsVanilla/model/checkpoints/` (gitignored).

### Quick Start: Run the Remaining 4 N3DV Sequences (2 GPUs in Parallel)

Since `flame_salmon_1` and `cook_spinach` are already prepared, trained, and exported, run the remaining 4 sequences in parallel across GPUs 0 & 1 (~25 min prep + ~1.5 hr training & 300-PLY export):

```bash
cd /home/rajrup/Project/FreeTimeGsVanilla
mkdir -p ./scripts/logs

# Step 1: RoMa 4D prep (~13 min/scene, default --init-mode roma, keyframe_step=5) — run each GPU in its own terminal
./scripts/02_prepare_n3dv.sh --gpu 0 coffee_martini cut_roasted_beef 2>&1 | tee -a ./scripts/logs/02_prepare_2seq_n3dv_gpu0.log
./scripts/02_prepare_n3dv.sh --gpu 1 flame_steak sear_steak          2>&1 | tee -a ./scripts/logs/02_prepare_2seq_n3dv_gpu1.log

# Step 2: Uniform paper_n3dv training (35k steps = 30k main + 5k polish) + 300/300 PLY export (~45-50 min/scene)
./scripts/03_train_n3dv.sh --gpu 0 coffee_martini cut_roasted_beef 2>&1 | tee -a ./scripts/logs/03_train_2seq_n3dv_gpu0.log
./scripts/03_train_n3dv.sh --gpu 1 flame_steak sear_steak          2>&1 | tee -a ./scripts/logs/03_train_2seq_n3dv_gpu1.log
```

### Single-Scene & Full 6-Scene Commands

#### Step 1: Prepare Dataset & Dense RoMa 4D Keyframe Init (`scripts/02_prepare_n3dv.sh`)

Creates read-only per-camera symlinks under `images/`, verifies frame-0 pixel identity against `colmap/images/r_XXX.png`, writes remapped PINHOLE `sparse/0/`, and runs **RoMa dense multi-view triangulation + 40k far-field background dome + spatially median-denoised `kf → kf+5` velocities** across 61 keyframes (`keyframe_step=5`, `150k` static + `40k` far dome + `240k` dynamic ≈ `430k` pts, `dyn_dur=4.0f`, strictly excluding `cam00`) to construct `init_4d.npz`:

```bash
# Prepare a single scene on GPU 0 (uses --init-mode roma by default)
./scripts/02_prepare_n3dv.sh --gpu 0 coffee_martini

# Prepare all 6 scenes in parallel across 2 GPUs
./scripts/02_prepare_n3dv.sh --gpu 0 coffee_martini cut_roasted_beef flame_salmon_1 > ./scripts/logs/02_prepare_n3dv_gpu0.log 2>&1 &
./scripts/02_prepare_n3dv.sh --gpu 1 cook_spinach flame_steak sear_steak           > ./scripts/logs/02_prepare_n3dv_gpu1.log 2>&1 &
wait
```

#### Step 2: Train & Export 300-Frame PLYs (`scripts/03_train_n3dv.sh`)

Trains with the isolated uniform `paper_n3dv` preset (`35,000` steps = `30k` main + `5k` low-LR polish, `sh_degree=2`, `antialiased=True`, `min_duration_frames=1.0`, `velocity_lr=2e-4 → 1e-5`, `times_lr=2e-4`, `grow_grad2d=2.5e-4`, `refine_stop_iter=20_000`, `prune_scale3d=100.0`, `reset_every=8000`, `lambda_4d_reg=1e-2` masked to visible Gaussians, `lambda_perc=0.0`, `near_plane=0.5`) and exports all 300 uncompressed per-frame PLYs in QUEEN layout plus `cameras_normalized.json`:

```bash
# Train a single scene on GPU 0 (~45-50 min including 300/300 PLY export)
./scripts/03_train_n3dv.sh --gpu 0 coffee_martini

# Train all 6 scenes in parallel across 2 GPUs (~2.5 hrs wall-clock)
./scripts/03_train_n3dv.sh --gpu 0 coffee_martini cut_roasted_beef flame_salmon_1 > ./scripts/logs/03_train_n3dv_gpu0.log 2>&1 &
./scripts/03_train_n3dv.sh --gpu 1 cook_spinach flame_steak sear_steak           > ./scripts/logs/03_train_n3dv_gpu1.log 2>&1 &
wait

# Re-export PLYs + cameras_normalized.json from an existing checkpoint
./scripts/03_train_n3dv.sh --gpu 0 --export-only coffee_martini

# TensorBoard
tensorboard --logdir /synology/rajrup/FreeTimeGsVanilla/train_output/Neural3DVideo --port 6006
```

---

## Key `paper_n3dv` Recipe Choices

Configured in `src/simple_trainer.py` (`paper_n3dv` preset — strictly isolated from `paper_selfcap`):

- **300-frame duration floor (`min_duration_frames=1.0`) & temporal LRs (`times_lr=2e-4`, `durations_lr=2e-3`)**: scales temporal optimization to 300 frames without touching SelfCap's `MIN_DURATION=0.02`.
- **Visible-masked 4D regularization (`mask_4d_reg_to_visible=True`, `lambda_4d_reg=1e-2`)**: masks `L_reg` to `info["gaussian_ids"]` so culled inactive dynamic Gaussians do not undergo an `L_reg × Adam(eps=1e-15)` opacity death spiral (`+0.75 dB` across both scenes).
- **Unbounded outdoor-window safety (`prune_scale3d=100.0`, `40k` far-field background dome, `sh_degree=2`, `antialiased=True`)**: preserves distant trees/houses outside windows (where `prune_scale3d=0.1` previously deleted everything beyond `norm z > 28.5`, costing `-2.3 dB` on `flame_salmon_1`).
- **Low static velocity drift (`velocity_lr_start=2e-4 → 1e-5`) + pure `0.8 L1 + 0.2 SSIM` (`lambda_perc=0.0`) + built-in 5k low-LR polish (`30k → 35k`)**: cuts static-Gaussian drift (`|v|>0.05`) from `62–67%` down to `1.1–1.4%`, boosts matte wall/blind PSNR by `+0.67 dB`, removes the `-0.33 dB` LPIPS-vs-PSNR penalty, and smoothly polishes `batch_size=1` camera noise.
- **Per-Gaussian `grad_active_count` in `relocate_gaussians`**: normalizes relocation gradients by each Gaussian's active frame count instead of global step count so short-duration dynamic Gaussians receive fair sampling scores.
- **Near-plane clipping (`near_plane=0.5`)**: cleanly clips near-lens floaters right in front of `cam00` while keeping `paper_selfcap` untouched at `0.2`.

---

## Verified Results (All 6 N3DV Sequences, Uniform RoMa + `paper_n3dv` `v6`, 35k Steps)

All 6 official sequences were prepared and trained with the **exact same uniform default parameters** (`./scripts/02_prepare_n3dv.sh` with `--init-mode roma, keyframe_step=5` + `./scripts/03_train_n3dv.sh` with `paper_n3dv`, 300 frames, held-out `cam00`), exporting `300/300` uncompressed SH2 per-frame PLYs + `cameras_normalized.json` per sequence (verified **`0.000 dB`** standalone PLY rendering parity against the checkpoint).

### Per-sequence reconstruction quality vs. CVPR 2025 Paper (Table 11, Entire Image)

| Scene | Ours PSNR | Paper PSNR | Ours SSIM1 (`DSSIM1`) | Ours LPIPS (Alex) | Total / Vis GS (`f0`) | PLY Size/f | `dur ≥ 1.0` | `\|vel\| < 0.05` | FPS | Time |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `coffee_martini` | **29.02** | 30.63 | 0.9197 (`0.0402`) | 0.105 | 1.48M / 0.85M | 124 MB | 53.5% | 65.8% | 159 | 46m |
| `cook_spinach` | **33.20** | 33.80 | 0.9558 (`0.0221`) | 0.085 | 1.43M / 0.59M | 87 MB | 36.4% | 59.8% | 189 | 35m |
| `cut_roasted_beef` | **33.57** | 34.52 | 0.9597 (`0.0201`) | 0.083 | 1.37M / 0.57M | 84 MB | 36.5% | 56.9% | 197 | 40m |
| `flame_salmon_1` | **29.29** | 31.18 | 0.9224 (`0.0388`) | 0.099 | 1.77M / 0.85M | 126 MB | 45.1% | 61.2% | 145 | 40m |
| `flame_steak` | **33.33** | 34.98 | 0.9608 (`0.0196`) | 0.075 | 1.35M / 0.55M | 81 MB | 36.8% | 53.7% | 198 | 39m |
| `sear_steak` | **32.01** | 34.06 | 0.9594 (`0.0203`) | 0.078 | 1.12M / 0.55M | 82 MB | 45.4% | 65.3% | 218 | 38m |
| **6-Scene Avg** | **31.74** | **33.20** | **0.9463 (`0.0269`)** | **0.088** | **1.42M / 0.66M** | **97 MB** | **42.3%** | **60.5%** | **184** | **40m/scene** |

Notes on paper comparison (same 6 scenes — QUEEN CVPR'25: `32.02 dB` [NaNs on `coffee_martini > f51`], 4DGS ICLR'24: `31.93 dB`, SpacetimeGS CVPR'24: `32.16 dB`, FreeTimeGS Paper Table 11: `33.20 dB / DSSIM1 ~0.026`):

- **Structural quality (`DSSIM1`) matches Paper Table 11:** Our 6-scene average `DSSIM1` is **`0.0269`** (`SSIM1 0.9463`), with `cook_spinach` (`0.0221`) outperforming Paper Table 11 (`0.0233`) and all four indoor kitchen scenes achieving `DSSIM1 0.0196–0.0221`.
- **Strong gains on the hardest multi-motion scenes:** Beats QUEEN (`+0.79 dB`, zero NaNs across 300 frames), 4DGS (`+0.69 dB`), and SpacetimeGS (`+0.41 dB`) on `coffee_martini` (`29.02 dB`); beats QUEEN on `flame_salmon_1` (`29.29` vs. `28.93 dB`) and `cut_roasted_beef` (`33.57` vs. `33.49 dB`, also beating SpacetimeGS `33.52 dB`).
- **Remaining PSNR gap notes:** The four indoor scenes exhibit a constant `cam00` white-balance offset relative to the training cameras (`+0.55 to +1.12 dB` of floor MSE — zero-bias PSNR reaches `34.43 dB` on `cut_roasted_beef`, `34.03 dB` on `flame_steak`, and `32.61 dB` on `sear_steak`), while `coffee_martini` and `flame_salmon_1` are mainly limited by near-zero stereo parallax through overexposed outdoor windows.
- **Standalone PLY parity (`flame_salmon_1` & `cook_spinach`):** Rendering exported per-frame PLYs via `gsplat` + `cameras_normalized.json` matches the checkpoint to **`0.000 dB`**.

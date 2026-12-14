# FreeTimeGsVanilla on SelfCap Dataset

Reproducible pipeline to extract, prepare, train, and export uncompressed per-frame 3D Gaussian PLYs for the **SelfCap** dataset using `FreeTimeGsVanilla` (CVPR 2025 FreeTimeGS protocol), structured for downstream codec evaluation (LiVoGS and baselines).

*(Original upstream repository README is preserved at `README_Backup.md`.)*

---

## Directory Layout

All storage paths are centralized in `scripts/selfcap_config.sh` (and can be overridden via environment variables):

```text
/synology/rajrup/Datasets/SelfCap-Dataset/
├── tar/                                     # Downloaded Hugging Face .tar.gz archives
├── corgi-release/                           # Extracted raw releases (videos/, pcds/, dense_pcds/, optimized/)
├── hair-release/                            #   (hair-calib/optimized merged automatically if missing)
└── bike-release/

/synology/rajrup/FreeTimeGsVanilla/
├── SelfCap_Dataset_processed/               # Prepared sequences (one folder per sequence)
│   ├── corgi1/
│   │   ├── images/<cam>/000000.png ...      # Undistorted (blank_pixels=0) & resized (INTER_AREA)
│   │   ├── sparse/0/{cameras,images,points3D}.bin   # PINHOLE COLMAP model
│   │   ├── init_4d.npz                      # RoMa 4D init (150k static + 250k dynamic, pcd_step=3, denoised vel)
│   │   ├── sync.json                        # Per-camera temporal offsets in seconds (60 FPS)
│   │   └── selfcap_meta.json
│   ├── corgi2/
│   ├── dance1/
│   ├── dance2/
│   ├── bike1/
│   └── bike2/
└── train_output/SelfCap/                    # Trained checkpoints & per-frame PLY dumps
    └── <scene>/
        ├── cameras_normalized.json          # Normalized camera poses & intrinsics for standalone eval
        ├── cfg.yml
        ├── ckpts/ckpt_29999.pt
        ├── stats/val_step29999.json
        └── frames/
            ├── 0000/point_cloud/iteration_30000/point_cloud.ply
            ├── 0001/point_cloud/iteration_30000/point_cloud.ply
            └── ...
            └── 0059/point_cloud/iteration_30000/point_cloud.ply
```

---

## Official SelfCap Evaluation Protocol (CVPR 2025 FreeTimeGS)

From `SelfCap-Dataset/README.md` (undistortion with `blank_pixels=0`, followed by `cv2.INTER_AREA` downsampling when ratio is `0.5`):

| Sequence | Raw Release | Test View | Source Frames | Downsample | Output Res | Paper PSNR (Table 10) |
| --- | --- | --- | --- | --- | --- | --- |
| `corgi1` | `corgi-release` | `0007` | `[200, 260)` | `0.5×` | 1920×1080 | 28.90 dB |
| `corgi2` | `corgi-release` | `0007` | `[2950, 3010)` | `0.5×` | 1920×1080 | 29.96 dB |
| `dance1` | `hair-release` | `0015` | `[4120, 4180)` | `0.5×` | 1920×1080 | 27.66 dB |
| `dance2` | `hair-release` | `0015` | `[5530, 5590)` | `0.5×` | 1920×1080 | 27.85 dB |
| `bike1` | `bike-release` | `0009` | `[8900, 8960)` | `1.0×` | 1080×1080 | 24.96 dB |
| `bike2` | `bike-release` | `0009` | `[30020, 30080)` | `1.0×` | 1080×1080 | 25.67 dB |

*(Note: `dance3` and `dance4` from Table 10 are not released on Hugging Face.)*

---

## 1. Environment Setup (`freetimegs`, Python 3.12 + CUDA 12.6)

```bash
conda create -n freetimegs python=3.12 -y
conda activate freetimegs

pip install --upgrade pip setuptools wheel ninja
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu126
pip install "numpy==1.26.4" scipy scikit-learn tqdm "torchmetrics[image]==1.4.3" lpips \
  opencv-python "tyro>=0.8.8" Pillow plyfile tensorboard tensorly pyyaml matplotlib \
  natsort "imageio[ffmpeg]" pycolmap viser "nerfview==0.0.2" open3d plotly
pip install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.6.0+cu126.html

CUDA_HOME=/home/rajrup/cuda-12.6 PATH=/home/rajrup/cuda-12.6/bin:$PATH TORCH_CUDA_ARCH_LIST="8.9" \
pip install --no-build-isolation \
  "git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157" \
  "gsplat==1.5.3"
pip install --no-deps romatch && pip install einops timm kornia loguru albumentations
```

*(Pretrained RoMa weights are cached locally under `/home/rajrup/Project/FreeTimeGsVanilla/model/checkpoints/` — gitignored.)*

Verify installation & CPU unit tests (`57/57 OK`):

```bash
cd /home/rajrup/Project/FreeTimeGsVanilla
python -m unittest discover -s tests -q
```

---

## 2. Download SelfCap Dataset

```bash
conda activate livogs_cu12
hf auth login
hf download zju3dv/SelfCap-Dataset \
  --repo-type dataset \
  --local-dir /synology/rajrup/Datasets/SelfCap-Dataset/tar
```

---

## 3. Run the Pipeline (`scripts/`)

All scripts live in `scripts/` and automatically resolve the `freetimegs` conda Python binary and shared paths from `scripts/selfcap_config.sh`. Both `scripts/02_prepare_selfcap.sh` (default `--init-mode roma`, `pcd_step=3`) and `scripts/03_train_selfcap.sh` (uniform `paper_selfcap` `v9` preset) now default to our **promoted uniform RoMa + `paper_selfcap` recipe** — identical hyperparameters across all 6 SelfCap scenes. Pass `--dry-run` to preview commands before executing.

### Quick Start: Rebuild RoMa Init & Train All 6 SelfCap Sequences

When undistorted PNGs, `sparse/0/`, and `sync.json` are already extracted under `SelfCap_Dataset_processed/<scene>/`, pass `--skip-images` in Step 2 to rebuild only `init_4d.npz` with RoMa (~5–6 min/scene):

```bash
cd /home/rajrup/Project/FreeTimeGsVanilla
mkdir -p ./scripts/logs

# --- Single GPU (GPU 0): ~33 min RoMa prep + ~3.0 hrs training & 60/60 PLY export ---
./scripts/02_prepare_selfcap.sh --gpu 0 --skip-images --all 2>&1 | tee ./scripts/logs/02_prepare_selfcap_roma.log

./scripts/03_train_selfcap.sh --gpu 0 --all 2>&1 | tee ./scripts/logs/03_train_selfcap_roma.log
```

If both GPUs are free, run in parallel (~18 min prep + ~1.5 hrs training wall-clock):

```bash
./scripts/02_prepare_selfcap.sh --gpu 0 --skip-images corgi1 corgi2 bike1 > ./scripts/logs/02_prepare_selfcap_gpu0.log 2>&1 &
./scripts/02_prepare_selfcap.sh --gpu 1 --skip-images dance1 dance2 bike2 > ./scripts/logs/02_prepare_selfcap_gpu1.log 2>&1 &
wait

./scripts/03_train_selfcap.sh --gpu 0 corgi1 corgi2 bike1 > ./scripts/logs/03_train_selfcap_gpu0.log 2>&1 &
./scripts/03_train_selfcap.sh --gpu 1 dance1 dance2 bike2 > ./scripts/logs/03_train_selfcap_gpu1.log 2>&1 &
wait
```

### Step 1: Extract `.tar.gz` Archives (`scripts/01_extract_selfcap.sh`)

Extracts from `/synology/rajrup/Datasets/SelfCap-Dataset/tar/` into `/synology/rajrup/Datasets/SelfCap-Dataset/`, automatically skips already-extracted directories (use `--force` to overwrite), merges `hair-calib/optimized/` into `hair-release/optimized/`, and validates payloads against the known upstream trailing gzip CRC quirk on `corgi-release.tar.gz`:

```bash
cd /home/rajrup/Project/FreeTimeGsVanilla

# Extract archives for a single sequence (e.g. corgi1 -> corgi-release)
./scripts/01_extract_selfcap.sh corgi1

# Extract all 3 releases needed for the 6 CVPR 2025 sequences (corgi, hair+calib, bike)
./scripts/01_extract_selfcap.sh --paper

# Or extract every archive in tar/ (including bar, dance, yoga+calib)
./scripts/01_extract_selfcap.sh --all
```

### Step 2: Prepare Dataset & RoMa 4D Init (`scripts/02_prepare_selfcap.sh`)

Extracts the exact 60-frame window per sequence, undistorts (`blank_pixels=0`), resizes (`INTER_AREA`), generates PINHOLE COLMAP `sparse/0/{cameras,images,points3D}.bin`, copies `sync.json`, and runs **RoMa dense multi-view triangulation + spatially median-denoised `kf → kf+3` velocities** (`--init-mode roma` default, uniform `pcd_step=3` = 21 keyframes, `150k` static + `250k` dynamic = `400k` pts, `dyn_dur = 2.4f`, sync-filtered training pairs strictly excluding the held-out test view) to write `init_4d.npz` into `/synology/rajrup/FreeTimeGsVanilla/SelfCap_Dataset_processed/<scene>/`:

```bash
# Prepare a single scene from scratch on GPU 0 (uses --init-mode roma, pcd_step=3 by default)
./scripts/02_prepare_selfcap.sh --gpu 0 corgi1

# Rebuild ONLY init_4d.npz with RoMa when images/ & sparse/0/ already exist (~5-6 min/scene)
./scripts/02_prepare_selfcap.sh --gpu 0 --skip-images corgi1 dance1 bike1 bike2 2>&1 | tee ./scripts/logs/02_prepare_selfcap_roma.log

# Prepare all 6 scenes from scratch on GPU 0
./scripts/02_prepare_selfcap.sh --gpu 0 --all --workers 8 2>&1 | tee ./scripts/logs/02_prepare_selfcap_all.log
```

Useful options: `--gpu ID` (CUDA device for RoMa triangulation), `--skip-images` (skip ffmpeg/undistortion when `images/` already exist), `--init-mode roma|dense_plus_dynamic|all_pcds` (default `roma`), `--pcd-step N` (default `3` uniformly in `roma` mode), `--workers 8`, `--overwrite`.

### Step 3: Train & Dump Per-Frame PLYs (`scripts/03_train_selfcap.sh`)

Trains with the promoted uniform `paper_selfcap` (`v9`) recipe (`30,000` steps, `sync.json` continuous per-camera timestamps at 60 FPS, `sh_degree=2`, `antialiased=True`, `near_plane=0.2`, `lambda_4d_reg=1e-2` masked to visible Gaussians, `lambda_perc=0.0`, `reset_every=3000 / pause=1000 / refine_stop=16500`, `grow_grad2d=3.5e-4`, `prune_scale3d=0.15`, `velocity_lr=6e-4 → 2e-5`, `times_lr=5e-4`, `durations_lr=2e-3`, VGG LPIPS eval) and exports full uncompressed SH2 per-frame PLYs in QUEEN layout:

`<result_dir>/frames/<frame:04d>/point_cloud/iteration_30000/point_cloud.ply`

plus `<result_dir>/cameras_normalized.json` (including per-camera `sync_offset_sec` / `sync_offset_frames` and `export_time_offset_frames`).

```bash
# Train & export a single sequence on GPU 0 (~31-38 min including 60/60 PLY export)
./scripts/03_train_selfcap.sh --gpu 0 corgi1

# Train all 6 official sequences in parallel across 2 GPUs (~1.8 hrs wall-clock, balanced load)
./scripts/03_train_selfcap.sh --gpu 0 corgi1 corgi2 bike1 2>&1 | tee ./scripts/logs/03_train_selfcap_gpu0.log
./scripts/03_train_selfcap.sh --gpu 1 dance1 dance2 bike2 2>&1 | tee ./scripts/logs/03_train_selfcap_gpu1.log

./scripts/03_train_selfcap.sh --gpu 0 corgi1 dance1 bike1 bike2 2>&1 | tee ./scripts/logs/03_train_selfcap_roma.log

# Or train all 6 official sequences sequentially on GPU 0 (~3.5 hrs)
./scripts/03_train_selfcap.sh --gpu 0 --all 2>&1 | tee ./scripts/logs/03_train_selfcap_all.log

# Re-export PLYs + cameras_normalized.json from an existing checkpoint (no retraining)
./scripts/03_train_selfcap.sh --gpu 0 --export-only corgi1

# TensorBoard
tensorboard --logdir /synology/rajrup/FreeTimeGsVanilla/train_output/SelfCap --port 6006
```

*(Note: `sync.json`, `near_plane=0.2`, `sh_degree=2`, `antialiased=True`, and all `v9` settings are baked into `paper_selfcap` by default — no extra CLI flags are needed. Pass `-- --no-use-sync-json` only if you want to disable temporal sync for ablation. If retraining into existing output directories and you want fresh TensorBoard curves, remove `<result_dir>/tb` first.)*

---

## Key `paper_selfcap` Recipe Choices (Promoted Uniform `v9`)

Configured in `src/simple_trainer.py` (`paper_selfcap` preset):

- **RoMa dense 4D initialization (`init_mode="roma"`, `pcd_step=3`)**: triangulates `150k` static anchor points + `250k` dynamic points across 21 keyframes (`dyn_dur=2.4f`) with spatially median-denoised `kf → kf+3` velocities, filtering camera pairs by `sync.json` difference and strictly excluding the held-out evaluation camera.
- **Multi-camera temporal sync (`use_sync_json=True`, `video_fps=60.0`)**: loads `<data_dir>/sync.json` (offsets in seconds, spanning `1.48–4.35` frames across SelfCap cameras) and shifts every train/val timestamp via `t = (frame - fps * sync[cam]) / (N - 1)`. Per-frame PLY export aligns timestamps to the held-out test camera (`export_frame_shift = -fps * sync[test_cam]`) and records sync metadata in `cameras_normalized.json`.
- **360°-safe opacity reset & scale pruning (`reset_every=3000`, `pause_refine_after_reset=1000`, `refine_stop_iter=16500`, `prune_scale3d=0.15`, `grow_grad2d=3.5e-4`, `near_plane=0.2`)**: runs 5 opacity resets up to step `15k` with zero un-reset densification tail and pauses `relocate_gaussians` during post-reset pruning (`in_reset_pause`), completely eliminating near-camera floaters while preserving short-duration dynamic Gaussians (`dur p50 ≈ 4.8f` on `dance2`).
- **Visible-masked 4D regularization (`mask_4d_reg_to_visible=True`, `lambda_4d_reg=1e-2`, `lambda_duration_reg=0.0`)**: prevents `L_reg × Adam` opacity decay on culled inactive dynamic Gaussians while preserving long-lived static background Gaussians (`dur ≥ 1.0 ≈ 60–62%`) and low static drift (`|vel| < 0.05 ≈ 85%`) for downstream LiVoGS inter-frame coding.
- **Balanced temporal & view-dependent LRs (`sh_degree=2`, `antialiased=True`, `velocity_lr=6e-4 → 2e-5`, `times_lr=5e-4`, `durations_lr=2e-3`, `lambda_perc=0.0`)**: matches `paper_n3dv`'s SH2 compactness and antialiased rasterization, avoids SH3 view overfitting on 23-camera rigs, removes the LPIPS-vs-PSNR training penalty (keeping VGG LPIPS for evaluation), and cuts training time nearly in half (`~31–35 min` vs `~61–65 min`).
- **Lossless per-frame PLY export**: `--no-export-ply-compact --export-ply-layout frames --export-ply-opacity-threshold 0.0039` (matches `gsplat`'s `1/255` alpha culling cutoff; verified `+0.0000 dB` standalone parity vs. checkpoint).

---

## Verified Results (All 6 SelfCap Sequences, Uniform RoMa + `paper_selfcap` `v9`, 30k Steps)

All 6 official sequences were prepared and trained with the **exact same uniform default parameters** (`./scripts/02_prepare_selfcap.sh` with `--init-mode roma, pcd_step=3` + `./scripts/03_train_selfcap.sh` with `paper_selfcap`), exporting `60/60` uncompressed SH2 per-frame PLYs + `cameras_normalized.json` per sequence (verified **`+0.0000 dB`** standalone PLY rendering parity against the checkpoint).

### Per-sequence reconstruction quality vs. CVPR 2025 Paper (Table 10, Entire Image)

| Scene | `pcd_step` | Ours PSNR | Paper PSNR | Ours SSIM1 (`dr=1.0`) | Ours SSIM2 (`dr=2.0`) | Paper SSIM2 | Ours LPIPS (VGG) | Paper LPIPS | Total / Vis GS (`f0`) | PLY Size/f | `dur ≥ 1.0` | `\|vel\| < 0.05` | Time |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `corgi1` | 3 | **27.27** | 28.90 | 0.8909 | 0.9405 | 0.956 | 0.211 | 0.158 | 1.68M / 1.41M | 209 MB | 72.2% | 90.6% | 36m |
| `corgi2` | 3 | **28.46** | 29.96 | 0.8948 | 0.9424 | 0.959 | 0.204 | 0.160 | 1.69M / 1.33M | 199 MB | 62.2% | 85.7% | 31m |
| `dance1` | 3 | **27.99** | 27.66 | 0.9312 | **0.9590** | 0.953 | **0.173** | 0.234 | 2.43M / 1.72M | 258 MB | 57.4% | 85.4% | 39m |
| `dance2` | 3 | **27.44** | 27.85 | 0.9254 | **0.9544** | 0.953 | **0.180** | 0.232 | 2.39M / 1.72M | 258 MB | 59.8% | 84.8% | 35m |
| `bike1` | 3 | **25.60** | 24.96 | 0.8994 | 0.9429 | 0.946 | 0.212 | 0.199 | 0.87M / 0.63M | 95 MB | 61.3% | 89.3% | 20m |
| `bike2` | 3 | **24.05** | 25.67 | 0.9072 | **0.9471** | 0.937 | **0.209** | 0.221 | 0.96M / 0.55M | 83 MB | 38.8% | 63.9% | 21m |
| **6-Scene Avg** | **3** | **26.80** | **27.50** | **0.9081** | **0.9477** | **0.951** | **0.198** | **0.201** | **1.67M / 1.23M** | **184 MB** | **58.6%** | **83.3%** | **30m/scene** |

Notes on paper comparison (same 6 scenes from Table 10 — Paper `4DGS`: `25.87 dB / 0.924 / 0.242`, Paper `STGS`: `24.77 dB / 0.894 / 0.291`):

- **Overall gain over previous `dense_pcds` + `reset=100k` baseline (`26.16 dB / SSIM1 0.8932 / SSIM2 0.939 / LPIPS 0.200 / 2.10M GS`):** RoMa 4D init + uniform `v9` adds **+0.64 dB** average PSNR (up to **+1.61 dB** on `bike1`, **+1.14 dB** on `dance2`, **+0.99 dB** on `dance1`, **+0.66 dB** on `corgi2`), **+0.0150** SSIM1, **+0.0087** SSIM2, and **-0.002** LPIPS while cutting Gaussian count by **20%** (`2.10M → 1.67M`), training time nearly in half (`54m → 30m/scene`), and dramatically boosting temporal stability (`dur ≥ 1.0`: `38.5% → 58.6%`, `|vel| < 0.05`: `57.9% → 83.3%`).
- **vs. CVPR 2025 FreeTimeGS Paper (Table 10):** Outperforms the paper outright in PSNR on `dance1` (`27.99` vs. `27.66 dB`) and `bike1` (`25.60` vs. `24.96 dB`), in SSIM2 on 3 of 6 scenes (`dance1`, `dance2`, `bike2`), and in 6-scene average LPIPS (`0.198` vs. `0.201`), while sitting within `0.70 dB` average PSNR and `0.003` average SSIM2 — and clearly beating Paper `4DGS` (`+0.93 dB`) and `STGS` (`+2.03 dB`).
- **Remaining gap notes:** `bike2`'s PSNR is primarily capped by a physical brightness offset on held-out camera `0009` (it already beats Paper on SSIM2 `0.9471` and LPIPS `0.209`); `corgi1` peaked at `28.00 dB` at 20k before an oblique overhead concrete-beam exposure shift lowered 30k PSNR to `27.27 dB` while foreground sharpness/SSIM continued improving (`SSIM1 0.8909`, `SSIM2 0.9405`).
- **Standalone PLY parity (`corgi2` & `dance2`):** Rendering exported per-frame PLYs via `gsplat` + `cameras_normalized.json` (with test-camera-aligned timestamps) matches the checkpoint to **`+0.0000 dB`**.

### LiVoGS Intra vs. Inter-Frame Pilot Benchmark (`corgi1`, frames `0..9`, `gop_size=10`, KLT15 + ANS, `normalize_sh=False`)

Uncompressed per-frame input: mean `1,010,256` Gaussians (`238.4 MB/frame`). Representative QP: `quats=0.05, scales=0.005, opacity=0.05, sh_dc=0.02, sh_rest=0.05`, `tol_scale=2.0`.

| Octree Depth | Mean `Nvox` | Intra (KB/f) | Inter-v1 (KB/f) | Overlap / Unchanged | Inter-v2 `W=8` (KB/f, P-frame) | Inter Savings vs. Intra |
| --- | --- | --- | --- | --- | --- | --- |
| `J=12` | 810,879 | 7,368.8 (43 ms) | 2,076.2 (45 ms) | 86.4% / **82.1%** | **1,721.7** (P: 1,101.4, 43 ms) | v1: **-71.8%**, v2: **-76.6%** |
| `J=13` | 949,477 | 8,927.2 (48 ms) | 3,188.0 (49 ms) | 76.6% / **73.8%** | **2,379.7** (P: 1,662.7, 51 ms) | v1: **-64.3%**, v2: **-73.3%** |
| `J=14` | 995,623 | 9,736.5 (50 ms) | 4,552.5 (74 ms) | 62.9% / **61.7%** | **2,966.1** (P: 2,227.4, 72 ms) | v1: **-53.2%**, v2: **-69.5%** |

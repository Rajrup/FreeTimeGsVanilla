#!/usr/bin/env python3
"""
Prepare Neural 3D Video (N3DV / DyNeRF) sequences for FreeTimeGsVanilla.

Treats the existing QUEEN preprocessed dataset directory as strictly read-only:
  /synology/rajrup/Queen/Neural_3D_Video/<scene>/

Writes a fresh, self-contained FreeTimeGsVanilla dataset directory:
  /synology/rajrup/FreeTimeGsVanilla/Neural3DVideo_processed/<scene>/
    ├── images/
    │   ├── cam00 -> /synology/rajrup/Queen/Neural_3D_Video/<scene>/cam00/images
    │   ├── cam01 -> ...
    │   └── ...
    ├── sparse/0/{cameras,images,points3D}.bin    # PINHOLE, nested camXX/0000.png
    ├── init_4d.npz                               # Static anchor + 4D keyframe points + vel
    └── n3dv_meta.json

4D initialization modes:
  - colmap_keyframes (default): Fixed-pose COLMAP GPU SIFT triangulation across keyframes
    (e.g. every 10 frames across 0..299), separated into voxel-deduplicated static anchors
    (duration=2.0) and localized dynamic 4D primitives with kNN velocity estimation.
  - roma: Dense RoMa multi-view matching + 3D triangulation (Paper Section 3.2) across
    keyframes + consecutive (kf+1) velocity pairs, strictly excluding the held-out test view.
  - sparse_only: Fast CPU-only init from sparse/0/points3D.bin (for tests/debugging).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image as PILImage
from plyfile import PlyData
from scipy.spatial import cKDTree

# Reuse COLMAP binary writer & rotation utilities from prepare_selfcap
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from prepare_selfcap import Camera, Image, Point3D, rotmat2qvec, write_model  # noqa: E402

try:
    import pycolmap
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("pycolmap is required for prepare_n3dv.py") from exc


DEFAULT_SOURCE_ROOT = Path("/synology/rajrup/Queen/Neural_3D_Video")
DEFAULT_OUTPUT_ROOT = Path("/synology/rajrup/FreeTimeGsVanilla/Neural3DVideo_processed")
DEFAULT_COLMAP_BIN = Path("/home/rajrup/tools/colmap_install/bin/colmap")

N3DV_SCENES: Dict[str, Dict[str, object]] = {
    "coffee_martini": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
    "cook_spinach": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
    "cut_roasted_beef": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
    "flame_salmon_1": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
    "flame_steak": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
    "sear_steak": {"test_cam": "cam00", "n_frames": 300, "fps": 30.0},
}


def discover_n3dv_cameras(source_dir: Path) -> List[str]:
    """Return sorted camera directory names (e.g. ['cam00', 'cam01', ...])."""
    cams = sorted(
        p.name
        for p in source_dir.iterdir()
        if p.is_dir() and p.name.startswith("cam") and (p / "images").is_dir()
    )
    if not cams:
        raise FileNotFoundError(f"No cam*/images directories found under {source_dir}")
    return cams


def link_n3dv_images(
    source_dir: Path,
    output_dir: Path,
    cameras: Sequence[str],
    n_frames: int,
    overwrite: bool = False,
) -> Tuple[int, int]:
    """Create read-only directory symlinks output_dir/images/<cam> -> source_dir/<cam>/images.

    Never modifies or deletes anything inside source_dir. Returns (width, height).
    """
    images_root = output_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    width = height = 0
    for cam in cameras:
        src_cam_images = (source_dir / cam / "images").resolve()
        if not src_cam_images.is_dir():
            raise FileNotFoundError(f"Missing source camera images dir: {src_cam_images}")

        # Verify first & last frame exist
        first_frame = src_cam_images / "0000.png"
        last_frame = src_cam_images / f"{n_frames - 1:04d}.png"
        if not first_frame.is_file():
            raise FileNotFoundError(f"Missing frame 0 image: {first_frame}")
        if not last_frame.is_file():
            raise FileNotFoundError(f"Missing last frame image ({n_frames - 1}): {last_frame}")

        if width == 0:
            with PILImage.open(first_frame) as im:
                width, height = im.size

        dst_link = images_root / cam
        if dst_link.is_symlink():
            if dst_link.resolve() == src_cam_images and not overwrite:
                continue
            dst_link.unlink()  # Safe: removes symlink only, never target contents
        elif dst_link.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Non-symlink path exists at {dst_link}; pass --overwrite to replace."
                )
            shutil.rmtree(dst_link)

        os.symlink(src_cam_images, dst_link, target_is_directory=True)

    return width, height


def load_source_colmap_cameras(
    source_dir: Path,
    cameras: Sequence[str],
    verify_pixel_match: bool = True,
) -> Tuple[
    List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    np.ndarray,
    np.ndarray,
]:
    """Load verified source COLMAP poses/intrinsics and map r_XXX.png -> sorted camXX names.

    Prefers source_dir/sparse_/ (exact LLFF poses_bounds.npy poses; source_dir/colmap/sparse/0
    in QUEEN's folder can have scrambled image_id pose assignments) and cross-checks camera
    centers against poses_bounds.npy when present.

    Returns:
        cam_entries: list of (cam_name, K(3,3), R(3,3), t(3,), width, height)
        sparse_xyz: (M, 3) float32
        sparse_rgb: (M, 3) float32 in [0, 1]
    """
    sparse_src = source_dir / "sparse_"
    if not sparse_src.is_dir():
        sparse_src = source_dir / "colmap" / "sparse" / "0"
    if not sparse_src.is_dir():
        raise FileNotFoundError(f"Source COLMAP sparse model not found under {source_dir}")

    rec = pycolmap.Reconstruction(str(sparse_src))
    col_images = sorted(rec.images.values(), key=lambda im: im.name)
    if len(col_images) != len(cameras):
        raise ValueError(
            f"Camera count mismatch in {source_dir}: "
            f"COLMAP ({sparse_src.name}) has {len(col_images)} images vs {len(cameras)} camXX folders"
        )

    pb_path = source_dir / "poses_bounds.npy"
    poses_bounds = np.load(pb_path) if pb_path.is_file() else None
    if poses_bounds is not None and len(poses_bounds) != len(cameras):
        raise ValueError(
            f"poses_bounds.npy length {len(poses_bounds)} != {len(cameras)} cameras in {source_dir}"
        )

    col_imgs_dir = source_dir / "colmap" / "images"
    cam_entries: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    for idx, (im, cam_name) in enumerate(zip(col_images, cameras)):
        if verify_pixel_match and col_imgs_dir.is_dir():
            p_col = col_imgs_dir / im.name
            p_cam = source_dir / cam_name / "images" / "0000.png"
            if p_col.is_file() and p_cam.is_file():
                a = np.asarray(PILImage.open(p_col))
                b = np.asarray(PILImage.open(p_cam))
                if a.shape != b.shape or not np.array_equal(a, b):
                    mad = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
                    raise ValueError(
                        f"Pixel mismatch verifying {im.name} -> {cam_name}/0000.png "
                        f"(shapes {a.shape} vs {b.shape}, MAD={mad:.4f})"
                    )

        cam = rec.cameras[im.camera_id]
        fx = float(cam.focal_length_x)
        fy = float(cam.focal_length_y)
        cx = float(cam.principal_point_x)
        cy = float(cam.principal_point_y)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64).reshape(3)

        if poses_bounds is not None:
            cam_center = -(R.T @ t)
            pb_center = poses_bounds[idx, :15].reshape(3, 5)[:, 3]
            err = float(np.abs(cam_center - pb_center).max())
            if err > 1e-3:
                raise ValueError(
                    f"Pose mismatch for {cam_name} ({im.name}) in {sparse_src}: "
                    f"center={cam_center} vs poses_bounds={pb_center} (max_err={err:.4f})"
                )

        cam_entries.append((cam_name, K, R, t, int(cam.width), int(cam.height)))

    if len(rec.points3D) > 0:
        pts_xyz = np.array([pt.xyz for pt in rec.points3D.values()], dtype=np.float32)
        pts_rgb = np.array([pt.color for pt in rec.points3D.values()], dtype=np.float32) / 255.0
    else:
        pts_xyz = np.zeros((0, 3), dtype=np.float32)
        pts_rgb = np.zeros((0, 3), dtype=np.float32)

    return cam_entries, pts_xyz, pts_rgb


def load_ply_xyz_rgb(ply_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (xyz float32, rgb float32 in [0, 1]) from a standard PLY file."""
    if not ply_path.is_file():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if all(c in v.dtype.names for c in ("red", "green", "blue")):
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.float32)
        if rgb.max() > 1.0:
            rgb /= 255.0
    else:
        rgb = np.full_like(xyz, 0.5, dtype=np.float32)
    finite = np.isfinite(xyz).all(axis=-1) & np.isfinite(rgb).all(axis=-1)
    return xyz[finite], np.clip(rgb[finite], 0.0, 1.0)


def _compute_camera_reference_stats(
    cam_entries: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    ref_xyz: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Return (mean_camera_center, median_point_depth_from_cameras)."""
    centers = np.array([-(R.T @ t) for _, _, R, t, _, _ in cam_entries], dtype=np.float64)
    cam_center = centers.mean(axis=0)
    if len(ref_xyz) > 0:
        dists = np.linalg.norm(ref_xyz.astype(np.float64) - cam_center[None, :], axis=1)
        med_depth = float(np.median(dists))
    else:
        med_depth = 15.0
    return cam_center, max(med_depth, 1.0)


def triangulate_single_keyframe_colmap(
    frame_idx: int,
    source_dir: Path,
    cam_entries: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    colmap_bin: Path,
    max_num_features: int = 16384,
    max_reproj_error: float = 4.0,
    peak_threshold: float = 0.003,
    use_gpu: bool = True,
    gpu_index: int = 0,
    min_depth: float = 1.0,
    max_depth: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run fixed-pose COLMAP SIFT + exhaustive matching + triangulation on one keyframe."""
    cam_map = {c[0]: c for c in cam_entries}
    _, K0, _, _, W0, H0 = cam_entries[0]
    cam_params_str = f"{K0[0,0]:.6f},{K0[1,1]:.6f},{K0[0,2]:.6f},{K0[1,2]:.6f}"

    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    with tempfile.TemporaryDirectory(prefix=f"n3dv_tri_f{frame_idx:04d}_") as tmp_str:
        tmp = Path(tmp_str)
        img_dir = tmp / "images"
        sparse_in = tmp / "sparse_in"
        sparse_out = tmp / "sparse_out"
        img_dir.mkdir()
        sparse_in.mkdir()
        sparse_out.mkdir()
        db_path = tmp / "database.db"

        for cam_name, _, _, _, _, _ in cam_entries:
            src_img = (source_dir / cam_name / "images" / f"{frame_idx:04d}.png").resolve()
            os.symlink(src_img, img_dir / f"{cam_name}.png")

        gpu_flag = "1" if use_gpu else "0"
        gpu_idx_str = str(gpu_index) if use_gpu else "-1"

        # 1. Feature extraction with known PINHOLE intrinsics
        cmd_feat = [
            str(colmap_bin), "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_params", cam_params_str,
            "--SiftExtraction.use_gpu", gpu_flag,
            "--SiftExtraction.gpu_index", gpu_idx_str,
            "--SiftExtraction.max_num_features", str(max_num_features),
            "--SiftExtraction.peak_threshold", f"{peak_threshold:.5f}",
        ]
        subprocess.run(cmd_feat, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)

        # 2. Exhaustive matching across all ~18-21 views (with guided matching for denser tracks)
        cmd_match = [
            str(colmap_bin), "exhaustive_matcher",
            "--database_path", str(db_path),
            "--SiftMatching.use_gpu", gpu_flag,
            "--SiftMatching.gpu_index", gpu_idx_str,
            "--SiftMatching.guided_matching", "1",
        ]
        subprocess.run(cmd_match, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)

        # 3. Write sparse_in using exact database camera_id / image_id + known extrinsics
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        db_cams = cur.execute("SELECT camera_id, width, height FROM cameras").fetchall()
        db_imgs = cur.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
        conn.close()

        with open(sparse_in / "cameras.txt", "w") as f:
            f.write("# Camera list with one line of data per camera:\n")
            for cid, w, h in db_cams:
                f.write(
                    f"{cid} PINHOLE {w} {h} "
                    f"{K0[0,0]:.8f} {K0[1,1]:.8f} {K0[0,2]:.8f} {K0[1,2]:.8f}\n"
                )

        with open(sparse_in / "images.txt", "w") as f:
            f.write("# Image list with two lines of data per image:\n")
            for iid, name, cid in db_imgs:
                cam_name = Path(name).stem
                _, _, R, t, _, _ = cam_map[cam_name]
                q = rotmat2qvec(R)
                f.write(
                    f"{iid} {q[0]:.10f} {q[1]:.10f} {q[2]:.10f} {q[3]:.10f} "
                    f"{t[0]:.10f} {t[1]:.10f} {t[2]:.10f} {cid} {name}\n\n"
                )

        (sparse_in / "points3D.txt").write_text("# Empty points3D\n")

        # 4. Fixed-pose triangulation (locks extrinsics & intrinsics to source sparse/0)
        cmd_tri = [
            str(colmap_bin), "point_triangulator",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--input_path", str(sparse_in),
            "--output_path", str(sparse_out),
            "--clear_points", "1",
            "--refine_intrinsics", "0",
            "--Mapper.fix_existing_frames", "1",
            "--Mapper.ba_refine_focal_length", "0",
            "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", "0",
            "--Mapper.ba_global_max_num_iterations", "10",
            "--Mapper.filter_max_reproj_error", f"{max_reproj_error:.3f}",
            "--Mapper.tri_ignore_two_view_tracks", "0",
            "--Mapper.tri_min_angle", "1.0",
            "--Mapper.filter_min_tri_angle", "1.0",
        ]
        subprocess.run(cmd_tri, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)

        rec = pycolmap.Reconstruction(str(sparse_out))
        if len(rec.points3D) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        centers = np.array([-(R.T @ t) for _, _, R, t, _, _ in cam_entries], dtype=np.float64)
        cam_mean = centers.mean(axis=0)

        xyz_list, rgb_list = [], []
        for pt in rec.points3D.values():
            if pt.error > max_reproj_error:
                continue
            xyz = np.asarray(pt.xyz, dtype=np.float64)
            if not np.isfinite(xyz).all():
                continue
            dist = float(np.linalg.norm(xyz - cam_mean))
            if dist < min_depth or dist > max_depth:
                continue
            xyz_list.append(xyz.astype(np.float32))
            rgb_list.append((np.asarray(pt.color, dtype=np.float32) / 255.0).clip(0.0, 1.0))

        if not xyz_list:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        return np.stack(xyz_list, axis=0), np.stack(rgb_list, axis=0)


def _voxel_average(
    xyz: np.ndarray, rgb: np.ndarray, voxel_size: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate points by averaging xyz and rgb inside each 3D voxel."""
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    q = np.floor(xyz / voxel_size).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out_xyz = np.zeros((n_vox, 3), dtype=np.float64)
    out_rgb = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(out_xyz, inv, xyz)
    np.add.at(out_rgb, inv, rgb)
    out_xyz /= counts[:, None]
    out_rgb /= counts[:, None]
    return out_xyz.astype(np.float32), np.clip(out_rgb, 0.0, 1.0).astype(np.float32)


def compute_temporal_dynamic_masks(
    source_dir: Path,
    cam_entries: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    n_frames: int,
    n_sample_frames: int = 12,
    max_cams: int = 8,
    std_threshold: float = 0.035,
    downscale: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray]]:
    """Compute per-camera binary dynamic pixel masks from temporal std across frames.

    Because N3DV cameras are rigidly mounted, pixels with low temporal std across
    the 300-frame clip are guaranteed static background (walls, blinds, outdoor window,
    shelves, table), while high-std pixels isolate moving foreground (chef, hands,
    utensils, flames, steam). Returns list of (K_scaled, R, t, w_s, h_s, dyn_mask_bool).
    """
    frame_ids = np.linspace(0, max(n_frames - 1, 0), min(n_sample_frames, n_frames), dtype=int)
    frame_ids = sorted(set(int(f) for f in frame_ids))
    if len(frame_ids) < 2:
        return []

    cam_step = max(1, len(cam_entries) // max_cams)
    selected_cams = list(cam_entries[::cam_step])[:max_cams]
    masks = []
    for cam_name, K, R, t, W, H in selected_cams:
        w_s = max(W // downscale, 1)
        h_s = max(H // downscale, 1)
        stack = []
        for f in frame_ids:
            p = source_dir / cam_name / "images" / f"{f:04d}.png"
            if not p.is_file():
                continue
            with PILImage.open(p) as im:
                im_s = im.resize((w_s, h_s), PILImage.BILINEAR)
                stack.append(np.asarray(im_s, dtype=np.float32) / 255.0)
        if len(stack) < 2:
            continue
        arr = np.stack(stack, axis=0)  # (T, h_s, w_s, 3)
        # Max across RGB of temporal std captures color/intensity motion cleanly
        std_map = arr.std(axis=0).max(axis=-1)
        dyn = std_map >= std_threshold
        # Dilate by 1 pixel (4px at full res) to cover silhouette edges cleanly
        padded = np.pad(dyn, 1, mode="edge")
        dyn_dilated = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
            | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
            | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
        K_s = K.copy()
        K_s[0, :] *= float(w_s) / float(W)
        K_s[1, :] *= float(h_s) / float(H)
        masks.append((K_s, R, t, w_s, h_s, dyn_dilated))
    return masks


def _classify_dynamic_points_by_masks(
    xyz: np.ndarray,
    masks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray]],
    dyn_vote_thresh: float = 0.35,
) -> np.ndarray:
    """Return boolean mask (len(xyz),) where True = dynamic foreground, False = static background."""
    n = len(xyz)
    if n == 0 or not masks:
        return np.zeros((n,), dtype=bool)
    vis_votes = np.zeros((n,), dtype=np.int32)
    dyn_votes = np.zeros((n,), dtype=np.int32)
    pts = xyz.astype(np.float64)
    for K_s, R, t, w_s, h_s, dyn_mask in masks:
        pc = pts @ R.T + t[None, :]
        z = pc[:, 2]
        front = z > 1e-3
        if not front.any():
            continue
        uv = pc[front] @ K_s.T
        u = np.round(uv[:, 0] / uv[:, 2]).astype(np.int64)
        v = np.round(uv[:, 1] / uv[:, 2]).astype(np.int64)
        inb = (u >= 0) & (u < w_s) & (v >= 0) & (v < h_s)
        idx = np.flatnonzero(front)[inb]
        if len(idx) == 0:
            continue
        vis_votes[idx] += 1
        dyn_votes[idx] += dyn_mask[v[inb], u[inb]].astype(np.int32)
    ratio = dyn_votes.astype(np.float32) / np.maximum(vis_votes, 1).astype(np.float32)
    return (vis_votes > 0) & (ratio >= dyn_vote_thresh)


def build_n3dv_init_4d_npz(
    keyframe_clouds: Dict[int, Tuple[np.ndarray, np.ndarray]],
    sparse_xyz: np.ndarray,
    sparse_rgb: np.ndarray,
    extra_static_xyz: np.ndarray,
    extra_static_rgb: np.ndarray,
    n_frames: int,
    keyframe_step: int,
    med_depth: float,
    output_npz: Path,
    static_min_kf_count: int = 15,
    static_duration: float = 2.0,
    max_dynamic_pts: int = 0,
    seed: int = 42,
    temporal_masks: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Build FreeTimeGS init_4d.npz from multi-keyframe triangulated clouds + static anchors.

    When temporal_masks are provided (default for tripod-mounted N3DV cameras), classifies
    every triangulated point by projecting into multi-view temporal-std masks so ALL static
    background points (walls, blinds, outdoor window, furniture) merge into a single
    deduplicated static anchor (t=0.5, duration=2.0, vel=0) while ONLY truly moving
    foreground points become short-duration dynamic 4D primitives with kNN velocity.
    """
    span = float(max(n_frames - 1, 1))
    voxel_size = max(0.008 * med_depth, 1e-3)
    kf_list = sorted(keyframe_clouds.keys())
    rng = np.random.default_rng(seed)

    static_xyz_parts: List[np.ndarray] = []
    static_rgb_parts: List[np.ndarray] = []
    if len(sparse_xyz) > 0:
        static_xyz_parts.append(sparse_xyz)
        static_rgb_parts.append(sparse_rgb)
    if len(extra_static_xyz) > 0:
        static_xyz_parts.append(extra_static_xyz)
        static_rgb_parts.append(extra_static_rgb)

    dyn_per_kf: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if temporal_masks:
        for kf in kf_list:
            xyz_k, rgb_k = keyframe_clouds[kf]
            if len(xyz_k) == 0:
                dyn_per_kf[kf] = (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32))
                continue
            is_dyn = _classify_dynamic_points_by_masks(xyz_k, temporal_masks)
            if (~is_dyn).any():
                static_xyz_parts.append(xyz_k[~is_dyn])
                static_rgb_parts.append(rgb_k[~is_dyn])
            dyn_per_kf[kf] = (xyz_k[is_dyn], rgb_k[is_dyn])
    else:
        # Fallback when no images/masks available: voxel repetition across keyframes
        voxel_kf_counts: Dict[Tuple[int, int, int], int] = {}
        for kf in kf_list:
            xyz_k, _ = keyframe_clouds[kf]
            if len(xyz_k) == 0:
                continue
            q = np.unique(np.floor(xyz_k / voxel_size).astype(np.int64), axis=0)
            for row in map(tuple, q):
                voxel_kf_counts[row] = voxel_kf_counts.get(row, 0) + 1

        eff_min_kf = min(static_min_kf_count, max(len(kf_list) // 2 + 1, 1))
        static_voxels = {k for k, c in voxel_kf_counts.items() if c >= eff_min_kf} if len(kf_list) >= 3 else set()

        for kf in kf_list:
            xyz_k, rgb_k = keyframe_clouds[kf]
            if len(xyz_k) == 0:
                dyn_per_kf[kf] = (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32))
                continue
            if static_voxels:
                q = np.floor(xyz_k / voxel_size).astype(np.int64)
                is_static = np.array([tuple(row) in static_voxels for row in q], dtype=bool)
                if is_static.any():
                    static_xyz_parts.append(xyz_k[is_static])
                    static_rgb_parts.append(rgb_k[is_static])
                dyn_per_kf[kf] = (xyz_k[~is_static], rgb_k[~is_static])
            else:
                dyn_per_kf[kf] = (xyz_k, rgb_k)

    if static_xyz_parts:
        raw_s_xyz = np.concatenate(static_xyz_parts, axis=0)
        raw_s_rgb = np.concatenate(static_rgb_parts, axis=0)
        static_xyz, static_rgb = _voxel_average(raw_s_xyz, raw_s_rgb, voxel_size=0.5 * voxel_size)
    else:
        static_xyz = np.zeros((0, 3), dtype=np.float32)
        static_rgb = np.zeros((0, 3), dtype=np.float32)

    all_pos: List[np.ndarray] = []
    all_vel: List[np.ndarray] = []
    all_col: List[np.ndarray] = []
    all_t: List[np.ndarray] = []
    all_dur: List[np.ndarray] = []
    all_has_vel: List[np.ndarray] = []

    if len(static_xyz) > 0:
        all_pos.append(static_xyz)
        all_vel.append(np.zeros_like(static_xyz, dtype=np.float32))
        all_col.append(static_rgb)
        all_t.append(np.full((len(static_xyz), 1), 0.5, dtype=np.float32))
        all_dur.append(np.full((len(static_xyz), 1), static_duration, dtype=np.float32))
        all_has_vel.append(np.zeros((len(static_xyz),), dtype=bool))

    # 2. Dynamic 4D primitives with kNN velocity to next keyframe
    dyn_dur_val = float(min(0.5, max(1.5 * keyframe_step / span, 2.0 / span)))
    max_match_dist = 0.08 * med_depth
    per_kf_cap = (max_dynamic_pts // max(len(kf_list), 1)) if max_dynamic_pts > 0 else 0

    total_dyn = 0
    total_with_vel = 0
    for idx, kf in enumerate(kf_list):
        xyz_d, rgb_d = dyn_per_kf[kf]
        if len(xyz_d) == 0:
            continue
        if per_kf_cap > 0 and len(xyz_d) > per_kf_cap:
            sel = np.sort(rng.choice(len(xyz_d), size=per_kf_cap, replace=False))
            xyz_d = xyz_d[sel]
            rgb_d = rgb_d[sel]

        vel_d = np.zeros_like(xyz_d, dtype=np.float32)
        has_vel_d = np.zeros((len(xyz_d),), dtype=bool)
        if idx + 1 < len(kf_list):
            next_kf = kf_list[idx + 1]
            dt_frames = float(next_kf - kf)
            xyz_next, _ = keyframe_clouds[next_kf]
            if len(xyz_next) > 0 and dt_frames > 0:
                tree = cKDTree(xyz_next)
                dists, nn_idx = tree.query(xyz_d, k=1, workers=-1)
                valid = dists < max_match_dist
                if valid.any():
                    disp = xyz_next[nn_idx[valid]] - xyz_d[valid]
                    # init_common.read_init_arrays() multiplies velocities by target_span (N-1),
                    # so NPZ velocities MUST be in world units per frame (not per normalized time).
                    vel_d[valid] = (disp / dt_frames).astype(np.float32)
                    has_vel_d[valid] = True

        t_norm = float(kf) / span
        all_pos.append(xyz_d.astype(np.float32))
        all_vel.append(vel_d)
        all_col.append(rgb_d.astype(np.float32))
        all_t.append(np.full((len(xyz_d), 1), t_norm, dtype=np.float32))
        all_dur.append(np.full((len(xyz_d), 1), dyn_dur_val, dtype=np.float32))
        all_has_vel.append(has_vel_d)
        total_dyn += len(xyz_d)
        total_with_vel += int(has_vel_d.sum())

    if not all_pos:
        raise RuntimeError("No 3D points available to construct init_4d.npz")

    positions = np.concatenate(all_pos, axis=0).astype(np.float32)
    velocities = np.concatenate(all_vel, axis=0).astype(np.float32)
    colors = np.concatenate(all_col, axis=0).astype(np.float32)
    times = np.concatenate(all_t, axis=0).astype(np.float32)
    durations = np.concatenate(all_dur, axis=0).astype(np.float32)
    has_velocity = np.concatenate(all_has_vel, axis=0).astype(bool)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_npz,
        positions=positions,
        velocities=velocities,
        colors=colors,
        times=times,
        durations=durations,
        has_velocity=has_velocity,
        frame_start=np.int64(0),
        frame_end=np.int64(n_frames),
        time_denominator=np.float64(span),
        n_keyframes=np.int64(len(kf_list)),
        keyframe_step=np.int64(keyframe_step),
        mode="n3dv_colmap_keyframes" if kf_list else "n3dv_sparse_only",
    )

    stats = {
        "total_pts": int(len(positions)),
        "static_pts": int(len(static_xyz)),
        "dynamic_pts": int(total_dyn),
        "dynamic_with_vel": int(total_with_vel),
        "n_keyframes": int(len(kf_list)),
    }
    print(
        f"[Init4D] Saved {output_npz} | total={stats['total_pts']:,} "
        f"(static={stats['static_pts']:,}, dynamic={stats['dynamic_pts']:,}, "
        f"with_vel={stats['dynamic_with_vel']:,}, keyframes={stats['n_keyframes']})"
    )

    ref_xyz = static_xyz if len(static_xyz) > 0 else positions[: min(len(positions), 50_000)]
    ref_rgb = (
        (static_rgb if len(static_xyz) > 0 else colors[: len(ref_xyz)]) * 255.0
    ).clip(0, 255).astype(np.uint8)
    return ref_xyz, ref_rgb, stats


def write_n3dv_colmap_sparse(
    sparse_dir: Path,
    cam_entries: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    ref_xyz: np.ndarray,
    ref_rgb: np.ndarray,
    max_colmap_pts: int = 50_000,
) -> None:
    """Write COLMAP binary model (PINHOLE cameras, exact nested camXX/0000.png names)."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cameras: Dict[int, Camera] = {}
    images: Dict[int, Image] = {}
    for idx, (cam_name, K, R, t, W, H) in enumerate(cam_entries, start=1):
        cameras[idx] = Camera(
            id=idx,
            model="PINHOLE",
            width=int(W),
            height=int(H),
            params=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float64),
        )
        images[idx] = Image(
            id=idx,
            qvec=rotmat2qvec(R),
            tvec=t.astype(np.float64),
            camera_id=idx,
            name=f"{cam_name}/0000.png",
            xys=np.zeros((0, 2), dtype=np.float64),
            point3D_ids=np.zeros((0,), dtype=np.int64),
        )

    n_pts = len(ref_xyz)
    if n_pts > max_colmap_pts:
        step = max(1, n_pts // max_colmap_pts)
        sel = np.arange(0, n_pts, step)[:max_colmap_pts]
    else:
        sel = np.arange(n_pts)

    points3D: Dict[int, Point3D] = {}
    for pid, i in enumerate(sel, start=1):
        points3D[pid] = Point3D(
            id=pid,
            xyz=ref_xyz[i].astype(np.float64),
            rgb=ref_rgb[i].astype(np.uint8),
            error=0.0,
            image_ids=np.zeros((0,), dtype=np.int32),
            point2D_idxs=np.zeros((0,), dtype=np.int32),
        )

    write_model(cameras, images, points3D, str(sparse_dir), ext=".bin")
    print(f"[COLMAP] Wrote {len(cameras)} PINHOLE cameras and {len(points3D):,} 3D points to {sparse_dir}")


def prepare_scene(args: argparse.Namespace) -> None:
    t0 = time.time()
    scene = args.scene
    if scene in N3DV_SCENES:
        default_test_cam = str(N3DV_SCENES[scene]["test_cam"])
        default_n_frames = int(N3DV_SCENES[scene]["n_frames"])
    else:
        default_test_cam = "cam00"
        default_n_frames = 300

    n_frames = args.n_frames or default_n_frames
    test_cam = args.test_cam or default_test_cam
    source_dir = Path(args.source_dir) if args.source_dir else (Path(args.source_root) / scene)
    output_dir = Path(args.output_dir) if args.output_dir else (Path(args.output_root) / scene)
    output_npz = Path(args.output_npz) if args.output_npz else (output_dir / "init_4d.npz")

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source N3DV scene directory not found: {source_dir}")

    print("=" * 72)
    print(f"[Prepare N3DV] Scene: {scene} | Frames: 0..{n_frames - 1} ({n_frames}) | Test cam: {test_cam}")
    print(f"  Source (read-only): {source_dir}")
    print(f"  Output dir:         {output_dir}")
    print(f"  Init mode:          {args.init_mode} (keyframe_step={args.keyframe_step})")
    print("=" * 72)

    cameras = discover_n3dv_cameras(source_dir)
    if test_cam not in cameras:
        raise ValueError(f"Test camera '{test_cam}' not found in {cameras}")

    width, height = link_n3dv_images(
        source_dir=source_dir,
        output_dir=output_dir,
        cameras=cameras,
        n_frames=n_frames,
        overwrite=args.overwrite,
    )
    print(f"[Images] Linked {len(cameras)} camera folders (read-only symlinks, {width}x{height}, {n_frames}f)")

    cam_entries, sparse_xyz, sparse_rgb = load_source_colmap_cameras(
        source_dir=source_dir,
        cameras=cameras,
        verify_pixel_match=not args.skip_pixel_verify,
    )
    print(
        f"[COLMAP] Verified {len(cam_entries)}/{len(cameras)} cameras "
        f"(sparse/0 points={len(sparse_xyz):,})"
    )

    _, med_depth = _compute_camera_reference_stats(cam_entries, sparse_xyz)

    # Optionally include source fused.ply ONLY when non-degenerate (> 5,000 pts)
    extra_s_xyz = np.zeros((0, 3), dtype=np.float32)
    extra_s_rgb = np.zeros((0, 3), dtype=np.float32)
    if args.include_fused_ply:
        fused_path = source_dir / "colmap" / "dense" / "workspace" / "fused.ply"
        f_xyz, f_rgb = load_ply_xyz_rgb(fused_path)
        if len(f_xyz) >= 5000:
            extra_s_xyz, extra_s_rgb = f_xyz, f_rgb
            print(f"[Static] Including valid source fused.ply ({len(extra_s_xyz):,} pts)")
        else:
            print(f"[Static] Skipping degenerate source fused.ply ({len(f_xyz):,} pts)")

    keyframe_clouds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if args.init_mode == "roma":
        import roma_init

        roma_max_dyn = args.max_dynamic_pts if args.max_dynamic_pts > 0 else 240_000
        roma_device = "cpu" if args.cpu else f"cuda:{args.gpu_index}"
        ref_xyz, ref_rgb, init_stats = roma_init.build_roma_init_4d_npz(
            image_path_fn=lambda cam, f: source_dir / cam / "images" / f"{f:04d}.png",
            cam_entries=cam_entries,
            n_frames=n_frames,
            keyframe_step=args.keyframe_step,
            med_depth=med_depth,
            output_npz=output_npz,
            exclude_cams={test_cam},
            pairs_per_cam=args.roma_pairs_per_cam,
            samples_per_pair=args.roma_samples_per_pair,
            min_certainty=args.roma_min_certainty,
            max_reproj_error=min(args.max_reproj_error, 2.0),
            max_static_pts=args.max_static_pts,
            max_dynamic_pts=roma_max_dyn,
            far_background_pts=args.roma_far_bg_pts,
            velocity_mode=args.roma_velocity_mode,
            denoise_vel=True,
            dyn_dur_mult=0.8,
            model_dir=Path(args.roma_model_dir) if args.roma_model_dir else None,
            device=roma_device,
        )
    else:
        if args.init_mode == "colmap_keyframes":
            colmap_bin = Path(args.colmap_bin)
            if not colmap_bin.is_file():
                found = shutil.which("colmap")
                if not found:
                    raise FileNotFoundError(f"COLMAP binary not found at {colmap_bin} or on PATH")
                colmap_bin = Path(found)

            keyframes = sorted(set(list(range(0, n_frames, args.keyframe_step)) + [n_frames - 1]))
            print(
                f"[Triangulate] Running fixed-pose COLMAP on {len(keyframes)} keyframes "
                f"(max_features={args.max_num_features}, gpu={not args.cpu})..."
            )
            t_tri = time.time()
            for k_i, kf in enumerate(keyframes, start=1):
                xyz_k, rgb_k = triangulate_single_keyframe_colmap(
                    frame_idx=kf,
                    source_dir=source_dir,
                    cam_entries=cam_entries,
                    colmap_bin=colmap_bin,
                    max_num_features=args.max_num_features,
                    max_reproj_error=args.max_reproj_error,
                    use_gpu=not args.cpu,
                    gpu_index=args.gpu_index,
                    min_depth=max(0.1 * med_depth, 0.5),
                    max_depth=max(30.0 * med_depth, 500.0),
                )
                keyframe_clouds[kf] = (xyz_k, rgb_k)
                if k_i == 1 or k_i % 5 == 0 or k_i == len(keyframes):
                    print(
                        f"  [{k_i:2d}/{len(keyframes)}] frame {kf:04d}: {len(xyz_k):,} pts "
                        f"({time.time() - t_tri:.1f}s elapsed)",
                        flush=True,
                    )
        elif args.init_mode == "sparse_only":
            print("[Triangulate] sparse_only mode: skipping per-keyframe COLMAP triangulation")
        else:
            raise ValueError(f"Unknown --init-mode: {args.init_mode}")

        temporal_masks = compute_temporal_dynamic_masks(
            source_dir=source_dir,
            cam_entries=cam_entries,
            n_frames=n_frames,
        )
        if temporal_masks:
            dyn_pct = float(np.mean([m[-1].mean() for m in temporal_masks]) * 100.0)
            print(f"[Masks] Built 2D temporal-std masks across {len(temporal_masks)} views (avg dynamic area={dyn_pct:.1f}%)")

        ref_xyz, ref_rgb, init_stats = build_n3dv_init_4d_npz(
            keyframe_clouds=keyframe_clouds,
            sparse_xyz=sparse_xyz,
            sparse_rgb=sparse_rgb,
            extra_static_xyz=extra_s_xyz,
            extra_static_rgb=extra_s_rgb,
            n_frames=n_frames,
            keyframe_step=args.keyframe_step,
            med_depth=med_depth,
            output_npz=output_npz,
            static_min_kf_count=args.static_min_kf_count,
            max_dynamic_pts=args.max_dynamic_pts,
            temporal_masks=temporal_masks,
        )

    sparse_out = output_dir / "sparse" / "0"
    if args.output_npz is None or not (sparse_out / "cameras.bin").is_file():
        write_n3dv_colmap_sparse(
            sparse_dir=sparse_out,
            cam_entries=cam_entries,
            ref_xyz=ref_xyz,
            ref_rgb=ref_rgb,
            max_colmap_pts=50_000,
        )

    if args.output_npz is None:
        meta = {
            "scene": scene,
            "dataset": "Neural3DVideo",
            "source_dir": str(source_dir),
            "output_dir": str(output_dir),
            "init_npz": str(output_npz),
            "test_camera": test_cam,
            "cameras": list(cameras),
            "n_cameras": len(cameras),
            "n_frames": n_frames,
            "width": width,
            "height": height,
            "init_mode": args.init_mode,
            "keyframe_step": args.keyframe_step,
            "median_depth": round(med_depth, 4),
            "init_stats": init_stats,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        meta_path = output_dir / "n3dv_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[Done] Prepared {scene} in {time.time() - t0:.1f}s -> {meta_path}")
    else:
        print(f"[Done] Wrote custom init NPZ for {scene} in {time.time() - t0:.1f}s -> {output_npz}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare Neural 3D Video scene for FreeTimeGsVanilla")
    p.add_argument("--scene", required=True, help="Scene name (e.g. flame_salmon_1, cook_spinach)")
    p.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    p.add_argument("--source-dir", default=None, help="Explicit source scene dir (overrides --source-root/--scene)")
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    p.add_argument("--output-dir", default=None, help="Explicit output scene dir (overrides --output-root/--scene)")
    p.add_argument("--output-npz", default=None, help="Explicit init NPZ output path")
    p.add_argument("--test-cam", default=None, help="Held-out test camera name (default: cam00)")
    p.add_argument("--n-frames", type=int, default=None, help="Number of frames (default: 300)")
    p.add_argument(
        "--init-mode",
        choices=["colmap_keyframes", "roma", "sparse_only"],
        default="colmap_keyframes",
    )
    p.add_argument("--keyframe-step", type=int, default=10, help="Keyframe stride for COLMAP/RoMa triangulation")
    p.add_argument("--max-num-features", type=int, default=16384, help="COLMAP SIFT max features per image")
    p.add_argument("--max-reproj-error", type=float, default=4.0, help="Max reprojection error (px)")
    p.add_argument("--static-min-kf-count", type=int, default=15, help="Min keyframes for static voxel anchor")
    p.add_argument("--max-static-pts", type=int, default=150_000, help="Cap on static anchor points in roma mode")
    p.add_argument("--max-dynamic-pts", type=int, default=0, help="Cap on dynamic init points (0=all for SIFT, 150k for roma)")
    p.add_argument("--roma-model-dir", default=None, help="Directory for RoMa pretrained weights (default: <repo>/model)")
    p.add_argument("--roma-pairs-per-cam", type=int, default=2, help="Neighboring training cameras paired per view in roma mode")
    p.add_argument("--roma-samples-per-pair", type=int, default=4000, help="Dense RoMa samples per camera pair")
    p.add_argument("--roma-min-certainty", type=float, default=0.5, help="Minimum RoMa match certainty threshold")
    p.add_argument("--roma-velocity-mode", choices=["keyframes", "consecutive"], default="keyframes", help="Velocity pairing mode in roma init")
    p.add_argument("--roma-far-bg-pts", type=int, default=40_000, help="Wide-FOV far-field outdoor dome anchor count in roma mode")
    # Note: source fused.ply was produced from scrambled colmap/sparse/0 in QUEEN, so disabled by default
    p.add_argument("--include-fused-ply", action="store_true", default=False)
    p.add_argument("--no-include-fused-ply", dest="include_fused_ply", action="store_false")
    p.add_argument("--colmap-bin", default=str(DEFAULT_COLMAP_BIN))
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--cpu", action="store_true", help="Disable GPU SIFT in COLMAP")
    p.add_argument("--skip-pixel-verify", action="store_true", help="Skip frame-0 pixel check against colmap/images")
    p.add_argument("--overwrite", action="store_true", help="Replace existing symlinks/outputs")
    return p


if __name__ == "__main__":
    prepare_scene(build_parser().parse_args())

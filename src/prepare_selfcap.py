#!/usr/bin/env python3
"""Prepare a SelfCap sequence for FreeTimeGsVanilla following the CVPR 2025 protocol.

Converts an extracted SelfCap release directory (EasyVolcap format:
``videos/*.mp4``, ``optimized/intri.yml``, ``optimized/extri.yml``,
``pcds/*.ply``, ``dense_pcds/*.ply``) into a FreeTimeGsVanilla workspace:

    <output_dir>/
    ├── images/<cam>/000000.png ...       # Undistorted (blank_pixels=0) & resized (INTER_AREA)
    ├── sparse/0/{cameras,images,points3D}.bin   # PINHOLE COLMAP model
    ├── init_4d.npz                       # 4D Gaussian init (positions, velocities, colors, times, durations)
    └── selfcap_meta.json                 # Scene protocol metadata (test camera, frame range, etc.)

Official FreeTimeGS CVPR 2025 SelfCap protocol (from SelfCap-Dataset/README.md):
    dance1: hair-release,  test=0015, frames=[4120, 4180),  downsample=0.5
    dance2: hair-release,  test=0015, frames=[5530, 5590),  downsample=0.5
    corgi1: corgi-release, test=0007, frames=[200, 260),    downsample=0.5
    corgi2: corgi-release, test=0007, frames=[2950, 3010),  downsample=0.5
    bike1:  bike-release,  test=0009, frames=[8900, 8960),  downsample=1.0
    bike2:  bike-release,  test=0009, frames=[30020, 30080), downsample=1.0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.read_write_model import Camera, Image, Point3D, rotmat2qvec, write_model


PAPER_PRESETS: Dict[str, Dict[str, object]] = {
    "dance1": {
        "release": "hair-release",
        "test_camera": "0015",
        "start_frame": 4120,
        "end_frame": 4180,
        "downsample": 0.5,
    },
    "dance2": {
        "release": "hair-release",
        "test_camera": "0015",
        "start_frame": 5530,
        "end_frame": 5590,
        "downsample": 0.5,
    },
    "corgi1": {
        "release": "corgi-release",
        "test_camera": "0007",
        "start_frame": 200,
        "end_frame": 260,
        "downsample": 0.5,
    },
    "corgi2": {
        "release": "corgi-release",
        "test_camera": "0007",
        "start_frame": 2950,
        "end_frame": 3010,
        "downsample": 0.5,
    },
    "bike1": {
        "release": "bike-release",
        "test_camera": "0009",
        "start_frame": 8900,
        "end_frame": 8960,
        "downsample": 1.0,
    },
    "bike2": {
        "release": "bike-release",
        "test_camera": "0009",
        "start_frame": 30020,
        "end_frame": 30080,
        "downsample": 1.0,
    },
}


def resolve_calib_dir(release_dir: Path, explicit_calib_dir: Optional[Path] = None) -> Path:
    """Locate EasyVolcap calibration directory containing intri.yml + extri.yml."""
    candidates: List[Path] = []
    if explicit_calib_dir is not None:
        candidates.append(explicit_calib_dir)
    candidates.append(release_dir / "optimized")
    candidates.append(release_dir)
    if release_dir.name.endswith("-release"):
        prefix = release_dir.name[: -len("-release")]
        candidates.append(release_dir.parent / f"{prefix}-calib" / "optimized")
        candidates.append(release_dir.parent / f"{prefix}-calib")
    for cand in candidates:
        if (cand / "intri.yml").is_file() and (cand / "extri.yml").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find intri.yml and extri.yml; searched: {searched}")


def load_easyvolcap_cameras(calib_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Read EasyVolcap OpenCV YAML intri.yml + extri.yml."""
    intri_path = calib_dir / "intri.yml"
    extri_path = calib_dir / "extri.yml"
    if not intri_path.is_file() or not extri_path.is_file():
        raise FileNotFoundError(f"Missing intri.yml or extri.yml in {calib_dir}")

    fs_i = cv2.FileStorage(str(intri_path), cv2.FILE_STORAGE_READ)
    fs_e = cv2.FileStorage(str(extri_path), cv2.FILE_STORAGE_READ)
    try:
        names_node = fs_i.getNode("names")
        names = [names_node.at(i).string() for i in range(names_node.size())]
        if not names:
            raise ValueError(f"No camera names found in {intri_path}")

        cameras: Dict[str, Dict[str, np.ndarray]] = {}
        for name in sorted(names):
            K = fs_i.getNode(f"K_{name}").mat().astype(np.float64)
            D_node = fs_i.getNode(f"D_{name}")
            D = D_node.mat().astype(np.float64).reshape(-1) if not D_node.empty() else np.zeros(5, dtype=np.float64)
            W = int(round(fs_i.getNode(f"W_{name}").real()))
            H = int(round(fs_i.getNode(f"H_{name}").real()))

            rot_node = fs_e.getNode(f"Rot_{name}")
            if not rot_node.empty():
                R = rot_node.mat().astype(np.float64)
            else:
                rvec = fs_e.getNode(f"R_{name}").mat().astype(np.float64)
                R, _ = cv2.Rodrigues(rvec)
            T = fs_e.getNode(f"T_{name}").mat().astype(np.float64).reshape(3)

            cameras[name] = {
                "K": K,
                "D": D,
                "W": W,
                "H": H,
                "R": R,
                "T": T,
            }
        return cameras
    finally:
        fs_i.release()
        fs_e.release()


def compute_undistort_params(
    K: np.ndarray, D: np.ndarray, W: int, H: int, downsample: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute undistortion maps with blank_pixels=0 (alpha=0) and scaled pinhole K."""
    K_undist, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha=0.0, newImgSize=(W, H))
    mapx, mapy = cv2.initUndistortRectifyMap(K, D, None, K_undist, (W, H), cv2.CV_32FC1)

    if abs(downsample - 1.0) > 1e-6:
        W_out = int(round(W * downsample))
        H_out = int(round(H * downsample))
        K_out = K_undist.copy()
        K_out[0, :] *= W_out / float(W)
        K_out[1, :] *= H_out / float(H)
    else:
        W_out, H_out = W, H
        K_out = K_undist.copy()

    return K_out, mapx, mapy, W_out, H_out


def read_ply_xyz_rgb(ply_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read float32 positions [N, 3] and float32 RGB in [0, 1] [N, 3] from a PLY."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    if all(c in v.data.dtype.names for c in ("red", "green", "blue")):
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32)
        if rgb.max() > 1.0:
            rgb /= 255.0
    else:
        rgb = np.full((len(xyz), 3), 0.5, dtype=np.float32)
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
    return xyz[finite], np.clip(rgb[finite], 0.0, 1.0)


def _probe_cfr_pts_params(video_path: Path) -> Optional[Tuple[int, int, int, int]]:
    """Return (fps_num, fps_den, start_pts, pts_per_frame) if video is exact CFR, else None."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate,avg_frame_rate,time_base,start_pts",
                "-of",
                "default=nw=1",
                str(video_path),
            ],
            text=True,
        )
    except Exception:
        return None

    kv = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    r_fps = kv.get("r_frame_rate", "")
    avg_fps = kv.get("avg_frame_rate", "")
    tb = kv.get("time_base", "")
    if not r_fps or r_fps != avg_fps or "/" not in r_fps or "/" not in tb:
        return None
    try:
        fps_num, fps_den = (int(x) for x in r_fps.split("/"))
        tb_num, tb_den = (int(x) for x in tb.split("/"))
        start_pts = int(kv.get("start_pts", "0"))
    except ValueError:
        return None
    if fps_num <= 0 or fps_den <= 0 or tb_num <= 0 or tb_den <= 0:
        return None
    if (tb_den * fps_den) % (tb_num * fps_num) != 0:
        return None
    pts_per_frame = (tb_den * fps_den) // (tb_num * fps_num)
    return fps_num, fps_den, start_pts, pts_per_frame


def extract_camera_frames(
    cam_name: str,
    video_path: Path,
    out_cam_dir: Path,
    start_frame: int,
    end_frame: int,
    mapx: np.ndarray,
    mapy: np.ndarray,
    W_out: int,
    H_out: int,
    img_ext: str = ".png",
    jpeg_quality: int = 98,
    overwrite: bool = False,
) -> int:
    """Extract frames [start_frame, end_frame) via ffmpeg, undistort, and resize with INTER_AREA."""
    n_frames = end_frame - start_frame
    out_cam_dir.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        expected_first = out_cam_dir / f"{0:06d}{img_ext}"
        expected_last = out_cam_dir / f"{n_frames - 1:06d}{img_ext}"
        if expected_first.is_file() and expected_last.is_file():
            existing = len(list(out_cam_dir.glob(f"*{img_ext}")))
            if existing == n_frames:
                return n_frames

    # Use ffmpeg exact frame selection to extract raw frames into a fast local temp dir
    with tempfile.TemporaryDirectory(prefix=f"selfcap_{cam_name}_") as tmp_dir:
        tmp_pattern = os.path.join(tmp_dir, "%06d.bmp")

        # For exact CFR streams, use fast keyframe seek (-ss + -copyts) with exact
        # original PTS selection (verified bit-identical to linear decode, ~10-40x faster).
        extracted: List[Path] = []
        cfr = _probe_cfr_pts_params(video_path)
        if cfr is not None:
            fps_num, fps_den, start_pts, pts_per_frame = cfr
            seek_sec = (start_frame * fps_den / float(fps_num)) - 5.0
            if seek_sec > 0.5:
                p0 = start_pts + start_frame * pts_per_frame
                p1 = start_pts + (end_frame - 1) * pts_per_frame
                vf_pts = f"select='between(pts\\,{p0}\\,{p1})',setpts=PTS-STARTPTS"
                fast_cmd = [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{seek_sec:.3f}",
                    "-copyts",
                    "-i",
                    str(video_path),
                    "-vf",
                    vf_pts,
                    "-vsync",
                    "0",
                    "-frames:v",
                    str(n_frames),
                    tmp_pattern,
                ]
                subprocess.run(fast_cmd, check=True)
                extracted = sorted(Path(tmp_dir).glob("*.bmp"))
                if len(extracted) != n_frames:
                    for stale in extracted:
                        stale.unlink(missing_ok=True)
                    extracted = []

        if not extracted:
            vf = f"select='between(n\\,{start_frame}\\,{end_frame - 1})',setpts=PTS-STARTPTS"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                vf,
                "-vsync",
                "0",
                "-frames:v",
                str(n_frames),
                tmp_pattern,
            ]
            subprocess.run(cmd, check=True)
            extracted = sorted(Path(tmp_dir).glob("*.bmp"))

        if len(extracted) != n_frames:
            raise RuntimeError(
                f"Expected {n_frames} frames from {video_path} [{start_frame}, {end_frame}), "
                f"got {len(extracted)}"
            )

        need_resize = (mapx.shape[1] != W_out) or (mapx.shape[0] != H_out)
        for idx, raw_path in enumerate(extracted):
            bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read extracted frame {raw_path}")
            undist = cv2.remap(bgr, mapx, mapy, interpolation=cv2.INTER_LINEAR)
            if need_resize:
                out_img = cv2.resize(undist, (W_out, H_out), interpolation=cv2.INTER_AREA)
            else:
                out_img = undist

            dst = out_cam_dir / f"{idx:06d}{img_ext}"
            if img_ext.lower() in (".jpg", ".jpeg"):
                cv2.imwrite(str(dst), out_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            else:
                cv2.imwrite(str(dst), out_img)

    return n_frames


def find_pcd_index_offset(pcds_dir: Path) -> int:
    """Infer SelfCap's global frame offset from the smallest PLY filename in pcds/."""
    plys = sorted(pcds_dir.glob("*.ply"))
    if not plys:
        raise FileNotFoundError(f"No PLY files found in {pcds_dir}")
    return int(plys[0].stem)


def build_4d_init_npz(
    release_dir: Path,
    start_frame: int,
    end_frame: int,
    output_npz: Path,
    *,
    pcd_step: int = 1,
    max_dynamic_pts: int = 0,
    init_mode: str = "dense_plus_dynamic",
    static_duration: float = 2.0,
    dynamic_duration_mult: float = 2.0,
    dynamic_dist_thresh: float = 0.015,
    max_vel_dist: float = 0.5,
    knn_k: int = 3,
    static_repeat_keep_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build FreeTimeGsVanilla init_4d.npz from SelfCap dense_pcds + per-frame pcds.

    Returns (ref_xyz, ref_rgb_uint8) for COLMAP points3D.bin.
    """
    n_frames = end_frame - start_frame
    span = max(n_frames - 1, 1)
    rng = np.random.default_rng(seed)

    pcds_dir = release_dir / "pcds"
    dense_dir = release_dir / "dense_pcds"
    pcd_offset = find_pcd_index_offset(pcds_dir)
    global_start = pcd_offset + start_frame
    global_end = pcd_offset + end_frame

    # Find nearest dense_pcds PLY if available
    dense_xyz = np.zeros((0, 3), dtype=np.float32)
    dense_rgb = np.zeros((0, 3), dtype=np.float32)
    dense_tree = None
    if dense_dir.is_dir():
        dense_plys = sorted(dense_dir.glob("*.ply"))
        if dense_plys:
            mid_global = (global_start + global_end) // 2
            nearest_dense = min(dense_plys, key=lambda p: abs(int(p.stem) - mid_global))
            dense_xyz, dense_rgb = read_ply_xyz_rgb(nearest_dense)
            dense_tree = cKDTree(dense_xyz)
            print(f"[Init4D] Loaded dense anchor: {nearest_dense.name} ({len(dense_xyz):,} pts)")

    all_pos: List[np.ndarray] = []
    all_vel: List[np.ndarray] = []
    all_col: List[np.ndarray] = []
    all_t: List[np.ndarray] = []
    all_dur: List[np.ndarray] = []
    all_has_vel: List[np.ndarray] = []

    # 1. Static dense background anchor spanning the entire clip
    if len(dense_xyz) > 0:
        all_pos.append(dense_xyz)
        all_vel.append(np.zeros_like(dense_xyz))
        all_col.append(dense_rgb)
        all_t.append(np.full((len(dense_xyz), 1), 0.5, dtype=np.float32))
        all_dur.append(np.full((len(dense_xyz), 1), static_duration, dtype=np.float32))
        all_has_vel.append(np.zeros(len(dense_xyz), dtype=bool))

    # 2. Per-frame sparse pcds with frame-to-frame k-NN velocity estimation
    frame_offsets = list(range(0, n_frames, pcd_step))
    if frame_offsets[-1] != n_frames - 1:
        frame_offsets.append(n_frames - 1)

    per_frame_dyn_cap = (
        max(1, max_dynamic_pts // len(frame_offsets))
        if max_dynamic_pts > 0 and len(frame_offsets) > 0
        else 0
    )
    dyn_dur_value = float((pcd_step / span) * dynamic_duration_mult)
    total_dynamic_added = 0
    total_static_kept = 0

    for rel_f in tqdm(frame_offsets, desc="Building 4D init from pcds"):
        g_idx = global_start + rel_f
        pcd_path = pcds_dir / f"{g_idx:06d}.ply"
        if not pcd_path.is_file():
            continue
        xyz_t, rgb_t = read_ply_xyz_rgb(pcd_path)
        if len(xyz_t) == 0:
            continue

        # Compute velocity to next frame (g_idx + 1, or previous frame if at end)
        next_path = pcds_dir / f"{g_idx + 1:06d}.ply"
        prev_path = pcds_dir / f"{g_idx - 1:06d}.ply"
        if next_path.is_file():
            xyz_nb, _ = read_ply_xyz_rgb(next_path)
            sign = 1.0
        elif prev_path.is_file():
            xyz_nb, _ = read_ply_xyz_rgb(prev_path)
            sign = -1.0
        else:
            xyz_nb = None
            sign = 1.0

        vel_t = np.zeros_like(xyz_t)
        has_vel_t = np.zeros(len(xyz_t), dtype=bool)
        if xyz_nb is not None and len(xyz_nb) > 0:
            k_eff = min(knn_k, len(xyz_nb))
            dists, idxs = cKDTree(xyz_nb).query(xyz_t, k=k_eff, workers=-1)
            if k_eff == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            valid = dists[:, 0] < max_vel_dist
            if valid.any():
                disp = sign * (xyz_nb[idxs[valid]] - xyz_t[valid, None, :])
                near = dists[valid] < max_vel_dist
                w = near.astype(np.float32)
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1.0)
                vel_t[valid] = (disp * w[..., None]).sum(axis=1)
                has_vel_t[valid] = True

        vel_mag = np.linalg.norm(vel_t, axis=1)

        if init_mode == "dense_plus_dynamic" and dense_tree is not None:
            d_dense, _ = dense_tree.query(xyz_t, k=1, workers=-1)
            is_dynamic = (vel_mag > 0.005) | (d_dense > dynamic_dist_thresh)
            dyn_idx = np.flatnonzero(is_dynamic)
            keep_mask = np.zeros(len(xyz_t), dtype=bool)
            if per_frame_dyn_cap > 0 and len(dyn_idx) > per_frame_dyn_cap:
                chosen_dyn = rng.choice(dyn_idx, size=per_frame_dyn_cap, replace=False)
                keep_mask[chosen_dyn] = True
                total_dynamic_added += per_frame_dyn_cap
            else:
                keep_mask[dyn_idx] = True
                total_dynamic_added += len(dyn_idx)
            if static_repeat_keep_ratio > 0:
                static_idx = np.flatnonzero(~is_dynamic)
                n_keep_s = int(round(len(static_idx) * static_repeat_keep_ratio))
                if n_keep_s > 0:
                    chosen = rng.choice(static_idx, size=n_keep_s, replace=False)
                    keep_mask[chosen] = True
                    total_static_kept += n_keep_s
            xyz_sel = xyz_t[keep_mask]
            vel_sel = vel_t[keep_mask]
            rgb_sel = rgb_t[keep_mask]
            has_vel_sel = has_vel_t[keep_mask]
            # Give truly static kept points long duration, dynamic points short duration
            dur_sel = np.where(
                is_dynamic[keep_mask], dyn_dur_value, static_duration
            ).astype(np.float32)[:, None]
        else:
            if per_frame_dyn_cap > 0 and len(xyz_t) > per_frame_dyn_cap:
                chosen = np.sort(rng.choice(len(xyz_t), size=per_frame_dyn_cap, replace=False))
                xyz_sel = xyz_t[chosen]
                vel_sel = vel_t[chosen]
                rgb_sel = rgb_t[chosen]
                has_vel_sel = has_vel_t[chosen]
                vel_mag_sel = vel_mag[chosen]
            else:
                xyz_sel = xyz_t
                vel_sel = vel_t
                rgb_sel = rgb_t
                has_vel_sel = has_vel_t
                vel_mag_sel = vel_mag
            dur_sel = np.where(
                vel_mag_sel > 0.005, dyn_dur_value, static_duration
            ).astype(np.float32)[:, None]
            total_dynamic_added += int((vel_mag_sel > 0.005).sum())

        t_norm = float(rel_f) / float(span)
        all_pos.append(xyz_sel)
        all_vel.append(vel_sel)
        all_col.append(rgb_sel)
        all_t.append(np.full((len(xyz_sel), 1), t_norm, dtype=np.float32))
        all_dur.append(dur_sel)
        all_has_vel.append(has_vel_sel)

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
        n_keyframes=np.int64(len(frame_offsets)),
        keyframe_step=np.int64(pcd_step),
        mode=f"selfcap_{init_mode}",
    )
    print(
        f"[Init4D] Saved {output_npz} | total={len(positions):,} pts "
        f"(dense={len(dense_xyz):,}, dynamic={total_dynamic_added:,}, static_extra={total_static_kept:,})"
    )

    # Return reference point cloud for COLMAP points3D.bin (for PCA alignment)
    if len(dense_xyz) > 0:
        ref_xyz = dense_xyz
        ref_rgb = (dense_rgb * 255.0).clip(0, 255).astype(np.uint8)
    else:
        ref_xyz = positions[: min(len(positions), 100_000)]
        ref_rgb = (colors[: len(ref_xyz)] * 255.0).clip(0, 255).astype(np.uint8)
    return ref_xyz, ref_rgb


def write_colmap_sparse(
    sparse_dir: Path,
    cam_entries: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
    ref_xyz: np.ndarray,
    ref_rgb: np.ndarray,
    img_ext: str = ".png",
    max_colmap_pts: int = 50_000,
) -> None:
    """Write COLMAP binary model (PINHOLE cameras, nested image paths)."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cameras: Dict[int, Camera] = {}
    images: Dict[int, Image] = {}

    for idx, (cam_name, K, R, T, W, H) in enumerate(cam_entries, start=1):
        cameras[idx] = Camera(
            id=idx,
            model="PINHOLE",
            width=int(W),
            height=int(H),
            params=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float64),
        )
        qvec = rotmat2qvec(R)
        images[idx] = Image(
            id=idx,
            qvec=qvec,
            tvec=T.astype(np.float64),
            camera_id=idx,
            name=f"{cam_name}/000000{img_ext}",
            xys=np.zeros((0, 2), dtype=np.float64),
            point3D_ids=np.zeros((0,), dtype=np.int64),
        )

    # Subsample points3D.bin for fast loading during FreeTimeParser PCA alignment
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PAPER_PRESETS.keys()),
        default=None,
        help="Official FreeTimeGS CVPR 2025 SelfCap scene preset (e.g. corgi1, dance1, bike1)",
    )
    parser.add_argument(
        "--selfcap-root",
        type=Path,
        default=Path("/synology/rajrup/Datasets/SelfCap-Dataset"),
        help="Root containing extracted <scene>-release directories",
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=None,
        help="Explicit path to extracted <scene>-release directory (overrides --selfcap-root + preset)",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Optional explicit EasyVolcap calibration directory containing intri.yml and extri.yml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output FreeTimeGsVanilla dataset directory",
    )
    parser.add_argument("--start-frame", type=int, default=None, help="Inclusive 0-based video frame index")
    parser.add_argument("--end-frame", type=int, default=None, help="Exclusive 0-based video frame index")
    parser.add_argument("--downsample", type=float, default=None, help="Resize ratio after undistortion (0.5 or 1.0)")
    parser.add_argument("--test-camera", type=str, default=None, help="Test camera name (e.g. 0007)")
    parser.add_argument("--img-ext", type=str, default=".png", choices=[".png", ".jpg"])
    parser.add_argument("--pcd-step", type=int, default=3, help="Stride over per-frame pcds for 4D init")
    parser.add_argument(
        "--max-dynamic-pts",
        type=int,
        default=0,
        help="Optional cap on total dynamic points sampled across keyframes (0 = unlimited)",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=None,
        help="Optional explicit output path for init NPZ (default: <output-dir>/init_4d.npz). "
             "When set, skips overwriting existing COLMAP sparse/0 and selfcap_meta.json.",
    )
    parser.add_argument(
        "--init-mode",
        type=str,
        default="dense_plus_dynamic",
        choices=["dense_plus_dynamic", "all_pcds", "roma"],
    )
    parser.add_argument("--static-duration", type=float, default=2.0)
    parser.add_argument("--max-static-pts", type=int, default=150_000, help="Cap on static anchor points in roma mode")
    parser.add_argument("--roma-model-dir", type=Path, default=None, help="Directory for RoMa pretrained weights (default: <repo>/model)")
    parser.add_argument("--roma-pairs-per-cam", type=int, default=2, help="Neighboring training cameras paired per view in roma mode")
    parser.add_argument("--roma-samples-per-pair", type=int, default=4000, help="Dense RoMa samples per camera pair")
    parser.add_argument("--roma-min-certainty", type=float, default=0.5, help="Minimum RoMa match certainty threshold")
    parser.add_argument(
        "--roma-velocity-mode",
        type=str,
        default="keyframes",
        choices=["keyframes", "consecutive"],
        help="RoMa velocity pairing mode: keyframes (kf->kf_next, denoised, default) or consecutive (kf->kf+1)",
    )
    parser.add_argument("--gpu-index", type=int, default=0, help="CUDA device index for roma mode")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution in roma mode")
    parser.add_argument("--workers", type=int, default=8, help="Parallel camera workers for frame extraction")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing extracted frames")
    parser.add_argument("--skip-images", action="store_true", help="Only rebuild COLMAP sparse/0 and init_4d.npz")
    args = parser.parse_args()

    preset_cfg = PAPER_PRESETS[args.preset] if args.preset else {}
    release_dir = args.release_dir or (args.selfcap_root / str(preset_cfg.get("release", "")))
    if not release_dir.is_dir():
        raise FileNotFoundError(f"Release directory not found: {release_dir}")

    start_frame = args.start_frame if args.start_frame is not None else int(preset_cfg["start_frame"])
    end_frame = args.end_frame if args.end_frame is not None else int(preset_cfg["end_frame"])
    downsample = args.downsample if args.downsample is not None else float(preset_cfg.get("downsample", 0.5))
    test_camera = args.test_camera if args.test_camera is not None else str(preset_cfg.get("test_camera", "0000"))

    if end_frame <= start_frame:
        raise ValueError(f"Invalid frame range: [{start_frame}, {end_frame})")

    print("=" * 70)
    print("Preparing SelfCap Scene for FreeTimeGsVanilla")
    print("=" * 70)
    print(f"  Preset:       {args.preset or '(custom)'}")
    print(f"  Release dir:  {release_dir}")
    print(f"  Output dir:   {args.output_dir}")
    print(f"  Frames:       [{start_frame}, {end_frame}) ({end_frame - start_frame} frames)")
    print(f"  Downsample:   {downsample} (undistort blank_pixels=0 + INTER_AREA)")
    print(f"  Test camera:  {test_camera}")
    print("=" * 70)

    calib_dir = resolve_calib_dir(release_dir, args.calib_dir)
    print(f"  Calib dir:    {calib_dir}")
    cameras = load_easyvolcap_cameras(calib_dir)
    videos_dir = release_dir / "videos"
    images_dir = args.output_dir / "images"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Copy sync.json if present for reference
    sync_src = calib_dir / "sync.json"
    if sync_src.is_file():
        shutil.copy2(sync_src, args.output_dir / "sync.json")

    cam_entries: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    extract_jobs = []
    for cam_name, cam in sorted(cameras.items()):
        video_path = videos_dir / f"{cam_name}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video for camera {cam_name}: {video_path}")
        K_out, mapx, mapy, W_out, H_out = compute_undistort_params(
            cam["K"], cam["D"], cam["W"], cam["H"], downsample
        )
        cam_entries.append((cam_name, K_out, cam["R"], cam["T"], W_out, H_out))
        extract_jobs.append((cam_name, video_path, images_dir / cam_name, mapx, mapy, W_out, H_out))

    if not args.skip_images:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(
                    extract_camera_frames,
                    cam_name,
                    video_path,
                    out_cam_dir,
                    start_frame,
                    end_frame,
                    mapx,
                    mapy,
                    W_out,
                    H_out,
                    args.img_ext,
                    98,
                    args.overwrite,
                ): cam_name
                for cam_name, video_path, out_cam_dir, mapx, mapy, W_out, H_out in extract_jobs
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting & undistorting cameras"):
                cam_name = futures[fut]
                fut.result()

    output_npz = args.output_npz if args.output_npz is not None else (args.output_dir / "init_4d.npz")
    if args.init_mode == "roma":
        src_dir = Path(__file__).resolve().parent
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        import roma_init
        from datasets.FreeTime_dataset import load_sync_offsets

        sync_offsets = load_sync_offsets(str(args.output_dir))
        # Estimate median scene depth from existing dense_pcds / pcds (or camera rig radius)
        centers = np.array([-(R.T @ T) for _, _, R, T, _, _ in cam_entries], dtype=np.float64)
        cam_mean = centers.mean(axis=0)
        med_depth = 0.0
        for pcd_sub in (release_dir / "dense_pcds", release_dir / "pcds"):
            if pcd_sub.is_dir():
                plys = sorted(pcd_sub.glob("*.ply"))
                if plys:
                    sample_xyz, _ = read_ply_xyz_rgb(plys[len(plys) // 2])
                    if len(sample_xyz) > 0:
                        med_depth = float(np.median(np.linalg.norm(sample_xyz - cam_mean[None, :], axis=1)))
                        break
        if med_depth <= 0.1:
            med_depth = max(float(np.median(np.linalg.norm(centers - cam_mean[None, :], axis=1))), 1.5)

        roma_max_dyn = args.max_dynamic_pts if args.max_dynamic_pts > 0 else 250_000
        roma_device = "cpu" if args.cpu else f"cuda:{args.gpu_index}"
        ref_xyz, ref_rgb, _ = roma_init.build_roma_init_4d_npz(
            image_path_fn=lambda cam, f: images_dir / cam / f"{f:06d}{args.img_ext}",
            cam_entries=cam_entries,
            n_frames=end_frame - start_frame,
            keyframe_step=args.pcd_step,
            med_depth=med_depth,
            output_npz=output_npz,
            exclude_cams={test_camera},
            sync_offsets=sync_offsets or None,
            video_fps=60.0,
            max_sync_diff_frames=0.8,
            pairs_per_cam=args.roma_pairs_per_cam,
            samples_per_pair=args.roma_samples_per_pair,
            min_certainty=args.roma_min_certainty,
            max_static_pts=args.max_static_pts,
            max_dynamic_pts=roma_max_dyn,
            velocity_mode=args.roma_velocity_mode,
            denoise_vel=True,
            dyn_dur_mult=0.8,
            static_duration=args.static_duration,
            model_dir=args.roma_model_dir,
            device=roma_device,
        )
    else:
        ref_xyz, ref_rgb = build_4d_init_npz(
            release_dir=release_dir,
            start_frame=start_frame,
            end_frame=end_frame,
            output_npz=output_npz,
            pcd_step=args.pcd_step,
            max_dynamic_pts=args.max_dynamic_pts,
            init_mode=args.init_mode,
            static_duration=args.static_duration,
        )

    sparse_dir = args.output_dir / "sparse" / "0"
    if args.output_npz is None or not (sparse_dir / "cameras.bin").is_file():
        write_colmap_sparse(
            sparse_dir=sparse_dir,
            cam_entries=cam_entries,
            ref_xyz=ref_xyz,
            ref_rgb=ref_rgb,
            img_ext=args.img_ext,
        )

    if args.output_npz is None:
        meta = {
            "preset": args.preset,
            "release_dir": str(release_dir),
            "source_start_frame": start_frame,
            "source_end_frame": end_frame,
            "n_frames": end_frame - start_frame,
            "downsample": downsample,
            "test_camera": test_camera,
            "cameras": [c[0] for c in cam_entries],
            "image_size": [cam_entries[0][4], cam_entries[0][5]],
            "img_ext": args.img_ext,
            "init_mode": args.init_mode,
            "pcd_step": args.pcd_step,
            "max_dynamic_pts": args.max_dynamic_pts,
        }
        with (args.output_dir / "selfcap_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    print(f"[Done] Prepared dataset at {args.output_dir}")


if __name__ == "__main__":
    main()

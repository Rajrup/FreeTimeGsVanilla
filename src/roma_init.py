#!/usr/bin/env python3
"""
Unified RoMa Dense 4D Initialization Module (CVPR 2025 FreeTimeGS Section 3.2).

Shared by both Neural 3D Video (`prepare_n3dv.py --init-mode roma`) and
SelfCap (`prepare_selfcap.py --init-mode roma`):
  1. Select neighboring training camera pairs (strictly excluding held-out test views,
     and optionally filtering by `sync.json` capture-time difference).
  2. Run dense RoMa (`roma_outdoor`) matching on keyframes + consecutive `kf + 1` frames.
  3. Vectorized DLT triangulation with 4-way geometric/photometric filtering.
  4. Multi-view 2D temporal-std static/dynamic separation so rigidly-mounted static
     backgrounds merge into a clean long-duration (`duration=2.0`) anchor while
     moving foregrounds get localized 4D primitives with exact `t -> t+1` kNN
     velocities (in world units per frame, matching `init_common.read_init_arrays`).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image as PILImage
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROMA_MODEL_DIR = REPO_ROOT / "model"

# Type alias: (cam_name, K(3,3), R(3,3), t(3,), width, height)
CamEntry = Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]
MaskEntry = Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray]


def configure_roma_model_dir(model_dir: Optional[Path] = None) -> Path:
    """Direct torch.hub / romatch checkpoints into <repo>/model/ (never ~/.cache)."""
    resolved = Path(model_dir) if model_dir is not None else DEFAULT_ROMA_MODEL_DIR
    resolved.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(resolved)
    try:
        import torch

        torch.hub.set_dir(str(resolved))
    except ImportError:
        pass
    return resolved


def select_camera_pairs(
    cam_entries: Sequence[CamEntry],
    exclude_cams: Optional[Iterable[str]] = None,
    pairs_per_cam: int = 2,
    min_view_cos: float = 0.3,
    sync_offsets: Optional[Dict[str, float]] = None,
    video_fps: float = 60.0,
    max_sync_diff_frames: Optional[float] = 0.8,
) -> List[Tuple[int, int]]:
    """Select well-conditioned neighboring training camera pairs (indices into cam_entries).

    Strictly excludes any camera in `exclude_cams` (e.g. held-out test view).
    When `sync_offsets` is supplied, filters out pairs whose capture-time difference
    exceeds `max_sync_diff_frames` (falling back to the closest-in-time neighbor if a
    camera would otherwise have zero pairs).
    """
    excluded = set(exclude_cams or ())
    valid_indices = [i for i, c in enumerate(cam_entries) if c[0] not in excluded]
    if len(valid_indices) < 2:
        return []

    centers = {}
    view_dirs = {}
    for i in valid_indices:
        _, _, R, t, _, _ = cam_entries[i]
        centers[i] = -(R.T @ t)
        # Optical axis (+Z in camera frame) expressed in world coordinates
        d = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        view_dirs[i] = d / max(float(np.linalg.norm(d)), 1e-12)

    pair_set = set()
    for i in valid_indices:
        name_i = cam_entries[i][0]
        sync_i = float(sync_offsets.get(name_i, 0.0)) if sync_offsets else 0.0
        candidates_ok = []
        candidates_all = []
        for j in valid_indices:
            if j == i:
                continue
            cos_sim = float(np.dot(view_dirs[i], view_dirs[j]))
            if cos_sim < min_view_cos:
                continue
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            if dist < 1e-6:
                continue
            name_j = cam_entries[j][0]
            sync_j = float(sync_offsets.get(name_j, 0.0)) if sync_offsets else 0.0
            sync_diff_f = abs(sync_i - sync_j) * float(video_fps)
            candidates_all.append((sync_diff_f, dist, j))
            if sync_offsets and max_sync_diff_frames is not None and sync_diff_f > max_sync_diff_frames:
                continue
            candidates_ok.append((dist, sync_diff_f, j))

        if candidates_ok:
            candidates_ok.sort(key=lambda x: (x[0], x[1]))
            chosen = [j for _, _, j in candidates_ok[:pairs_per_cam]]
        elif candidates_all:
            # Fallback if strict sync threshold left no neighbors for camera i
            candidates_all.sort(key=lambda x: (x[0], x[1]))
            chosen = [j for _, _, j in candidates_all[:1]]
        else:
            chosen = []

        for j in chosen:
            pair = (min(i, j), max(i, j))
            pair_set.add(pair)

    return sorted(pair_set)


class RoMaMatcher:
    """Thin GPU wrapper around `romatch.roma_outdoor` with weights stored in <repo>/model/."""

    def __init__(
        self,
        device: str = "cuda:0",
        model_dir: Optional[Path] = None,
        coarse_res: int = 560,
        upsample_res: int = 864,
    ) -> None:
        import importlib.util
        import torch

        self.model_dir = configure_roma_model_dir(model_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        from romatch import roma_outdoor

        has_local_corr = importlib.util.find_spec("local_corr") is not None
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = roma_outdoor(
            device=self.device,
            coarse_res=coarse_res,
            upsample_res=upsample_res,
            amp_dtype=amp_dtype,
            use_custom_corr=has_local_corr,
        )
        self.model.eval()

    def match_pair(
        self,
        img_a_pil: PILImage.Image,
        img_b_pil: PILImage.Image,
        num_samples: int = 4000,
        min_certainty: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return matched pixel coordinates (kpts_a[M,2], kpts_b[M,2], certainty[M])."""
        import torch

        W_a, H_a = img_a_pil.size
        W_b, H_b = img_b_pil.size
        with torch.inference_mode():
            warp, certainty = self.model.match(img_a_pil, img_b_pil, device=self.device)
            matches, cert = self.model.sample(warp, certainty, num=num_samples)
            if min_certainty > 0.0:
                keep = cert >= min_certainty
                if not keep.any():
                    return (
                        np.zeros((0, 2), dtype=np.float64),
                        np.zeros((0, 2), dtype=np.float64),
                        np.zeros((0,), dtype=np.float32),
                    )
                matches = matches[keep]
                cert = cert[keep]
            kpts_a, kpts_b = self.model.to_pixel_coordinates(matches, H_a, W_a, H_b, W_b)
            return (
                kpts_a.detach().cpu().numpy().astype(np.float64),
                kpts_b.detach().cpu().numpy().astype(np.float64),
                cert.detach().cpu().numpy().astype(np.float32),
            )


def _sample_rgb_bilinear(img_rgb_f32: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    """Sample RGB colors in [0, 1] at subpixel (x, y) coordinates via bilinear interpolation."""
    H, W = img_rgb_f32.shape[:2]
    x = np.clip(kpts[:, 0], 0.0, W - 1.001)
    y = np.clip(kpts[:, 1], 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]
    c00 = img_rgb_f32[y0, x0]
    c10 = img_rgb_f32[y0, x1]
    c01 = img_rgb_f32[y1, x0]
    c11 = img_rgb_f32[y1, x1]
    return ((1 - wy) * ((1 - wx) * c00 + wx * c10) + wy * ((1 - wx) * c01 + wx * c11)).astype(np.float32)


def triangulate_pair_points(
    kpts_a: np.ndarray,
    kpts_b: np.ndarray,
    K_a: np.ndarray,
    R_a: np.ndarray,
    t_a: np.ndarray,
    K_b: np.ndarray,
    R_b: np.ndarray,
    t_b: np.ndarray,
    img_a_rgb_f32: np.ndarray,
    img_b_rgb_f32: np.ndarray,
    min_depth: float = 0.5,
    max_depth: float = 500.0,
    max_reproj_error: float = 2.0,
    min_tri_angle_deg: float = 0.5,
    max_rgb_diff: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate 2D stereo correspondences and apply 4-way geometric + color filtering."""
    if len(kpts_a) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    P_a = K_a @ np.concatenate([R_a, t_a.reshape(3, 1)], axis=1)
    P_b = K_b @ np.concatenate([R_b, t_b.reshape(3, 1)], axis=1)

    pts_4d = cv2.triangulatePoints(P_a, P_b, kpts_a.T.astype(np.float64), kpts_b.T.astype(np.float64))
    w = pts_4d[3]
    valid = np.abs(w) > 1e-8
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    pts_3d = (pts_4d[:3, valid] / w[valid]).T  # (M, 3)
    ka = kpts_a[valid]
    kb = kpts_b[valid]

    finite = np.isfinite(pts_3d).all(axis=-1)
    pts_3d, ka, kb = pts_3d[finite], ka[finite], kb[finite]
    if len(pts_3d) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    # 1. Depth bounds in both cameras
    pa = pts_3d @ R_a.T + t_a.reshape(1, 3)
    pb = pts_3d @ R_b.T + t_b.reshape(1, 3)
    za, zb = pa[:, 2], pb[:, 2]
    ok = (za > min_depth) & (za < max_depth) & (zb > min_depth) & (zb < max_depth)
    if not ok.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    pts_3d, pa, pb, ka, kb = pts_3d[ok], pa[ok], pb[ok], ka[ok], kb[ok]

    # 2. Reprojection error in both cameras
    uva = pa @ K_a.T
    uva = uva[:, :2] / uva[:, 2:3]
    uvb = pb @ K_b.T
    uvb = uvb[:, :2] / uvb[:, 2:3]
    err_a = np.linalg.norm(uva - ka, axis=-1)
    err_b = np.linalg.norm(uvb - kb, axis=-1)
    ok = (err_a < max_reproj_error) & (err_b < max_reproj_error)
    if not ok.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    pts_3d, ka, kb = pts_3d[ok], ka[ok], kb[ok]

    # 3. Triangulation parallax angle (ray_a vs ray_b)
    ca = -(R_a.T @ t_a)
    cb = -(R_b.T @ t_b)
    ra = pts_3d - ca[None, :]
    rb = pts_3d - cb[None, :]
    ra /= np.maximum(np.linalg.norm(ra, axis=-1, keepdims=True), 1e-12)
    rb /= np.maximum(np.linalg.norm(rb, axis=-1, keepdims=True), 1e-12)
    cos_ang = np.clip(np.sum(ra * rb, axis=-1), -1.0, 1.0)
    cos_thresh = float(np.cos(np.deg2rad(min_tri_angle_deg)))
    ok = cos_ang <= cos_thresh
    if not ok.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    pts_3d, ka, kb = pts_3d[ok], ka[ok], kb[ok]

    # 4. Photometric color consistency across the two views
    rgb_a = _sample_rgb_bilinear(img_a_rgb_f32, ka)
    rgb_b = _sample_rgb_bilinear(img_b_rgb_f32, kb)
    rgb_diff = np.abs(rgb_a - rgb_b).mean(axis=-1)
    ok = rgb_diff < max_rgb_diff
    if not ok.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    xyz_out = pts_3d[ok].astype(np.float32)
    rgb_out = np.clip(0.5 * (rgb_a[ok] + rgb_b[ok]), 0.0, 1.0).astype(np.float32)
    return xyz_out, rgb_out


def voxel_average(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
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


def triangulate_frame_roma(
    frame_idx: int,
    image_path_fn: Callable[[str, int], Path],
    cam_entries: Sequence[CamEntry],
    pairs: Sequence[Tuple[int, int]],
    matcher: RoMaMatcher,
    med_depth: float,
    num_samples_per_pair: int = 4000,
    min_certainty: float = 0.5,
    max_reproj_error: float = 2.0,
    min_tri_angle_deg: float = 0.5,
    max_rgb_diff: float = 0.15,
    frame_voxel_ratio: float = 0.0025,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate one multi-view frame across all selected camera pairs via RoMa."""
    used_cams = sorted({i for pair in pairs for i in pair})
    pil_cache: Dict[int, PILImage.Image] = {}
    rgb_cache: Dict[int, np.ndarray] = {}
    for ci in used_cams:
        cam_name = cam_entries[ci][0]
        p = image_path_fn(cam_name, frame_idx)
        im = PILImage.open(p).convert("RGB")
        pil_cache[ci] = im
        rgb_cache[ci] = np.asarray(im, dtype=np.float32) / 255.0

    min_depth = max(0.1 * med_depth, 0.3)
    max_depth = max(30.0 * med_depth, 500.0)

    xyz_parts: List[np.ndarray] = []
    rgb_parts: List[np.ndarray] = []
    for ia, ib in pairs:
        kpts_a, kpts_b, _ = matcher.match_pair(
            pil_cache[ia], pil_cache[ib], num_samples=num_samples_per_pair, min_certainty=min_certainty
        )
        if len(kpts_a) == 0:
            continue
        _, K_a, R_a, t_a, _, _ = cam_entries[ia]
        _, K_b, R_b, t_b, _, _ = cam_entries[ib]
        xyz_p, rgb_p = triangulate_pair_points(
            kpts_a=kpts_a,
            kpts_b=kpts_b,
            K_a=K_a,
            R_a=R_a,
            t_a=t_a,
            K_b=K_b,
            R_b=R_b,
            t_b=t_b,
            img_a_rgb_f32=rgb_cache[ia],
            img_b_rgb_f32=rgb_cache[ib],
            min_depth=min_depth,
            max_depth=max_depth,
            max_reproj_error=max_reproj_error,
            min_tri_angle_deg=min_tri_angle_deg,
            max_rgb_diff=max_rgb_diff,
        )
        if len(xyz_p) > 0:
            xyz_parts.append(xyz_p)
            rgb_parts.append(rgb_p)

    if not xyz_parts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    xyz_all = np.concatenate(xyz_parts, axis=0)
    rgb_all = np.concatenate(rgb_parts, axis=0)
    if frame_voxel_ratio > 0:
        return voxel_average(xyz_all, rgb_all, voxel_size=max(frame_voxel_ratio * med_depth, 1e-4))
    return xyz_all, rgb_all


def estimate_frame_pair_velocities(
    xyz_t: np.ndarray,
    xyz_nb: np.ndarray,
    sign: float = 1.0,
    dt_frames: float = 1.0,
    max_vel_dist: float = 0.5,
    knn_k: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Paper Section 3.2 kNN velocity between two frames (in world units per frame).

    Returns (velocities_per_frame[N,3] float32, has_velocity[N] bool) in world units/frame,
    matching `init_common.read_init_arrays()`, which multiplies by `target_span = N - 1`.
    """
    n = len(xyz_t)
    vel = np.zeros((n, 3), dtype=np.float32)
    has_vel = np.zeros((n,), dtype=bool)
    if n == 0 or len(xyz_nb) == 0 or dt_frames <= 0:
        return vel, has_vel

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
        vel[valid] = ((disp * w[..., None]).sum(axis=1) / float(dt_frames)).astype(np.float32)
        has_vel[valid] = True
    return vel, has_vel


def denoise_velocities_spatial(
    xyz: np.ndarray,
    vel: np.ndarray,
    has_vel: np.ndarray,
    k_neighbors: int = 15,
    coherence_ratio: float = 1.0,
    max_speed: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spatially median-filter kNN velocities to suppress random point-sampling jitter.

    Coherent moving limbs/objects have aligned neighbor displacements (|median_v| >=
    coherence_ratio * local_mad), while random sampling jitter cancels out and is zeroed.
    """
    n = len(xyz)
    if n == 0 or not has_vel.any():
        return vel.copy(), has_vel.copy()

    k_eff = min(k_neighbors, n)
    if k_eff < 3:
        out_v = vel.copy()
        out_h = has_vel.copy()
    else:
        _, nb_idx = cKDTree(xyz).query(xyz, k=k_eff, workers=-1)
        nb_v = vel[nb_idx]  # (N, k, 3)
        med_v = np.median(nb_v, axis=1).astype(np.float32)
        mad_v = np.median(np.linalg.norm(nb_v - med_v[:, None, :], axis=-1), axis=1)
        med_norm = np.linalg.norm(med_v, axis=-1)
        coherent = has_vel & (med_norm >= coherence_ratio * mad_v)
        out_v = np.where(coherent[:, None], med_v, 0.0).astype(np.float32)
        out_h = coherent.astype(bool)

    if max_speed is not None and max_speed > 0:
        sp = np.linalg.norm(out_v, axis=-1)
        too_fast = sp > max_speed
        if too_fast.any():
            out_v[too_fast] = 0.0
            out_h[too_fast] = False
    return out_v, out_h


def generate_far_background_hemisphere(
    cam_entries: Sequence[CamEntry],
    exclude_cams: Optional[Iterable[str]] = None,
    n_pts: int = 40_000,
    az_deg: float = 85.0,
    el_deg: float = 50.0,
    r_min_mult: float = 3.5,
    r_max_mult: float = 200.0,
    color_val: float = 0.7,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a wide-FOV log-depth far-field static background dome from training cameras.

    Covers distant outdoor houses, trees, and sky seen through forward/side windows where
    multi-view triangulation fails due to tiny parallax or glass reflections. Strictly
    excludes `exclude_cams` (held-out test views).
    """
    if n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    excluded = set(exclude_cams or ())
    train_cams = [c for c in cam_entries if c[0] not in excluded]
    if not train_cams:
        train_cams = list(cam_entries)

    centers = np.array([-(R.T @ t) for _, _, R, t, _, _ in train_cams], dtype=np.float64)
    cam_mean = centers.mean(axis=0)
    rig_radius = max(float(np.linalg.norm(centers - cam_mean[None, :], axis=1).max()), 1.0)

    # Average camera-to-world rotation across training cameras (orthonormalized via SVD)
    c2w_rots = np.array([R.T for _, _, R, _, _, _ in train_cams], dtype=np.float64)
    U, _, Vt = np.linalg.svd(c2w_rots.mean(axis=0))
    R_c2w = U @ Vt
    if np.linalg.det(R_c2w) < 0:
        U[:, -1] *= -1.0
        R_c2w = U @ Vt

    rng = np.random.default_rng(seed)
    az = rng.uniform(np.deg2rad(-az_deg), np.deg2rad(az_deg), n_pts)
    el = rng.uniform(np.deg2rad(-el_deg), np.deg2rad(el_deg), n_pts)
    r = np.exp(rng.uniform(np.log(r_min_mult * rig_radius), np.log(r_max_mult * rig_radius), n_pts))
    x_c = r * np.cos(el) * np.sin(az)
    y_c = r * np.sin(el)
    z_c = r * np.cos(el) * np.cos(az)
    p_cam = np.stack([x_c, y_c, z_c], axis=-1)
    xyz = (p_cam @ R_c2w.T + cam_mean[None, :]).astype(np.float32)
    rgb = np.full((n_pts, 3), float(color_val), dtype=np.float32)
    return xyz, rgb


def compute_temporal_dynamic_masks(
    image_path_fn: Callable[[str, int], Path],
    cam_entries: Sequence[CamEntry],
    n_frames: int,
    exclude_cams: Optional[Iterable[str]] = None,
    n_sample_frames: int = 12,
    max_cams: int = 8,
    std_threshold: float = 0.035,
    downscale: int = 4,
) -> List[MaskEntry]:
    """Compute per-camera binary dynamic pixel masks from temporal RGB std across frames."""
    excluded = set(exclude_cams or ())
    train_cams = [c for c in cam_entries if c[0] not in excluded]
    if not train_cams:
        train_cams = list(cam_entries)

    frame_ids = sorted(set(int(f) for f in np.linspace(0, max(n_frames - 1, 0), min(n_sample_frames, n_frames), dtype=int)))
    if len(frame_ids) < 2:
        return []

    cam_step = max(1, len(train_cams) // max_cams)
    selected = train_cams[::cam_step][:max_cams]
    masks: List[MaskEntry] = []
    for cam_name, K, R, t, W, H in selected:
        w_s = max(W // downscale, 1)
        h_s = max(H // downscale, 1)
        stack = []
        for f in frame_ids:
            p = image_path_fn(cam_name, f)
            if not p.is_file():
                continue
            with PILImage.open(p) as im:
                stack.append(np.asarray(im.convert("RGB").resize((w_s, h_s), PILImage.BILINEAR), dtype=np.float32) / 255.0)
        if len(stack) < 2:
            continue
        arr = np.stack(stack, axis=0)
        std_map = arr.std(axis=0).max(axis=-1)
        dyn = std_map >= std_threshold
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


def classify_dynamic_points_by_masks(
    xyz: np.ndarray,
    masks: Sequence[MaskEntry],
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


def build_roma_init_4d_npz(
    image_path_fn: Callable[[str, int], Path],
    cam_entries: Sequence[CamEntry],
    n_frames: int,
    keyframe_step: int,
    med_depth: float,
    output_npz: Path,
    exclude_cams: Optional[Iterable[str]] = None,
    sync_offsets: Optional[Dict[str, float]] = None,
    video_fps: float = 60.0,
    max_sync_diff_frames: Optional[float] = 0.8,
    pairs_per_cam: int = 2,
    samples_per_pair: int = 4000,
    min_certainty: float = 0.5,
    max_reproj_error: float = 2.0,
    min_tri_angle_deg: float = 0.5,
    max_static_pts: int = 150_000,
    max_dynamic_pts: int = 200_000,
    far_background_pts: int = 0,
    velocity_mode: str = "consecutive",
    denoise_vel: bool = True,
    dyn_dur_mult: float = 0.8,
    static_duration: float = 2.0,
    model_dir: Optional[Path] = None,
    device: str = "cuda:0",
    matcher: Optional[RoMaMatcher] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Unified Paper Section 3.2 RoMa 4D initialization for N3DV & SelfCap.

    Triangulates every keyframe `kf` (plus `kf + 1` when `velocity_mode="consecutive"`,
    or pairs `kf -> kf_next` when `velocity_mode="keyframes"`), splits static vs. dynamic
    via 2D temporal-std masks (excluding held-out test views), estimates spatially
    denoised kNN velocities in world units per frame, and optionally adds a wide-FOV
    far-field background dome for outdoor window scenes.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    span = float(max(n_frames - 1, 1))
    if velocity_mode not in ("consecutive", "keyframes"):
        raise ValueError(f"Unsupported velocity_mode: {velocity_mode}")

    pairs = select_camera_pairs(
        cam_entries=cam_entries,
        exclude_cams=exclude_cams,
        pairs_per_cam=pairs_per_cam,
        sync_offsets=sync_offsets,
        video_fps=video_fps,
        max_sync_diff_frames=max_sync_diff_frames,
    )
    if not pairs:
        raise RuntimeError("No valid training camera pairs found for RoMa triangulation")
    print(
        f"[RoMa] Selected {len(pairs)} training camera pairs (pairs_per_cam={pairs_per_cam}, "
        f"excluded={sorted(set(exclude_cams or ()))})"
    )

    temporal_masks = compute_temporal_dynamic_masks(
        image_path_fn=image_path_fn,
        cam_entries=cam_entries,
        n_frames=n_frames,
        exclude_cams=exclude_cams,
    )
    if temporal_masks:
        dyn_pct = float(np.mean([m[-1].mean() for m in temporal_masks]) * 100.0)
        print(f"[RoMa] 2D temporal-std masks built across {len(temporal_masks)} train views (avg dynamic area={dyn_pct:.1f}%)")

    if matcher is None:
        matcher = RoMaMatcher(device=device, model_dir=model_dir)

    keyframes = sorted(set(list(range(0, n_frames, keyframe_step)) + [n_frames - 1]))
    # Build set of frames needed (keyframes + consecutive neighbor for exact t->t+1 velocity)
    frame_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_frame_cloud(f_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if f_idx not in frame_cache:
            frame_cache[f_idx] = triangulate_frame_roma(
                frame_idx=f_idx,
                image_path_fn=image_path_fn,
                cam_entries=cam_entries,
                pairs=pairs,
                matcher=matcher,
                med_depth=med_depth,
                num_samples_per_pair=samples_per_pair,
                min_certainty=min_certainty,
                max_reproj_error=max_reproj_error,
                min_tri_angle_deg=min_tri_angle_deg,
            )
        return frame_cache[f_idx]

    mode_desc = "+ consecutive t->t+1 velocity pairs" if velocity_mode == "consecutive" else "with kf->kf_next denoised velocities"
    print(f"[RoMa] Triangulating {len(keyframes)} keyframes ({mode_desc})...")
    static_xyz_parts: List[np.ndarray] = []
    static_rgb_parts: List[np.ndarray] = []
    dyn_records: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    max_vel_per_frame = max(0.03 * med_depth, 0.15)
    per_kf_dyn_cap = (max_dynamic_pts // max(len(keyframes), 1)) if max_dynamic_pts > 0 else 0

    for k_idx, kf in enumerate(keyframes):
        k_i = k_idx + 1
        xyz_k, rgb_k = _get_frame_cloud(kf)
        if velocity_mode == "keyframes":
            if k_idx + 1 < len(keyframes):
                nb_f = keyframes[k_idx + 1]
                dt_frames = float(nb_f - kf)
                xyz_nb, _ = _get_frame_cloud(nb_f)
                sign = 1.0
            elif k_idx - 1 >= 0:
                nb_f = keyframes[k_idx - 1]
                dt_frames = float(kf - nb_f)
                xyz_nb, _ = _get_frame_cloud(nb_f)
                sign = -1.0
            else:
                xyz_nb, sign, dt_frames = np.zeros((0, 3), dtype=np.float32), 1.0, 1.0
        else:
            dt_frames = 1.0
            if kf + 1 < n_frames:
                xyz_nb, _ = _get_frame_cloud(kf + 1)
                sign = 1.0
            elif kf - 1 >= 0:
                xyz_nb, _ = _get_frame_cloud(kf - 1)
                sign = -1.0
            else:
                xyz_nb, sign = np.zeros((0, 3), dtype=np.float32), 1.0

        if len(xyz_k) > 0:
            if temporal_masks:
                is_dyn = classify_dynamic_points_by_masks(xyz_k, temporal_masks)
            else:
                is_dyn = np.ones((len(xyz_k),), dtype=bool)

            if (~is_dyn).any():
                static_xyz_parts.append(xyz_k[~is_dyn])
                static_rgb_parts.append(rgb_k[~is_dyn])

            xyz_d = xyz_k[is_dyn]
            rgb_d = rgb_k[is_dyn]
            if per_kf_dyn_cap > 0 and len(xyz_d) > per_kf_dyn_cap:
                sel = np.sort(rng.choice(len(xyz_d), size=per_kf_dyn_cap, replace=False))
                xyz_d = xyz_d[sel]
                rgb_d = rgb_d[sel]

            max_vel_dist = max(0.05 * med_depth, 0.15) * min(dt_frames, 3.0)
            vel_d, has_vel_d = estimate_frame_pair_velocities(
                xyz_t=xyz_d,
                xyz_nb=xyz_nb,
                sign=sign,
                dt_frames=dt_frames,
                max_vel_dist=max_vel_dist,
                knn_k=3,
            )
            if denoise_vel and len(xyz_d) > 0:
                vel_d, has_vel_d = denoise_velocities_spatial(
                    xyz=xyz_d,
                    vel=vel_d,
                    has_vel=has_vel_d,
                    k_neighbors=15,
                    coherence_ratio=1.0,
                    max_speed=max_vel_per_frame,
                )
            dyn_records.append((kf, xyz_d, rgb_d, vel_d, has_vel_d))

        # Free memory for frames no longer needed by later keyframes
        keep_from = kf if velocity_mode == "consecutive" else (keyframes[k_idx] if k_idx + 1 == len(keyframes) else kf)
        for old_f in list(frame_cache.keys()):
            if old_f < keep_from:
                del frame_cache[old_f]

        if k_i == 1 or k_i % 5 == 0 or k_i == len(keyframes):
            n_d = len(dyn_records[-1][1]) if dyn_records and dyn_records[-1][0] == kf else 0
            print(
                f"  [{k_i:2d}/{len(keyframes)}] frame {kf:04d}: total={len(xyz_k):,} pts "
                f"(dyn={n_d:,}) [{time.time() - t0:.1f}s]",
                flush=True,
            )

    # Deduplicate static background anchor across all keyframes
    if static_xyz_parts:
        raw_s_xyz = np.concatenate(static_xyz_parts, axis=0)
        raw_s_rgb = np.concatenate(static_rgb_parts, axis=0)
        static_xyz, static_rgb = voxel_average(raw_s_xyz, raw_s_rgb, voxel_size=max(0.005 * med_depth, 1e-3))
        if max_static_pts > 0 and len(static_xyz) > max_static_pts:
            sel = np.sort(rng.choice(len(static_xyz), size=max_static_pts, replace=False))
            static_xyz, static_rgb = static_xyz[sel], static_rgb[sel]
    else:
        static_xyz = np.zeros((0, 3), dtype=np.float32)
        static_rgb = np.zeros((0, 3), dtype=np.float32)

    far_xyz, far_rgb = generate_far_background_hemisphere(
        cam_entries=cam_entries,
        exclude_cams=exclude_cams,
        n_pts=far_background_pts,
        seed=seed + 81,
    )
    if len(far_xyz) > 0:
        print(f"[RoMa] Added {len(far_xyz):,} wide-FOV far-field background dome anchors (train cameras only)")
        if len(static_xyz) > 0:
            static_xyz = np.concatenate([static_xyz, far_xyz], axis=0)
            static_rgb = np.concatenate([static_rgb, far_rgb], axis=0)
        else:
            static_xyz, static_rgb = far_xyz, far_rgb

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

    dyn_dur_val = float(min(0.5, max(dyn_dur_mult * keyframe_step / span, 2.0 / span)))
    total_dyn = 0
    total_with_vel = 0
    for kf, xyz_d, rgb_d, vel_d, has_vel_d in dyn_records:
        if len(xyz_d) == 0:
            continue
        t_norm = float(kf) / span
        all_pos.append(xyz_d.astype(np.float32))
        all_vel.append(vel_d.astype(np.float32))
        all_col.append(rgb_d.astype(np.float32))
        all_t.append(np.full((len(xyz_d), 1), t_norm, dtype=np.float32))
        all_dur.append(np.full((len(xyz_d), 1), dyn_dur_val, dtype=np.float32))
        all_has_vel.append(has_vel_d.astype(bool))
        total_dyn += len(xyz_d)
        total_with_vel += int(has_vel_d.sum())

    if not all_pos:
        raise RuntimeError("RoMa triangulation produced zero valid 3D points")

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
        n_keyframes=np.int64(len(keyframes)),
        keyframe_step=np.int64(keyframe_step),
        mode="roma_keyframes",
    )

    stats = {
        "total_pts": int(len(positions)),
        "static_pts": int(len(static_xyz)),
        "dynamic_pts": int(total_dyn),
        "dynamic_with_vel": int(total_with_vel),
        "n_keyframes": int(len(keyframes)),
        "n_pairs": int(len(pairs)),
    }
    print(
        f"[RoMa Init4D] Saved {output_npz} | total={stats['total_pts']:,} "
        f"(static={stats['static_pts']:,}, dynamic={stats['dynamic_pts']:,}, "
        f"with_vel={stats['dynamic_with_vel']:,}, keyframes={stats['n_keyframes']}) "
        f"in {time.time() - t0:.1f}s"
    )

    ref_xyz = static_xyz if len(static_xyz) > 0 else positions[: min(len(positions), 50_000)]
    ref_rgb = (
        (static_rgb if len(static_xyz) > 0 else colors[: len(ref_xyz)]) * 255.0
    ).clip(0, 255).astype(np.uint8)
    return ref_xyz, ref_rgb, stats

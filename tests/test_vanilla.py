"""CPU regressions for the fixes retained on vanilla main.

Run with the project's installed runtime dependencies:
    python -m unittest discover -s tests -v
"""

import contextlib
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from datasets.FreeTime_dataset import FreeTimeDataset, _detect_image_format, find_available_colmap_frames, load_sync_offsets
import combine_frames_fast_keyframes as combiner
from freetime_ops import MIN_DURATION, SPLAT_KEYS, duration_bounds, regularization_4d, temporal_opacity, validate_vanilla_checkpoint
from init_common import apply_scene_transform, read_init_arrays
import simple_trainer as trainer
from video_io import MP4Writer
from viewer_4d import Config4D, Splats4D


def write_npz(path, n=11, **overrides):
    values = dict(
        positions=np.arange(n * 3, dtype=np.float32).reshape(n, 3) * 0.01,
        velocities=np.full((n, 3), 0.01, dtype=np.float32),
        colors=np.full((n, 3), 0.5, dtype=np.float32),
        times=np.arange(n, dtype=np.float32) / max(n - 1, 1),
        durations=np.linspace(0.04, 0.14, n, dtype=np.float32),
        frame_start=0, frame_end=n, keyframe_step=2,
    )
    values.update(overrides)
    np.savez(path, **values)
    return values


def make_runner(cfg=None, n=8):
    cfg = cfg or trainer.Config(start_frame=0, end_frame=11)
    runner = object.__new__(trainer.FreeTime4DRunner)
    runner.cfg = cfg
    runner.device = "cpu"
    runner.scene_scale = 2.0
    runner.world_rank = 0
    runner.start_step = 0
    runner.duration_bounds = duration_bounds(cfg.end_frame - cfg.start_frame, cfg.min_duration_frames, cfg.max_duration_frames)
    runner.lr_schedule_steps = cfg.lr_schedule_steps or cfg.max_steps
    runner.sample_seed = 42
    runner.strategy_state = cfg.strategy.initialize_state(scene_scale=runner.scene_scale)
    initial = dict(
        positions=torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) * 0.01,
        velocities=torch.full((n, 3), 0.02),
        colors=torch.full((n, 3), 0.5),
        times=torch.full((n, 1), 0.5),
        durations=torch.linspace(0.04, 0.14, n).reshape(n, 1),
    )
    runner.effective_init_duration = trainer.resolve_init_duration(cfg, initial["durations"])
    runner.splats, runner.optimizers = trainer.create_splats_with_optimizers_4d(
        cfg, initial, runner.scene_scale, "cpu",
    )
    runner.grad_accum = torch.ones(n)
    runner.grad_count = 2
    return runner


class InitializationTests(unittest.TestCase):
    def test_subrange_preserves_physical_time_duration_and_displacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.npz"
            original = write_npz(path, frame_start=100, frame_end=111)
            actual = read_init_arrays(str(path), 102, 108)
            np.testing.assert_allclose(actual["times"], np.arange(6) / 5, atol=1e-7)
            np.testing.assert_allclose(actual["durations"], original["durations"][2:8] * 2)
            np.testing.assert_allclose(actual["velocities"] / 5, original["velocities"][2:8])
            np.testing.assert_array_equal(actual["positions"], original["positions"][2:8])

    def test_legacy_combiner_end_and_denominator_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            write_npz(path, n=10, times=np.arange(10, dtype=np.float32) / 10,
                      frame_end=9, mode="keyframes_with_velocity")
            actual = read_init_arrays(str(path), 0, 10)
            np.testing.assert_allclose(actual["times"], np.arange(10) / 9, atol=1e-7)
            np.testing.assert_allclose(actual["velocities"], 0.09)

    def test_all_loaders_share_time_and_float32_transform_fixes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.npz"
            original = write_npz(path)
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] *= 2
            transform[:3, 3] = [10, 20, 30]
            for loader in (trainer.load_init_npz, trainer.load_init_npz_stratified,
                           trainer.load_init_npz_keyframe):
                with self.subTest(loader=loader.__name__):
                    values = loader(str(path), max_samples=0, frame_end=11, transform=transform)
                    np.testing.assert_allclose(values["positions"], original["positions"] * 2 + [10, 20, 30], atol=1e-6)
                    np.testing.assert_allclose(values["velocities"], 0.2)
                    np.testing.assert_allclose(values["durations"].flatten(), original["durations"])
                    self.assertTrue(all(value.dtype == torch.float32 for value in values.values()))

    def test_no_sampling_and_small_budgets_never_erase_the_point_set(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.npz"
            write_npz(path)
            for loader in (trainer.load_init_npz, trainer.load_init_npz_stratified,
                           trainer.load_init_npz_keyframe):
                with self.subTest(loader=loader.__name__):
                    self.assertEqual(len(loader(str(path), max_samples=0, frame_end=11)["times"]), 11)
                    self.assertEqual(len(loader(str(path), max_samples=2, frame_end=11)["times"]), 2)

    def test_missing_durations_use_keyframe_gap_without_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.npz"
            values = write_npz(path)
            values.pop("durations")
            np.savez(path, **values)
            result = trainer.load_init_npz_keyframe(str(path), frame_end=11, max_samples=0)
            np.testing.assert_allclose(result["durations"], 0.4)

    def test_jittered_times_group_by_frame(self):
        times = np.array([0.1999, 0.2, 0.2001, 0.6, 0.6001], dtype=np.float32)
        groups = trainer._time_groups(times, 11)
        self.assertEqual([group.tolist() for group in groups], [[0, 1, 2], [3, 4]])

    def test_empty_range_and_malformed_arrays_fail_at_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "init.npz"
            write_npz(path)
            with self.assertRaisesRegex(ValueError, "No initialization points"):
                read_init_arrays(str(path), 40, 50)
            with self.assertRaisesRegex(ValueError, "greater"):
                read_init_arrays(str(path), 3, 3)
            write_npz(path, velocities=np.zeros((2, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "velocities"):
                read_init_arrays(str(path), 0, 11)

    def test_scene_translation_does_not_change_velocity(self):
        transform = np.eye(4)
        transform[:3, 3] = 100
        points, velocities = apply_scene_transform(np.zeros((2, 3)), np.ones((2, 3)), transform)
        np.testing.assert_array_equal(points, 100)
        np.testing.assert_array_equal(velocities, 1)
        self.assertEqual(points.dtype, np.float32)


class CombinerAndDatasetTests(unittest.TestCase):
    def test_knn_averages_requested_neighbors_and_handles_small_clouds(self):
        source = np.zeros((1, 3), dtype=np.float32)
        target = np.array([[0.1, 0, 0], [0.3, 0, 0]], dtype=np.float32)
        velocity, valid = combiner.compute_velocity_knn(source, target, k=8, n_workers=1)
        np.testing.assert_allclose(velocity, [[0.2, 0, 0]])
        self.assertTrue(valid.all())

    def test_combiner_to_loader_keeps_endpoint_and_real_frame_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = np.arange(12, dtype=np.float32).reshape(4, 3) * 10
            for frame in (10, 14, 17):
                np.save(root / f"points3d_frame{frame:06d}.npy", base + [0.1 * (frame - 10), 0, 0])
            output = root / "init.npz"
            argv = ["combiner", "--input-dir", str(root), "--output-path", str(output),
                    "--frame-start", "10", "--frame-end", "17", "--keyframe-step", "4"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                combiner.main()
            with np.load(output) as values:
                self.assertEqual(int(values["frame_end"]), 18)
                self.assertEqual(int(values["time_denominator"]), 7)
                np.testing.assert_allclose(np.unique(values["times"]), [0, 4 / 7, 1])
                np.testing.assert_allclose(values["velocities"][:8, 0], 0.1, atol=2e-6)
            actual = read_init_arrays(str(output), 10, 18)
            self.assertEqual(float(actual["times"].max()), 1.0)
            np.testing.assert_allclose(actual["velocities"][:8, 0] / 7, 0.1, atol=2e-6)

    def test_image_extension_detection_accepts_existing_webp_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "000001.WEBP").touch()
            result = _detect_image_format(directory)
            self.assertEqual(result["extension"], ".WEBP")
            self.assertEqual(result["frame_start"], 1)

    def test_existing_colmap_initializers_find_sorted_frame_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for frame in (1, 3, 9):
                path = root / f"frame_{frame:06d}"
                path.mkdir()
                (path / "points3D.bin").touch()
            self.assertEqual([frame for frame, _ in find_available_colmap_frames(directory, 1, 9)], [1, 3])


class ModelAndResumeTests(unittest.TestCase):
    def test_factory_keeps_only_vanilla_parameters_and_npz_durations(self):
        runner = make_runner()
        self.assertEqual(set(runner.splats), SPLAT_KEYS)
        torch.testing.assert_close(runner.splats["durations"].exp().flatten(), torch.linspace(0.04, 0.14, 8))
        torch.testing.assert_close(runner.splats["quats"], torch.tensor([1., 0., 0., 0.]).repeat(8, 1))

    def test_auto_duration_sentinel_cannot_enter_log_math(self):
        cfg = trainer.Config(init_duration=-1, keyframe_step=-1)
        value = trainer.resolve_init_duration(cfg, torch.zeros(4, 1))
        self.assertGreater(value, 0)
        self.assertTrue(math.isfinite(value))

    def test_duration_projection_preserves_gradients_at_the_floor(self):
        runner = make_runner()
        with torch.no_grad():
            runner.splats["durations"].fill_(math.log(1e-6))
        runner._project_temporal_params()
        runner.compute_temporal_opacity(0.51).sum().backward()
        self.assertTrue((runner.splats["durations"].grad.abs() > 0).all())
        torch.testing.assert_close(runner.splats["durations"].exp(), torch.full((8, 1), MIN_DURATION))

    def test_paper_regularizer_stops_only_temporal_gradients(self):
        opacity = torch.tensor([0.3, 0.7], requires_grad=True)
        temporal = torch.tensor([0.5, 1.0], requires_grad=True)
        loss = regularization_4d(opacity, temporal)
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), 0.425, places=6)
        self.assertIsNone(temporal.grad)
        torch.testing.assert_close(opacity.grad, torch.tensor([0.25, 0.5]))

    def test_resume_uses_identical_adam_settings_and_loads_state(self):
        original = make_runner()
        sum(value.square().sum() for value in original.splats.values()).backward()
        for optimizer in original.optimizers.values():
            optimizer.step()
        checkpoint = dict(step=14, splats=original.splats.state_dict(),
                          optimizers={name: opt.state_dict() for name, opt in original.optimizers.items()},
                          legacy_numpy_scalar=np.float32(1), use_velocity=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(checkpoint, path)
            restored = make_runner()
            restored.load_checkpoint(str(path))
        self.assertEqual(restored.start_step, 15)
        self.assertFalse(restored.cfg.use_velocity)
        for name, optimizer in restored.optimizers.items():
            self.assertIs(type(optimizer), torch.optim.Adam)
            old = original.optimizers[name]
            for setting in ("lr", "eps", "betas"):
                self.assertEqual(optimizer.param_groups[0][setting], old.param_groups[0][setting])
            torch.testing.assert_close(optimizer.state[restored.splats[name]]["exp_avg"],
                                       old.state[original.splats[name]]["exp_avg"])

    def test_resume_without_optimizer_state_keeps_batch_and_scene_scaling(self):
        cfg = trainer.Config(batch_size=4)
        runner = make_runner(cfg)
        expected = trainer.create_optimizers(cfg, runner.splats, runner.scene_scale)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(dict(step=0, splats=runner.splats.state_dict()), path)
            runner.load_checkpoint(str(path))
        for name, optimizer in runner.optimizers.items():
            self.assertEqual(optimizer.param_groups[0]["lr"], expected[name].param_groups[0]["lr"])

    def test_unsupported_checkpoints_are_rejected_instead_of_silently_reinterpreted(self):
        splats = make_runner().splats.state_dict()
        validate_vanilla_checkpoint({"splats": splats})
        variants = [
            {"splats": {**splats, "marginal_gates": torch.zeros(8, 1)}},
            {"splats": splats, "time_units": "seconds"},
            {"splats": splats, "model_spec": {"duration_activation": "sigmoid"}},
            {"splats": splats, "color_correction": {"bias": torch.ones(3)}},
        ]
        for checkpoint in variants:
            with self.subTest(keys=list(checkpoint)), self.assertRaisesRegex(ValueError, "incompatible with the Vanilla FreeTimeGS model"):
                validate_vanilla_checkpoint(checkpoint)

    def test_relocation_keeps_sources_and_resets_changed_optimizer_state(self):
        runner = make_runner(trainer.Config(relocation_max_ratio=1), n=20)
        sum(value.square().sum() for value in runner.splats.values()).backward()
        for optimizer in runner.optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            runner.splats["opacities"][:4] = torch.logit(torch.tensor(1e-4))
        before = {name: value.detach().clone() for name, value in runner.splats.items()}
        self.assertEqual(runner.relocate_gaussians(0), 4)
        for name, value in runner.splats.items():
            torch.testing.assert_close(value[4:], before[name][4:])
            self.assertEqual(float(runner.optimizers[name].state[value]["exp_avg"][:4].abs().sum()), 0)
        self.assertEqual(runner.grad_count, 0)
        self.assertEqual(float(runner.grad_accum.sum()), 0)


class ExportTests(unittest.TestCase):
    def test_compact_export_uses_activated_duration_and_velocity_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = trainer.Config(result_dir=directory, start_frame=0, end_frame=5, use_velocity=False)
            runner = make_runner(cfg)
            runner._export_ply_compact(7)
            for frame in (0, 2, 4):
                path = next(Path(directory).rglob(f"frame_{frame:06d}.npz"))
                with np.load(path) as actual:
                    t = frame / 4
                    opacity = runner.splats["opacities"].sigmoid() * runner.compute_temporal_opacity(t)
                    mask = opacity > cfg.export_ply_opacity_threshold
                    np.testing.assert_array_equal(actual["indices"], torch.where(mask)[0].numpy())
                    np.testing.assert_allclose(actual["opacities"], opacity[mask].detach().numpy(), atol=1e-3)
                    np.testing.assert_allclose(actual["positions"], runner.splats["means"][mask].detach().numpy(), atol=1e-3)

    def test_ply_export_preserves_raw_scale_and_combined_opacity(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = trainer.Config(result_dir=directory, start_frame=0, end_frame=3,
                                 export_ply_frame_step=1)
            runner = make_runner(cfg)
            runner._export_ply_full(7)
            vertex = PlyData.read(Path(directory) / "ply_sequence_step7/frame_000001.ply")["vertex"]
            np.testing.assert_allclose(vertex["scale_0"], runner.splats["scales"][:, 0].detach().numpy())
            np.testing.assert_allclose(vertex["opacity"], runner.splats["opacities"].detach().numpy(), atol=1e-6)
            self.assertFalse((Path(directory) / "ply_sequence_step7/frame_000000.ply").exists())

    def test_ply_export_frames_layout_writes_queen_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = trainer.Config(
                result_dir=directory,
                start_frame=0,
                end_frame=3,
                export_ply_frame_step=1,
                export_ply_layout="frames",
            )
            runner = make_runner(cfg)
            runner._export_ply_full(29999)
            ply_path = Path(directory) / "frames/0001/point_cloud/iteration_30000/point_cloud.ply"
            self.assertTrue(ply_path.is_file())
            vertex = PlyData.read(ply_path)["vertex"]
            np.testing.assert_allclose(vertex["scale_0"], runner.splats["scales"][:, 0].detach().numpy())
            self.assertFalse((Path(directory) / "frames/0000/point_cloud/iteration_30000/point_cloud.ply").exists())

    def test_viewer_matches_training_temporal_and_motion_equations(self):
        runner = make_runner(trainer.Config(use_velocity=False))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(dict(splats=runner.splats.state_dict(), use_velocity=False, n_frames=11), path)
            viewer = Splats4D(str(path), Config4D(device="cpu", use_spatial_filter=False, precompute_visibility=False))
        torch.testing.assert_close(viewer.compute_temporal_opacity(0.51), runner.compute_temporal_opacity(0.51))
        torch.testing.assert_close(viewer.compute_positions_at_time(0.51), runner.compute_positions_at_time(0.51))
        self.assertEqual(viewer.cfg.total_frames, 11)

    def test_video_writer_handles_odd_dimensions_and_flushes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.mp4"
            with MP4Writer(str(path), 30, 9, 7) as writer:
                for _ in range(3):
                    writer.append_data(np.full((7, 9, 3), 128, dtype=np.uint8))
            reader = cv2.VideoCapture(str(path))
            try:
                success, frame = reader.read()
                self.assertTrue(success)
                self.assertEqual(frame.shape, (8, 10, 3))
            finally:
                reader.release()


class SelfCapPrepTests(unittest.TestCase):
    def test_prepare_selfcap_max_dynamic_pts_preserves_dense_and_caps_dynamic(self):
        import prepare_selfcap as ps

        def write_xyz_ply(path: Path, xyz: np.ndarray):
            dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
            arr = np.zeros(len(xyz), dtype=dtype)
            arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            arr["red"], arr["green"], arr["blue"] = 128, 128, 128
            PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))

        with tempfile.TemporaryDirectory() as directory:
            rel = Path(directory) / "mock-release"
            (rel / "dense_pcds").mkdir(parents=True)
            (rel / "pcds").mkdir(parents=True)
            # 30 static dense anchor points near origin
            rng = np.random.default_rng(0)
            dense_xyz = rng.uniform(-0.1, 0.1, size=(30, 3)).astype(np.float32)
            write_xyz_ply(rel / "dense_pcds" / "000000.ply", dense_xyz)
            # 10 frames, each with 50 far-away moving points (all dynamic)
            for f in range(10):
                dyn_xyz = (rng.uniform(2.0, 3.0, size=(50, 3)) + f * 0.05).astype(np.float32)
                write_xyz_ply(rel / "pcds" / f"{f:06d}.ply", dyn_xyz)

            out_npz = Path(directory) / "init_4d_v2.npz"
            with contextlib.redirect_stdout(io.StringIO()):
                ps.build_4d_init_npz(
                    rel, 0, 10, out_npz,
                    pcd_step=2, max_dynamic_pts=60, static_repeat_keep_ratio=0.0,
                )
            with np.load(out_npz) as data:
                # 6 keyframes (0, 2, 4, 6, 8, 9) -> floor(60 / 6) = 10 dynamic pts/keyframe -> 60 dynamic + 30 dense = 90
                self.assertEqual(len(data["positions"]), 90)
                self.assertEqual(int(data["n_keyframes"]), 6)
                self.assertEqual(int(data["keyframe_step"]), 2)

    def test_sync_json_adjusts_dataset_timestamps_with_exact_sign(self):
        import json
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Missing sync.json returns empty dict
            self.assertEqual(load_sync_offsets(str(root)), {})

            # Write sync.json with negative (-0.05s = -3 frames @ 60fps) and positive (+0.025s = +1.5 frames) offsets
            (root / "sync.json").write_text(json.dumps({"0000": -0.05, "0001": 0.025}), encoding="utf-8")
            offsets = load_sync_offsets(str(root))
            self.assertAlmostEqual(offsets["0000"], -0.05)
            self.assertAlmostEqual(offsets["0001"], 0.025)

            for cam in ("0000", "0001"):
                cdir = root / "images" / cam
                cdir.mkdir(parents=True)
                for f in range(11):
                    cv2.imwrite(str(cdir / f"{f:06d}.png"), np.full((8, 8, 3), 128, dtype=np.uint8))

            parser = SimpleNamespace(
                camera_names=["0000", "0001"],
                campaths=[str(root / "images" / "0000"), str(root / "images" / "0001")],
                camera_ids=[1, 2],
                Ks_dict={1: np.eye(3, dtype=np.float32), 2: np.eye(3, dtype=np.float32)},
                params_dict={1: np.zeros(0), 2: np.zeros(0)},
                camtoworlds=np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)]),
                mask_dict={1: None, 2: None},
                factor=1,
                total_frames=11,
                start_frame=0,
                frame_start_offset=0,
                frame_digits=6,
                image_format=".png",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ds_tr = FreeTimeDataset(parser, split="train", test_set=[1], sync_offsets=offsets, video_fps=60.0)
                ds_va = FreeTimeDataset(parser, split="val", test_set=[1], sync_offsets=offsets, video_fps=60.0)
                ds_raw = FreeTimeDataset(parser, split="val", test_set=[1], sync_offsets=None, video_fps=60.0)

            # Frame 5, span=10:
            # cam 0000 (sync=-0.05s = -3.0f): effective_frame = 5 - (-3.0) = 8.0 -> t = 0.8
            # cam 0001 (sync=+0.025s = +1.5f): effective_frame = 5 - 1.5 = 3.5 -> t = 0.35
            self.assertAlmostEqual(ds_tr[5]["time"], 0.8, places=6)
            self.assertAlmostEqual(ds_va[5]["time"], 0.35, places=6)
            self.assertAlmostEqual(ds_raw[5]["time"], 0.5, places=6)

    def test_prepare_n3dv_symlinks_colmap_remap_and_init_npz(self):
        import prepare_n3dv
        from datasets.FreeTime_dataset import FreeTimeParser

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "queen_src" / "demo_scene"
            out = root / "processed" / "demo_scene"
            cams = ["cam00", "cam02", "cam05"]
            n_frames = 12
            # Create read-only style QUEEN layout (<cam>/images/0000.png + colmap/images/r_00i.png + colmap/sparse/0)
            (src / "colmap" / "images").mkdir(parents=True)
            for idx, cam in enumerate(cams):
                cdir = src / cam / "images"
                cdir.mkdir(parents=True)
                for f in range(n_frames):
                    img = np.full((16, 20, 3), 20 * idx + f, dtype=np.uint8)
                    cv2.imwrite(str(cdir / f"{f:04d}.png"), img)
                cv2.imwrite(str(src / "colmap" / "images" / f"r_{idx:03d}.png"),
                            np.full((16, 20, 3), 20 * idx, dtype=np.uint8))

            # Build source SIMPLE_PINHOLE COLMAP reconstruction
            col_cameras = {
                1: prepare_n3dv.Camera(id=1, model="SIMPLE_PINHOLE", width=20, height=16,
                                       params=np.array([15.0, 10.0, 8.0], dtype=np.float64)),
            }
            col_images = {}
            for idx in range(len(cams)):
                col_images[idx + 1] = prepare_n3dv.Image(
                    id=idx + 1,
                    qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    tvec=np.array([float(idx), 0.0, 5.0], dtype=np.float64),
                    camera_id=1,
                    name=f"r_{idx:03d}.png",
                    xys=np.zeros((0, 2), dtype=np.float64),
                    point3D_ids=np.zeros((0,), dtype=np.int64),
                )
            col_pts = {
                i + 1: prepare_n3dv.Point3D(
                    id=i + 1,
                    xyz=np.array([float(i) * 0.2, float(i % 3) * 0.1, 10.0 + i * 0.1], dtype=np.float64),
                    rgb=np.array([100, 120, 140], dtype=np.uint8),
                    error=0.1,
                    image_ids=np.zeros((0,), dtype=np.int32),
                    point2D_idxs=np.zeros((0,), dtype=np.int32),
                )
                for i in range(20)
            }
            (src / "sparse_").mkdir(parents=True)
            prepare_n3dv.write_model(col_cameras, col_images, col_pts, str(src / "sparse_"), ext=".bin")
            # Write matching poses_bounds.npy so cross-check guardrail is also exercised
            pb = np.zeros((len(cams), 17), dtype=np.float64)
            for idx in range(len(cams)):
                # R=I, t=[idx, 0, 5] -> cam_center = -R^T t = [-idx, 0, -5]
                pose35 = np.zeros((3, 5), dtype=np.float64)
                pose35[:, :3] = np.eye(3)
                pose35[:, 3] = np.array([-float(idx), 0.0, -5.0])
                pb[idx, :15] = pose35.reshape(-1)
                pb[idx, 15:] = [1.0, 20.0]
            np.save(src / "poses_bounds.npy", pb)

            # Run prepare_n3dv.link_n3dv_images + load_source_colmap_cameras + build_n3dv_init_4d_npz + write_n3dv_colmap_sparse
            found_cams = prepare_n3dv.discover_n3dv_cameras(src)
            self.assertEqual(found_cams, cams)
            w, h = prepare_n3dv.link_n3dv_images(src, out, found_cams, n_frames=n_frames)
            self.assertEqual((w, h), (20, 16))
            for cam in cams:
                link = out / "images" / cam
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), (src / cam / "images").resolve())

            cam_entries, s_xyz, s_rgb = prepare_n3dv.load_source_colmap_cameras(src, found_cams, verify_pixel_match=True)
            self.assertEqual([c[0] for c in cam_entries], cams)

            # Synthetic 4-keyframe clouds: 5 static pts (present in all 4 kfs) + 2 moving pts per kf
            static_base = np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 10.0], [0.0, 1.0, 10.0],
                                    [1.0, 1.0, 10.0], [0.5, 0.5, 11.0]], dtype=np.float32)
            kf_clouds = {}
            for kf in (0, 4, 8, 11):
                dyn = np.array([[3.0 + 0.1 * kf, 0.0, 10.0], [4.0 + 0.1 * kf, 1.0, 10.0]], dtype=np.float32)
                xyz = np.concatenate([static_base, dyn], axis=0)
                rgb = np.full_like(xyz, 0.5)
                kf_clouds[kf] = (xyz, rgb)

            ref_xyz, ref_rgb, stats = prepare_n3dv.build_n3dv_init_4d_npz(
                keyframe_clouds=kf_clouds,
                sparse_xyz=s_xyz,
                sparse_rgb=s_rgb,
                extra_static_xyz=np.zeros((0, 3), dtype=np.float32),
                extra_static_rgb=np.zeros((0, 3), dtype=np.float32),
                n_frames=n_frames,
                keyframe_step=4,
                med_depth=10.0,
                output_npz=out / "init_4d.npz",
                static_min_kf_count=3,
            )
            self.assertGreaterEqual(stats["static_pts"], 5)
            self.assertEqual(stats["dynamic_pts"], 8)
            self.assertGreater(stats["dynamic_with_vel"], 0)
            # Verify NPZ velocities are stored in units/frame (~0.1 along x), so read_init_arrays scales by (N-1)
            with np.load(out / "init_4d.npz") as npz_data:
                hv = npz_data["has_velocity"]
                np.testing.assert_allclose(npz_data["velocities"][hv, 0], 0.1, atol=1e-4)
            loaded = read_init_arrays(str(out / "init_4d.npz"), 0, n_frames)
            self.assertAlmostEqual(float(loaded["velocities"][:, 0].max()), 0.1 * (n_frames - 1), places=3)

            prepare_n3dv.write_n3dv_colmap_sparse(out / "sparse" / "0", cam_entries, ref_xyz, ref_rgb)

            # Verify FreeTimeParser loads the symlinked dataset cleanly
            with contextlib.redirect_stdout(io.StringIO()):
                parser = FreeTimeParser(data_dir=str(out), factor=1, normalize=True, start_frame=0, end_frame=n_frames)
            self.assertEqual(parser.camera_names, cams)
            self.assertEqual(parser.frame_digits, 4)

            # Verify N3DV 300-frame duration floor (1.2 frames) is strictly isolated from SelfCap (MIN_DURATION=0.02)
            n3dv_min, _ = duration_bounds(300, min_frames=1.2)
            selfcap_min, _ = duration_bounds(60, min_frames=None)
            self.assertAlmostEqual(n3dv_min, 1.2 / 299.0, places=6)
            self.assertAlmostEqual(selfcap_min, MIN_DURATION, places=6)

    def test_roma_select_camera_pairs_excludes_test_cam_and_respects_sync(self):
        import roma_init

        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        # 5 cameras along x-axis: cam00 is held-out test view; cam02 has a 2-frame sync offset
        cam_entries = [
            ("cam00", K, R, np.array([0.0, 0.0, 0.0]), 640, 480),
            ("cam01", K, R, np.array([-1.0, 0.0, 0.0]), 640, 480),
            ("cam02", K, R, np.array([-2.0, 0.0, 0.0]), 640, 480),
            ("cam03", K, R, np.array([-3.0, 0.0, 0.0]), 640, 480),
            ("cam04", K, R, np.array([-4.0, 0.0, 0.0]), 640, 480),
        ]
        pairs = roma_init.select_camera_pairs(cam_entries, exclude_cams={"cam00"}, pairs_per_cam=2)
        self.assertGreater(len(pairs), 0)
        for ia, ib in pairs:
            self.assertNotEqual(cam_entries[ia][0], "cam00")
            self.assertNotEqual(cam_entries[ib][0], "cam00")

        # With sync.json where cam01 & cam03 are in-sync (0.0s), cam02 is shifted by 0.05s (3.0f @ 60fps),
        # cam04 is shifted by 0.052s (3.12f @ 60fps), pairs_per_cam=1 must pair (cam01, cam03) and (cam02, cam04)
        sync_offsets = {"cam01": 0.0, "cam02": 0.05, "cam03": 0.002, "cam04": 0.052}
        sync_pairs = roma_init.select_camera_pairs(
            cam_entries,
            exclude_cams={"cam00"},
            pairs_per_cam=1,
            sync_offsets=sync_offsets,
            video_fps=60.0,
            max_sync_diff_frames=0.8,
        )
        named_pairs = {(cam_entries[a][0], cam_entries[b][0]) for a, b in sync_pairs}
        self.assertEqual(named_pairs, {("cam01", "cam03"), ("cam02", "cam04")})

    def test_roma_triangulate_pair_points_recovers_exact_3d_and_filters_outliers(self):
        import roma_init

        K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_a = np.eye(3, dtype=np.float64)
        t_a = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        R_b = np.eye(3, dtype=np.float64)
        t_b = np.array([-1.0, 0.0, 0.0], dtype=np.float64)  # Camera B center at (+1, 0, 0)

        gt_pts = np.array(
            [
                [0.2, -0.1, 4.0],
                [0.5, 0.3, 6.0],
                [0.8, -0.4, 8.0],
                [0.0, 0.0, -3.0],   # behind camera -> must be rejected
                [0.3, 0.1, 5.0],    # will corrupt 2D match -> reproj error must reject
                [0.6, 0.2, 5.0],    # will have mismatched color -> photometric filter must reject
            ],
            dtype=np.float64,
        )

        def proj(pts, R, t):
            pc = pts @ R.T + t[None, :]
            uv = pc @ K.T
            return uv[:, :2] / uv[:, 2:3]

        ka = proj(gt_pts, R_a, t_a)
        kb = proj(gt_pts, R_b, t_b)
        kb[4, 1] += 12.0  # Shift perpendicular to horizontal epipolar line -> large reprojection error

        img_a = np.full((240, 320, 3), 0.6, dtype=np.float32)
        img_b = np.full((240, 320, 3), 0.6, dtype=np.float32)
        # Paint mismatched patch around point 5 in camera B
        u5, v5 = int(round(kb[5, 0])), int(round(kb[5, 1]))
        img_b[max(0, v5 - 2):v5 + 3, max(0, u5 - 2):u5 + 3] = 0.05

        xyz_out, rgb_out = roma_init.triangulate_pair_points(
            kpts_a=ka,
            kpts_b=kb,
            K_a=K,
            R_a=R_a,
            t_a=t_a,
            K_b=K,
            R_b=R_b,
            t_b=t_b,
            img_a_rgb_f32=img_a,
            img_b_rgb_f32=img_b,
            min_depth=0.5,
            max_depth=100.0,
            max_reproj_error=2.0,
            min_tri_angle_deg=0.5,
            max_rgb_diff=0.15,
        )
        self.assertEqual(len(xyz_out), 3)
        np.testing.assert_allclose(xyz_out, gt_pts[:3], atol=1e-4)
        np.testing.assert_allclose(rgb_out, 0.6, atol=1e-3)

    def test_roma_t_to_t1_velocity_units(self):
        import roma_init

        n_frames = 20
        true_v = np.array([0.05, -0.02, 0.01], dtype=np.float32)
        pts_t0 = np.array([[0.0, 0.0, 5.0], [1.0, 0.5, 5.5], [-0.5, 0.2, 6.0]], dtype=np.float32)
        pts_t1 = pts_t0 + true_v[None, :]

        # Forward t -> t+1
        vel_fwd, has_fwd = roma_init.estimate_frame_pair_velocities(
            xyz_t=pts_t0, xyz_nb=pts_t1, sign=1.0, max_vel_dist=0.5, knn_k=1
        )
        self.assertTrue(bool(has_fwd.all()))
        np.testing.assert_allclose(vel_fwd, np.broadcast_to(true_v, pts_t0.shape), atol=1e-5)

        # Backward (last frame t -> t-1 with sign=-1.0) recovers the same forward velocity
        vel_bwd, has_bwd = roma_init.estimate_frame_pair_velocities(
            xyz_t=pts_t1, xyz_nb=pts_t0, sign=-1.0, max_vel_dist=0.5, knn_k=1
        )
        self.assertTrue(bool(has_bwd.all()))
        np.testing.assert_allclose(vel_bwd, np.broadcast_to(true_v, pts_t1.shape), atol=1e-5)

        # Verify init_common.read_init_arrays scales per-frame velocity by (n_frames - 1)
        with tempfile.TemporaryDirectory() as directory:
            npz_path = Path(directory) / "init_4d_roma.npz"
            np.savez(
                npz_path,
                positions=pts_t0,
                velocities=vel_fwd,
                colors=np.full_like(pts_t0, 0.5),
                times=np.zeros((len(pts_t0), 1), dtype=np.float32),
                durations=np.full((len(pts_t0), 1), 0.1, dtype=np.float32),
                has_velocity=has_fwd,
                frame_start=np.int64(0),
                frame_end=np.int64(n_frames),
                time_denominator=np.float64(n_frames - 1),
            )
            loaded = read_init_arrays(str(npz_path), 0, n_frames)
            np.testing.assert_allclose(
                loaded["velocities"],
                np.broadcast_to(true_v * (n_frames - 1), pts_t0.shape),
                atol=1e-4,
            )

    def test_roma_denoise_velocities_and_far_background_hemisphere(self):
        import roma_init

        rng = np.random.default_rng(7)
        # Cluster 1: 25 coherent moving points with true velocity [0.04, 0, 0] + tiny noise
        xyz_coh = rng.normal(loc=[0.0, 0.0, 5.0], scale=0.05, size=(25, 3)).astype(np.float32)
        vel_coh = (np.array([0.04, 0.0, 0.0], dtype=np.float32) + rng.normal(0.0, 0.003, size=(25, 3))).astype(np.float32)
        # Cluster 2: 25 stationary points with incoherent random sampling jitter
        xyz_jit = rng.normal(loc=[5.0, 0.0, 5.0], scale=0.05, size=(25, 3)).astype(np.float32)
        vel_jit = rng.normal(0.0, 0.08, size=(25, 3)).astype(np.float32)

        xyz = np.concatenate([xyz_coh, xyz_jit], axis=0)
        vel = np.concatenate([vel_coh, vel_jit], axis=0)
        has_vel = np.ones((len(xyz),), dtype=bool)
        clean_v, clean_h = roma_init.denoise_velocities_spatial(
            xyz, vel, has_vel, k_neighbors=15, coherence_ratio=1.0, max_speed=0.5
        )
        # Coherent cluster keeps velocity ~ [0.04, 0, 0]; jitter cluster gets zeroed
        self.assertTrue(bool(clean_h[:25].all()))
        np.testing.assert_allclose(clean_v[:25].mean(axis=0), [0.04, 0.0, 0.0], atol=0.005)
        self.assertLess(int(clean_h[25:].sum()), 5)
        self.assertLess(float(np.linalg.norm(clean_v[25:], axis=-1).mean()), 0.02)

        # Far-field hemisphere strictly excludes test_cam (even if test_cam is placed far away)
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        cams = [
            ("cam00", K, R, np.array([-1000.0, 0.0, 0.0]), 640, 480),  # Wildly offset test cam
            ("cam01", K, R, np.array([-1.0, 0.0, 0.0]), 640, 480),
            ("cam02", K, R, np.array([1.0, 0.0, 0.0]), 640, 480),
        ]
        far_xyz, far_rgb = roma_init.generate_far_background_hemisphere(
            cams, exclude_cams={"cam00"}, n_pts=200, r_min_mult=4.0, r_max_mult=50.0, seed=0
        )
        self.assertEqual(far_xyz.shape, (200, 3))
        self.assertEqual(far_rgb.shape, (200, 3))
        # Centered around train cameras (origin, rig_r=1.0), all points have z > 0 and r in [4, 50]
        r = np.linalg.norm(far_xyz, axis=-1)
        self.assertTrue(bool((far_xyz[:, 2] > 0).all()))
        self.assertGreaterEqual(float(r.min()), 3.9)
        self.assertLessEqual(float(r.max()), 50.1)


if __name__ == "__main__":
    unittest.main()

"""CPU tests for training config, HDF5 v2/legacy conversion, and transforms."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import h5py
import numpy as np
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1]
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))
import config  # ruff:ignore[module-import-not-at-top-of-file]
import run  # ruff:ignore[module-import-not-at-top-of-file]


def _load_converter():
    fake_lerobot = types.ModuleType("lerobot")
    fake_common = types.ModuleType("lerobot.common")
    fake_datasets = types.ModuleType("lerobot.common.datasets")
    fake_ld = types.ModuleType("lerobot.common.datasets.lerobot_dataset")
    fake_ld.LeRobotDataset = object  # type: ignore[attr-defined]
    path = (
        config.RUNTIME
        / "examples/anytouch2/convert_univtac_sim_delta_eef_to_lerobot.py"
    )
    with mock.patch.dict(
        sys.modules,
        {
            "lerobot": fake_lerobot,
            "lerobot.common": fake_common,
            "lerobot.common.datasets": fake_datasets,
            "lerobot.common.datasets.lerobot_dataset": fake_ld,
        },
    ):
        spec = importlib.util.spec_from_file_location("training_converter", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _write_v2_episode(path: Path, instruction: str, offset: float) -> None:
    rgb = np.full((8, 10, 3), (30, 90, 150), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=98)
    jpg = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    vlen = h5py.vlen_dtype(np.uint8)
    with h5py.File(path, "w") as f:
        f.attrs["schema_version"] = 2
        f.attrs["instruction"] = instruction
        f.attrs["image_encoding"] = "jpeg_rgb"
        f["step"] = np.array([0, 2, 4], dtype=np.int64)
        f["embodiment/state"] = np.arange(24, dtype=np.float32).reshape(3, 8) + offset
        f["embodiment/ee"] = np.zeros((3, 7), dtype=np.float32)
        for key in (
            "observation/head/rgb",
            "observation/wrist/rgb",
            "tactile/left/marker_rgb",
            "tactile/right/marker_rgb",
        ):
            ds = f.create_dataset(key, shape=(3,), dtype=vlen)
            ds[:] = [jpg, jpg, jpg]


def _write_legacy_episode(path: Path, instruction: str, offset: float) -> None:
    image = np.full((8, 10, 3), (30, 90, 150), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    with h5py.File(path, "w") as f:
        f.attrs["instruction"] = instruction
        f["step"] = np.array([0, 2, 4], dtype=np.int64)
        f["embodiment/joint"] = np.arange(27, dtype=np.float32).reshape(3, 9) + offset
        for key in (
            "observation/head/rgb",
            "observation/wrist/rgb",
            "tactile/left_tactile/rgb_marker",
            "tactile/right_tactile/rgb_marker",
        ):
            f[key] = np.asarray([encoded.tobytes()] * 3, dtype=f"S{len(encoded)}")


class TrainingPipelineTests(unittest.TestCase):
    def test_v2_and_legacy_conversion(self) -> None:
        converter = _load_converter()

        class FakeDataset:
            def __init__(self) -> None:
                self.pending: list[dict] = []
                self.episodes: list[list[dict]] = []

            def add_frame(self, frame: dict) -> None:
                self.pending.append(frame)

            def save_episode(self) -> None:
                self.episodes.append(self.pending)
                self.pending = []

        args = types.SimpleNamespace(
            image_size=(10, 8),
            control_mode="abs_joint",
            task_prompt=None,
            frame_stride=1,
            target_offset=1,
            gripper_mode="left",
            read_retries=0,
            read_retry_delay=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_path = root / "episode.h5"
            legacy_path = root / "0.hdf5"
            _write_v2_episode(v2_path, "v2 task", 10.0)
            _write_legacy_episode(legacy_path, "legacy task", 100.0)

            found = converter.base.sorted_hdf5_paths(root, None)
            self.assertEqual(found, [legacy_path, v2_path])

            ds = FakeDataset()
            self.assertEqual(converter.convert_episode(ds, v2_path, args), 3)
            self.assertEqual(converter.convert_episode(ds, legacy_path, args), 3)

            v2_ep, legacy_ep = ds.episodes
            self.assertTrue(all(f["task"] == "v2 task" for f in v2_ep))
            np.testing.assert_allclose(v2_ep[0]["image"][0, 0], (30, 90, 150), atol=4)
            expected_v2 = np.arange(24, dtype=np.float32).reshape(3, 8) + 10.0
            np.testing.assert_array_equal(v2_ep[0]["state"], expected_v2[0])
            np.testing.assert_array_equal(v2_ep[0]["actions"], expected_v2[1])
            np.testing.assert_array_equal(v2_ep[2]["actions"], expected_v2[2])

            self.assertTrue(all(f["task"] == "legacy task" for f in legacy_ep))
            np.testing.assert_allclose(
                legacy_ep[0]["image"][0, 0], (30, 90, 150), atol=4
            )

    def test_tasks_and_show_cli(self) -> None:
        self.assertEqual(len(config.TASKS), 11)
        for task in (*config.TASKS, "ga", "in_b_v2"):
            output = subprocess.run(
                [sys.executable, str(TRAINING / "run.py"), "show", "--task", task],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(output.stdout)
            self.assertEqual(parsed["batch_size"], 64)
            self.assertEqual(parsed["action_horizon"], 50)
            self.assertEqual(parsed["task"], config.normalize_task(task))
        self.assertEqual(config.normalize_task("insert_block_v1"), "in_b_v1")
        self.assertEqual(config.normalize_task("insert_block_v2"), "in_b_v2")
        self.assertEqual(config.normalize_task("grasp_chip"), "gc")
        self.assertEqual(config.steps_for("in_b_v1"), 10_000)
        self.assertEqual(config.steps_for("in_b_v2"), 20_000)
        self.assertEqual(config.steps_for("insert_block_v2"), 20_000)
        self.assertNotEqual(config.normalize_task("in_b_v1"), config.normalize_task("in_b_v2"))
        with self.assertRaises(ValueError):
            config.steps_for("unknown")

    def test_missing_inputs_fail_before_loading_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch.object(run, "DATA", root / "data"),
                mock.patch.object(run, "WEIGHTS", root / "weights"),
                mock.patch.object(sys, "argv", ["run.py", "train", "--task", "ga"]),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "Dataset not found"):
                    run.main()
                (root / "data/lerobot/ga").mkdir(parents=True)
                with self.assertRaisesRegex(FileNotFoundError, "norm_stats.json"):
                    run.main()
                stats = root / "data/stats/openvtla/ga/norm_stats.json"
                stats.parent.mkdir(parents=True)
                stats.touch()
                with self.assertRaisesRegex(
                    FileNotFoundError, "checkpoint-4frames.pth"
                ):
                    run.main()

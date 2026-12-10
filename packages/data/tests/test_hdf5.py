"""Unit tests for HDF5 v2 writer, reader, RGB-JPEG round-trip, and validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

import h5py
import numpy as np

from openvitac_data import (
    SCHEMA_VERSION,
    ActionSpec,
    CameraMeta,
    EpisodeExtra,
    EpisodeMeta,
    Frame,
    Hdf5EpisodeReader,
    Hdf5EpisodeWriter,
    Hdf5SchemaError,
    PadTactileMeta,
    TactileFrame,
)


def _meta(*, with_tactile: bool = True) -> EpisodeMeta[EpisodeExtra]:
    pads = (
        (
            PadTactileMeta(
                side="left",
                width=12,
                height=8,
                image_streams=("rgb", "marker_rgb", "depth"),
                contact_object="usb",
            ),
            PadTactileMeta(
                side="right",
                width=12,
                height=8,
                image_streams=("rgb", "marker_rgb", "depth"),
                contact_object="usb",
            ),
        )
        if with_tactile
        else ()
    )
    return EpisodeMeta(
        schema_version=SCHEMA_VERSION,
        task_id="insert_USB",
        sim_dt=8333,
        joint_names=("j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"),
        cameras=(
            CameraMeta(role="head", prim_path="/World/Head", width=16, height=12),
            CameraMeta(
                role="wrist",
                prim_path="/World/Wrist",
                width=16,
                height=12,
                mount="ee_link",
            ),
        ),
        action=ActionSpec(
            representation="abs_joint_pos",
            joint_names=("j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"),
        ),
        extra=EpisodeExtra(
            seed=42,
            instruction="insert the USB",
            outcome="unknown",
            randomization={"usb_x": 0.01, "variant": "default"},
        ),
        episode_id="ep_00",
        tactile=pads,
    )


def _solid(h: int, w: int, rgb: tuple[int, int, int]) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., :] = rgb
    return arr


def _frame(i: int, *, with_tactile: bool = True) -> Frame:
    tactile = (
        {
            side: TactileFrame(
                side=side,
                rgb=_solid(8, 12, (20 + 10 * i, 120, 180)),
                marker_rgb=_solid(8, 12, (30 + 10 * i, 100, 160)),
                depth=np.full((8, 12), 0.002 * (i + 1), dtype=np.float32),
                pose=np.array(
                    [0.3, 0.0, 0.1 + 0.01 * i, 1.0, 0.0, 0.0, 0.0],
                    dtype=np.float32,
                ),
            )
            for side in ("left", "right")
        }
        if with_tactile
        else None
    )
    return Frame(
        images={
            "head": _solid(12, 16, (210, 40, 20)),
            "wrist": _solid(12, 16, (10, 200, 50)),
        },
        joint_pos=np.full(8, float(i), dtype=np.float32),
        joint_vel=np.full(8, 0.5, dtype=np.float32),
        action=np.full(8, float(i + 1), dtype=np.float32),
        state=np.arange(8, dtype=np.float32) + i,
        ee_pose=np.array([0.4, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        step=i * 2,
        timestamp_us=i * 16666,
        tactile=tactile,
        actors={
            "usb": np.array([0.4, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        },
    )


class Hdf5V2Tests(unittest.TestCase):
    def test_roundtrip_flat_paths_jpeg_rgb_and_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.h5"
            with Hdf5EpisodeWriter(path, _meta()) as writer:
                writer.append(_frame(0))
                writer.append(_frame(1))
                writer.set_outcome("success")
                self.assertEqual(writer.frame_count, 2)

            with h5py.File(path, "r") as raw:
                self.assertEqual(int(cast(int, raw.attrs["schema_version"])), 2)
                self.assertEqual(raw.attrs["image_encoding"], "jpeg_rgb")
                self.assertEqual(raw.attrs["outcome"], "success")
                for key in (
                    "step",
                    "timestamp_us",
                    "embodiment/joint",
                    "embodiment/joint_vel",
                    "embodiment/action",
                    "embodiment/state",
                    "embodiment/ee",
                    "observation/head/rgb",
                    "observation/wrist/rgb",
                    "tactile/left/rgb",
                    "tactile/left/marker_rgb",
                    "tactile/left/depth",
                    "tactile/left/pose",
                    "actor/usb",
                ):
                    self.assertIn(key, raw)

            with Hdf5EpisodeReader(path) as reader:
                self.assertEqual(reader.frame_count, 2)
                np.testing.assert_array_equal(reader.timestamps_us, [0, 16666])
                self.assertEqual(reader.meta.extra.outcome, "success")
                self.assertEqual(reader.meta.tactile[0].contact_object, "usb")
                frames = list(reader)
                self.assertEqual(len(frames), 2)
                # True RGB channels preserved (red stays red, not swapped to blue).
                np.testing.assert_allclose(
                    frames[0].images["head"][0, 0], (210, 40, 20), atol=5
                )
                np.testing.assert_allclose(
                    frames[0].images["wrist"][0, 0], (10, 200, 50), atol=5
                )
                assert frames[1].tactile is not None
                assert frames[1].tactile["left"].marker_rgb is not None
                np.testing.assert_allclose(
                    frames[1].tactile["left"].marker_rgb[0, 0], (40, 100, 160), atol=5
                )
                np.testing.assert_array_equal(
                    frames[1].state, np.arange(8, dtype=np.float32) + 1
                )

    def test_inconsistent_stream_length_raises_schema_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.h5"
            with Hdf5EpisodeWriter(path, _meta(with_tactile=False)) as writer:
                writer.append(_frame(0, with_tactile=False))
                writer.append(_frame(1, with_tactile=False))
            with h5py.File(path, "r+") as raw:
                cast(h5py.Dataset, raw["embodiment/ee"]).resize((1, 7))
            with self.assertRaises(Hdf5SchemaError):
                Hdf5EpisodeReader(path)

    def test_wrong_schema_version_and_missing_tactile_stream_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1.h5"
            with Hdf5EpisodeWriter(path, _meta(with_tactile=False)) as writer:
                writer.append(_frame(0, with_tactile=False))
            with h5py.File(path, "r+") as raw:
                raw.attrs["schema_version"] = 1
            with self.assertRaises(Hdf5SchemaError):
                Hdf5EpisodeReader(path)

            bad_tac = Path(tmp) / "bad_tac.h5"
            with Hdf5EpisodeWriter(bad_tac, _meta(with_tactile=True)) as writer:
                f = _frame(0, with_tactile=True)
                assert f.tactile is not None
                f.tactile["left"] = TactileFrame(
                    side="left", rgb=_solid(8, 12, (1, 2, 3))
                )
                with self.assertRaisesRegex(ValueError, "missing required"):
                    writer.append(f)


if __name__ == "__main__":
    unittest.main()

"""Collect preflight validation and Scene close ownership."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from openvitac_cli.commands import collect as collect_module
from openvitac_cli.commands.collect import (
    _DEFAULT_STEPS,
    _open_scene,
    _validate_run_parameters,
    collect,
)


class _FakeScene:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events if events is not None else []

    def close(self) -> None:
        self.events.append("close")


class _FakeGripper:
    capabilities: frozenset[str] = frozenset()


class _FakeArm:
    gripper = _FakeGripper()


class _FakeUnsupportedScene(_FakeScene):
    arm = _FakeArm()


@contextlib.contextmanager
def _fake_launch(**_kwargs):
    yield object()


class ValidateRunParametersTests(unittest.TestCase):
    def test_default_budget(self) -> None:
        self.assertEqual(
            _validate_run_parameters(
                steps=None,
                seed=0,
                no_video=False,
                expert=False,
                record_every=2,
            ),
            _DEFAULT_STEPS,
        )
        self.assertEqual(
            _validate_run_parameters(
                steps=None,
                seed=0,
                no_video=False,
                expert=True,
                record_every=2,
            ),
            2400,
        )
        self.assertEqual(
            _validate_run_parameters(
                steps=None,
                seed=0,
                no_video=False,
                expert=True,
                record_every=2,
                timeout_s=25.0,
            ),
            3000,
        )

    def test_zero_steps_is_rejected(self) -> None:
        for steps in (0, -1):
            with self.assertRaisesRegex(ValueError, "--steps"):
                _validate_run_parameters(
                    steps=steps,
                    seed=0,
                    no_video=True,
                    expert=False,
                    record_every=2,
                )

    def test_one_step_requires_no_video(self) -> None:
        with self.assertRaisesRegex(ValueError, "video needs"):
            _validate_run_parameters(
                steps=1,
                seed=0,
                no_video=False,
                expert=False,
                record_every=2,
            )
        self.assertEqual(
            _validate_run_parameters(
                steps=1,
                seed=0,
                no_video=True,
                expert=False,
                record_every=2,
            ),
            1,
        )

    def test_video_needs_two_recorded_frames(self) -> None:
        # Two steps at the default cadence record only step 0.
        with self.assertRaisesRegex(ValueError, "video needs"):
            _validate_run_parameters(
                steps=2,
                seed=0,
                no_video=False,
                expert=False,
                record_every=2,
            )

    def test_negative_seed_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "--seed"):
            _validate_run_parameters(
                steps=10,
                seed=-1,
                no_video=False,
                expert=False,
                record_every=2,
            )

    def test_validation_happens_before_launch(self) -> None:
        with mock.patch.object(
            collect_module.sim, "launch", side_effect=AssertionError("launched")
        ):
            with self.assertRaisesRegex(ValueError, "--seed"):
                collect("insert_USB", seed=-1)
            with self.assertRaisesRegex(ValueError, "--steps"):
                collect("insert_USB", steps=0, no_video=True)
            with self.assertRaisesRegex(ValueError, "video needs"):
                collect("insert_USB", steps=1)


class OpenSceneTests(unittest.TestCase):
    def test_capability_failure_closes_the_scene(self) -> None:
        scene = _FakeUnsupportedScene()
        with (
            mock.patch.object(collect_module.sim, "Scene", return_value=scene),
            self.assertRaisesRegex(RuntimeError, "requires gripper"),
        ):
            _open_scene(
                "insert_USB",
                cast(Any, object()),
                tactile=False,
                optical_backend="taxim",
                taxim_device="cuda:0",
            )
        self.assertEqual(scene.events, ["close"])


class CollectRunnerLifecycleTests(unittest.TestCase):
    def test_collect_defaults_to_expert_and_single_layout(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeRunner:
            def __init__(self, task, _sim_cfg, **kwargs) -> None:
                captured["task"] = task
                captured["kwargs"] = kwargs

            def run_batch(self, **kwargs):
                captured["batch"] = kwargs
                return []

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(collect_module, "tee_output", contextlib.nullcontext),
            mock.patch.object(collect_module.sim, "launch", _fake_launch),
            mock.patch.object(collect_module, "EpisodeRunner", _FakeRunner),
        ):
            collect("insert_USB", out=Path(directory), steps=10, no_video=True)
        self.assertTrue(captured["kwargs"]["evaluate_success"])
        self.assertEqual(captured["batch"]["seeds"], [0])
        self.assertTrue(captured["batch"]["single_layout"])
        self.assertTrue(captured["batch"]["record_hdf5"])

    def test_collect_multi_seed_batch_layout_and_idle(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeRunner:
            def __init__(self, task, _sim_cfg, **kwargs) -> None:
                captured["kwargs"] = kwargs

            def run_batch(self, **kwargs):
                captured["batch"] = kwargs
                return []

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(collect_module, "tee_output", contextlib.nullcontext),
            mock.patch.object(collect_module.sim, "launch", _fake_launch),
            mock.patch.object(collect_module, "EpisodeRunner", _FakeRunner),
        ):
            collect(
                "insert_USB",
                out=Path(directory),
                seeds="0..2",
                idle=True,
                no_video=True,
            )
        self.assertFalse(captured["kwargs"]["evaluate_success"])
        self.assertEqual(captured["batch"]["seeds"], [0, 1, 2])
        self.assertFalse(captured["batch"]["single_layout"])


if __name__ == "__main__":
    unittest.main()

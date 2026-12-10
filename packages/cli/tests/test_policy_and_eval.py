"""Unit tests for seed parsing, task overrides, policies, and eval CLI."""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import websockets.sync.server

from openvitac_cli import msgpack_numpy
from openvitac_cli import runner as runner_module
from openvitac_cli.commands import eval as eval_module
from openvitac_cli.commands.eval import eval_cmd
from openvitac_cli.policy import CallablePolicy, OpenPiWebsocketPolicy, resolve_policy
from openvitac_cli.runner import (
    EpisodeResult,
    EpisodeRunner,
    parse_seeds,
    resolve_task,
)
from openvitac_cli.video import _layout_frame, layout_images
from openvitac_data import Frame, TactileFrame
from openvitac_sim import EnvObservation
from openvitac_tactile.observation import TactileObservation
from openvitac_tasks import TASKS


def _synthetic_obs(*, instruction: str = "insert the plug") -> EnvObservation:
    raw = SimpleNamespace(
        rgb={},
        joint_pos=np.zeros(9, dtype=np.float32),
        joint_vel=np.zeros(9, dtype=np.float32),
        action=np.zeros(9, dtype=np.float32),
        tactile=None,
        physics_step=0,
    )
    tactile = TactileObservation(
        seq=1,
        finger_seq=1,
        physx_step=1,
        tactile_marker_rgb={
            "left": np.full((64, 64, 3), 10, dtype=np.uint8),
            "right": np.full((64, 64, 3), 20, dtype=np.uint8),
        },
    )
    return EnvObservation(
        images={
            "head": np.full((120, 160, 3), 50, dtype=np.uint8),
            "wrist": np.full((120, 160, 3), 80, dtype=np.uint8),
        },
        joint_pos=np.zeros(9, dtype=np.float32),
        joint_vel=np.zeros(9, dtype=np.float32),
        arm_joint_pos=np.arange(7, dtype=np.float32) * 0.1,
        gripper_qpos=0.02,
        state=np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.02], dtype=np.float32),
        ee_pos=(0.4, 0.0, 0.2),
        ee_quat=(0.0, 0.0, 0.0, 1.0),
        tactile=tactile,
        instruction=instruction,
        physics_step=0,
        timestamp_us=0,
        raw=raw,  # type: ignore[arg-type]
    )


class SeedAndTaskTests(unittest.TestCase):
    def test_parse_seeds_modes(self) -> None:
        self.assertEqual(parse_seeds(seed=3), [3])
        self.assertEqual(parse_seeds(seed=5, episodes=3), [5, 6, 7])
        self.assertEqual(parse_seeds(seeds="0..3"), [0, 1, 2, 3])
        self.assertEqual(parse_seeds(seeds="0-2,5,1..2"), [0, 1, 2, 5])

    def test_parse_seeds_rejects_invalid_inputs(self) -> None:
        for kwargs in (
            {"seed": -1},
            {"episodes": 0},
            {"seeds": "0..2", "episodes": 2},
            {"seeds": ""},
            {"seeds": "5..2"},
            {"seeds": "0, "},
            {"seeds": "-1"},
            {"seeds": "abc"},
        ):
            with self.assertRaises(ValueError, msg=f"kwargs={kwargs!r}"):
                parse_seeds(**kwargs)  # type: ignore[arg-type]

    def test_resolve_task_overrides_embodiment_and_sensor(self) -> None:
        robotiq_task = resolve_task(
            "weight_classification", embodiment="franka_robotiq_xense"
        )
        self.assertEqual(robotiq_task.embodiment.name, "franka_robotiq_xense")
        self.assertEqual(robotiq_task.sensors[0].sensor.kind, "xense_ws")

        neote_task = resolve_task("weight_classification", sensor="neote")
        self.assertEqual(neote_task.embodiment.name, "franka_panda_gsmini")
        self.assertEqual(neote_task.sensors[0].sensor.kind, "neote")

        with self.assertRaises(ValueError):
            resolve_task(
                "weight_classification",
                embodiment="franka_robotiq_xense",
                sensor="gsmini",
            )

    def test_resolve_task_xense_and_neote_streams(self) -> None:
        xense_by_emb = resolve_task(
            "weight_classification", embodiment="franka_panda_xense"
        )
        self.assertEqual(xense_by_emb.embodiment.name, "franka_panda_xense")
        self.assertEqual(xense_by_emb.sensors[0].sensor.kind, "xense_ws")

        xense_by_sensor = resolve_task("weight_classification", sensor="xense_ws")
        self.assertEqual(xense_by_sensor.embodiment.name, "franka_panda_xense")
        self.assertEqual(xense_by_sensor.sensors[0].sensor.kind, "xense_ws")

        neote_task = resolve_task("weight_classification", sensor="neote")
        self.assertEqual(neote_task.embodiment.name, "franka_panda_gsmini")
        self.assertEqual(neote_task.sensors[0].sensor.kind, "neote")
        self.assertEqual(
            neote_task.sensors[0].streams,
            ("rgb", "depth", "gel_particle", "force_field", "force_field_img"),
        )

        with self.assertRaises(ValueError):
            resolve_task(
                "weight_classification",
                embodiment="franka_robotiq_xense",
                sensor="neote",
            )


class PolicyTests(unittest.TestCase):
    def test_callable_policy_function_and_class(self) -> None:
        mod_name = "_openvitac_test_dummy_policy"
        mod = types.ModuleType(mod_name)

        def fn_policy(obs: EnvObservation) -> np.ndarray:
            return obs.state + 0.01

        class ClassPolicy:
            def __init__(self) -> None:
                self.events: list[str] = []

            def reset(self, task: Any, obs: EnvObservation) -> None:
                del obs
                self.events.append(f"reset:{task.name}")

            def act(self, obs: EnvObservation) -> np.ndarray:
                self.events.append("act")
                return obs.state

            def close(self) -> None:
                self.events.append("close")

        mod.fn_policy = fn_policy  # type: ignore[attr-defined]
        mod.ClassPolicy = ClassPolicy  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod
        try:
            task = TASKS["weight_classification"]
            obs = _synthetic_obs()
            p_fn = CallablePolicy(f"{mod_name}:fn_policy")
            p_fn.reset(task, obs, world=object())
            np.testing.assert_allclose(p_fn.act(obs, world=object()), obs.state + 0.01)
            p_fn.close()

            p_cls = CallablePolicy(f"{mod_name}:ClassPolicy")
            p_cls.reset(task, obs, world=object())
            np.testing.assert_allclose(p_cls.act(obs, world=object()), obs.state)
            events = p_cls._target.events
            p_cls.close()
            self.assertEqual(
                events,
                ["reset:weight_classification", "act", "close"],
            )
        finally:
            sys.modules.pop(mod_name, None)

    def test_websocket_policy_handshake_chunking_and_relative_joint(self) -> None:
        received_obs: list[dict[str, Any]] = []
        mode = {"raise_error": False}

        def handler(conn: Any) -> None:
            conn.send(msgpack_numpy.packb({"server": "mock-openpi", "version": 1}))
            for raw in conn:
                payload = msgpack_numpy.unpackb(raw)
                received_obs.append(payload)
                if mode["raise_error"]:
                    conn.send("mock inference failure traceback")
                    return
                chunk = np.zeros((6, 8), dtype=np.float32)
                chunk[:, :7] = 0.05
                chunk[:, 7] = 0.01
                conn.send(msgpack_numpy.packb({"actions": chunk}))

        with websockets.sync.server.serve(handler, "127.0.0.1", 0) as server:
            port = server.socket.getsockname()[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            policy = OpenPiWebsocketPolicy(
                f"ws://127.0.0.1:{port}",
                open_loop_horizon=4,
                control_mode="relative_joint",
                image_size=224,
                send_tactile=True,
            )
            try:
                task = TASKS["weight_classification"]
                obs = _synthetic_obs()
                policy.reset(task, obs, world=object())
                self.assertEqual(policy.server_metadata["server"], "mock-openpi")

                actions = [policy.act(obs, world=object()) for _ in range(5)]
                self.assertEqual(len(received_obs), 2)
                first = received_obs[0]
                self.assertEqual(first["observation/state"].shape, (8,))
                self.assertEqual(first["observation/image"].shape, (224, 224, 3))
                self.assertEqual(first["observation/wrist_image"].shape, (224, 224, 3))
                self.assertEqual(
                    first["observation/left_tactile_image"].shape, (224, 224, 3)
                )
                self.assertEqual(
                    first["observation/right_tactile_image"].shape, (224, 224, 3)
                )
                self.assertEqual(first["prompt"], "insert the plug")

                expected = np.append(obs.state[:7] + 0.05, np.float32(0.01))
                for act_vec in actions:
                    np.testing.assert_allclose(act_vec, expected, atol=1e-6)

                policy.reset(task, obs, world=object())
                mode["raise_error"] = True
                with self.assertRaisesRegex(RuntimeError, "inference failure"):
                    policy.act(obs, world=object())
            finally:
                policy.close()
                server.shutdown()

    def test_websocket_policy_tactile_clip_and_action_repeat(self) -> None:
        received_obs: list[dict[str, Any]] = []

        def handler(conn: Any) -> None:
            conn.send(msgpack_numpy.packb({"server": "mock-openvtla"}))
            for raw in conn:
                payload = msgpack_numpy.unpackb(raw)
                received_obs.append(payload)
                chunk = np.stack(
                    [np.full(8, float(i + 1), dtype=np.float32) for i in range(4)],
                    axis=0,
                )
                conn.send(msgpack_numpy.packb({"actions": chunk}))

        def obs_with_marker(val: int, physics_step: int) -> EnvObservation:
            base = _synthetic_obs()
            assert base.tactile is not None
            tactile = TactileObservation(
                seq=val,
                finger_seq=val,
                physx_step=physics_step,
                tactile_marker_rgb={
                    "left": np.full((64, 64, 3), val, dtype=np.uint8),
                    "right": np.full((64, 64, 3), val + 1, dtype=np.uint8),
                },
            )
            return EnvObservation(
                images=base.images,
                joint_pos=base.joint_pos,
                joint_vel=base.joint_vel,
                arm_joint_pos=base.arm_joint_pos,
                gripper_qpos=base.gripper_qpos,
                state=base.state,
                ee_pos=base.ee_pos,
                ee_quat=base.ee_quat,
                tactile=tactile,
                instruction=base.instruction,
                physics_step=physics_step,
                timestamp_us=physics_step * 8333,
                raw=base.raw,
            )

        with websockets.sync.server.serve(handler, "127.0.0.1", 0) as server:
            port = server.socket.getsockname()[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            policy = OpenPiWebsocketPolicy(
                f"ws://127.0.0.1:{port}",
                open_loop_horizon=2,
                control_mode="abs_joint",
                image_size=64,
                send_tactile=True,
                tactile_history_frames=4,
                tactile_history_stride=2,
                record_every=2,
                action_repeat=2,
            )
            try:
                task = TASKS["weight_classification"]
                policy.reset(task, obs_with_marker(10, 0), world=object())
                out = [
                    float(
                        policy.act(obs_with_marker(10 + 10 * t, t), world=object())[0]
                    )
                    for t in range(16)
                ]
                # horizon=2 * action_repeat=2 => 4 inference calls over 16 ticks.
                self.assertEqual(len(received_obs), 4)
                self.assertEqual(
                    out,
                    [1.0, 1.0, 2.0, 2.0] * 4,
                )
                first = received_obs[0]
                self.assertNotIn("observation/left_tactile_image", first)
                self.assertEqual(
                    first["observation/left_tactile_clip"].shape, (4, 64, 64, 3)
                )
                self.assertEqual(
                    [
                        int(first["observation/left_tactile_clip"][k, 0, 0, 0])
                        for k in range(4)
                    ],
                    [10, 10, 10, 10],
                )
                # At tick 12 (recorded ticks 0,2,4,6,8,10,12 -> vals 10..130 step 20):
                fourth = received_obs[3]
                self.assertEqual(
                    [
                        int(fourth["observation/left_tactile_clip"][k, 0, 0, 0])
                        for k in range(4)
                    ],
                    [10, 50, 90, 130],
                )
            finally:
                policy.close()
                server.shutdown()


class EvalCliTests(unittest.TestCase):
    def test_preflight_validation_runs_before_launch(self) -> None:
        with mock.patch.object(
            eval_module.sim, "launch", side_effect=AssertionError("launched")
        ):
            with self.assertRaisesRegex(ValueError, "--steps"):
                eval_cmd("insert_USB", steps=0)
            with self.assertRaisesRegex(ValueError, "--seeds"):
                eval_cmd("insert_USB", seeds="bad")
            with self.assertRaisesRegex(ValueError, "unsupported policy"):
                eval_cmd("insert_USB", policy="unknown_backend")
            with self.assertRaisesRegex(ValueError, "invalid WebSocket URI"):
                eval_cmd("insert_USB", policy="ws://")

    def test_eval_writes_summary_and_closes_policy(self) -> None:
        closed = False

        class _FakePolicy:
            def reset(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def act(self, *_args: Any, **_kwargs: Any) -> None:
                return None

            def close(self) -> None:
                nonlocal closed
                closed = True

        @contextlib.contextmanager
        def _fake_launch(**_kwargs: Any):
            yield SimpleNamespace(dt=1 / 120)

        class _FakeRunner:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def run_batch(
                self, *, seeds: list[int], **_kwargs: Any
            ) -> list[EpisodeResult]:
                return [
                    EpisodeResult(
                        seed=s,
                        outcome="success" if s == 0 else "timeout",
                        steps=100,
                        recorded_frames=50,
                        duration_s=1.0,
                    )
                    for s in seeds
                ]

        fake_policy = _FakePolicy()
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(eval_module, "tee_output", contextlib.nullcontext),
            mock.patch.object(eval_module.sim, "launch", _fake_launch),
            mock.patch.object(eval_module, "resolve_policy", return_value=fake_policy),
            mock.patch.object(eval_module, "EpisodeRunner", _FakeRunner),
        ):
            eval_cmd(
                "weight_classification",
                out=Path(directory),
                seeds="0..1",
                no_video=True,
            )
            summaries = list(
                Path(directory).glob("weight_classification_eval_*/summary.json")
            )
            self.assertEqual(len(summaries), 1)
            data = json.loads(summaries[0].read_text())
            self.assertEqual(data["mode"], "eval")
            self.assertEqual(data["total"], 2)
            self.assertEqual(data["success"], 1)
            self.assertAlmostEqual(data["success_rate"], 0.5)
            self.assertTrue(closed)

    def test_resolve_policy_rejects_bad_spec(self) -> None:
        with self.assertRaises(ValueError):
            resolve_policy("invalid")


class RunnerAndVideoTests(unittest.TestCase):
    def test_episode_runner_forwards_evaluate_success(self) -> None:
        captured: dict[str, Any] = {}

        class _DummyPolicy:
            def reset(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def act(self, *_args: Any, **_kwargs: Any) -> None:
                return None

            def close(self) -> None:
                pass

        @contextlib.contextmanager
        def _fake_env(*_args: Any, **kwargs: Any):
            captured.update(kwargs)
            yield SimpleNamespace()

        runner = EpisodeRunner(
            TASKS["weight_classification"],
            SimpleNamespace(dt=1 / 120),
            policy=_DummyPolicy(),
            max_steps=10,
            evaluate_success=False,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(runner_module.sim, "Env", _fake_env),
        ):
            results = runner.run_batch(
                seeds=[],
                run_dir=Path(directory),
                record_hdf5=False,
                render_videos=False,
            )
        self.assertEqual(results, [])
        self.assertIs(captured["evaluate_success"], False)

    def test_layout_frame_falls_back_to_gel_particle(self) -> None:
        def _pad(side: str, value: int) -> TactileFrame:
            return TactileFrame(
                side=side,
                gel_particle=np.full((240, 320, 3), value, dtype=np.uint8),
            )

        frame = Frame(
            images={
                "head": np.full((120, 160, 3), 30, dtype=np.uint8),
                "wrist": np.full((120, 160, 3), 60, dtype=np.uint8),
            },
            joint_pos=np.zeros(9, dtype=np.float32),
            joint_vel=np.zeros(9, dtype=np.float32),
            action=np.zeros(9, dtype=np.float32),
            state=np.zeros(8, dtype=np.float32),
            ee_pose=np.array([0.4, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            step=0,
            timestamp_us=0,
            tactile={"left": _pad("left", 110), "right": _pad("right", 220)},
        )
        rendered = _layout_frame(frame, ["head", "wrist"])
        self.assertEqual(rendered.shape, (270, 1140, 3))
        self.assertTrue(np.all(rendered[:135, 960:1140] == 110))
        self.assertTrue(np.all(rendered[135:270, 960:1140] == 220))

    def test_layout_images_portrait_and_landscape(self) -> None:
        images = {
            "head": np.full((120, 160, 3), 30, dtype=np.uint8),
            "wrist": np.full((120, 160, 3), 60, dtype=np.uint8),
        }
        portrait = layout_images(
            images,
            ["head", "wrist"],
            marker_left=np.full((700, 400, 3), 100, dtype=np.uint8),
            marker_right=np.full((700, 400, 3), 200, dtype=np.uint8),
        )
        self.assertEqual(portrait.shape, (270, 1140, 3))
        self.assertTrue(np.all(portrait[:56, 960:1140] == 0))
        self.assertTrue(np.all(portrait[214:, 960:1140] == 0))
        self.assertTrue(np.all(portrait[56:214, 960:1050] == 100))
        self.assertTrue(np.all(portrait[56:214, 1050:1140] == 200))

        landscape = layout_images(
            images,
            ["head", "wrist"],
            marker_left=np.full((240, 320, 3), 70, dtype=np.uint8),
            marker_right=np.full((240, 320, 3), 140, dtype=np.uint8),
        )
        self.assertEqual(landscape.shape, (270, 1140, 3))
        self.assertTrue(np.all(landscape[:135, 960:1140] == 70))
        self.assertTrue(np.all(landscape[135:270, 960:1140] == 140))


if __name__ == "__main__":
    unittest.main()

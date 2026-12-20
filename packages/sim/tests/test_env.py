"""Unit tests for reusable Python Env lifecycle and joint-space control."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np

from openvitac_sim import Env, StepLimitExceeded, steps_for_timeout
from openvitac_sim.env import FRACTURE_AFTERMATH_STEPS
from openvitac_spec import ToolGeometry
from openvitac_tactile.observation import ObjectObservation, TactileObservation
from openvitac_tasks import TASKS


@dataclass(frozen=True)
class _CartesianAction:
    ee_pos: tuple[float, float, float]
    ee_quat: tuple[float, float, float, float]
    gripper_qpos: float


class _FakeGripper:
    open_qpos = 0.039
    close_qpos = 0.0

    def __init__(self) -> None:
        self.targets: list[float] = []

    def set_target(self, qpos: float) -> None:
        self.targets.append(qpos)

    def joint_pos(self) -> float:
        return self.targets[-1] if self.targets else self.open_qpos


class _FakeArm:
    tool = ToolGeometry(
        ee_link="panda_hand",
        center_in_ee=(0.0, 0.0, 0.103),
        pad_normal_in_ee=(0.0, 1.0, 0.0),
        pad_extent=(0.03, 0.004, 0.02),
        pad_gap_closed=0.0,
        open_travel=0.039,
        finger_count=2,
        finger_q=(0.0, 0.039),
    )

    def __init__(self) -> None:
        self.gripper = _FakeGripper()
        self.joint_names = (
            *(f"panda_joint{i}" for i in range(1, 8)),
            "panda_finger_joint1",
            "panda_finger_joint2",
        )
        self.ee_targets: list[tuple[Any, Any]] = []
        self.joint_targets: list[np.ndarray] = []

    def ee_pose(self):
        return (0.4, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)

    def arm_joint_pos(self) -> np.ndarray:
        return np.zeros(7, dtype=np.float32)

    def set_ee_target(self, pos: Any, quat: Any) -> None:
        self.ee_targets.append((pos, quat))

    def set_joint_target(self, qpos: Any) -> None:
        arr = np.asarray(qpos, dtype=np.float32).reshape(-1)
        if len(arr) != 8:
            raise ValueError(f"expected 8-D joint target, got {arr.shape}")
        self.joint_targets.append(arr)


class _FakeEnvScene:
    def __init__(
        self,
        spec: Any,
        sim_cfg: Any,
        *,
        tactile_enabled: bool = True,
        optical_backend: str = "taxim",
        taxim_device: str = "cuda:0",
        seed: int = 0,
    ) -> None:
        self.spec = spec
        self.seed = seed
        self.arm = _FakeArm()
        self.closed = False
        self.steps = 0
        self.tactile: TactileObservation | None = None
        self.logger: Any = None
        self.cameras = {cam.prim_path: cam.role for cam in spec.cameras}

    def set_logger(self, logger: Any) -> None:
        self.logger = logger

    def reset(self, *, actor_poses: Any) -> None:
        pass

    def settle(self, steps: int, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            requested_steps=steps,
            executed_steps=steps,
            converged=None,
            max_pos_delta_m=None,
            max_rot_delta_rad=None,
        )

    def start_tactile(self, *, contact_object: str | None = None) -> None:
        pass

    def set_expert_params(self, params: Any) -> None:
        self._params = dict(params)

    def expert_param(self, name: str) -> Any:
        return self._params[name]

    def object_pose(self, _prim_path: str) -> Any:
        return (0.4, 0.0, 0.05), (0.0, 0.0, 0.0, 1.0)

    def object_strain(self, _prim_path: str) -> float:
        return 0.0

    def object_fractured(self, _prim_path: str) -> bool:
        return False

    def warmup(self, _steps: int) -> None:
        pass

    def step(self) -> None:
        self.steps += 1

    def read(self) -> Any:
        return SimpleNamespace(
            rgb={
                path: np.zeros((4, 6, 3), dtype=np.uint8)
                for path in self.cameras
            },
            joint_pos=np.zeros(9, dtype=np.float32),
            joint_vel=np.zeros(9, dtype=np.float32),
            action=np.zeros(9, dtype=np.float32),
            tactile=self.tactile,
            physics_step=self.steps,
        )

    def close(self) -> None:
        self.closed = True


class EnvUnitTests(unittest.TestCase):
    def test_importing_env_does_not_import_isaaclab(self) -> None:
        import openvitac_sim

        repo_pkg_root = os.path.dirname(os.path.dirname(openvitac_sim.__file__))
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{repo_pkg_root}:{existing}" if existing else repo_pkg_root
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, openvitac_sim; "
                "assert openvitac_sim.Env is not None; "
                "assert 'isaaclab' not in sys.modules",
            ],
            env=env,
            check=True,
        )

    def test_multi_seed_reset_action_dispatch_and_close(self) -> None:
        task = TASKS["weight_classification"]
        scenes: list[_FakeEnvScene] = []

        def fake_scene_factory(*args: Any, **kwargs: Any) -> _FakeEnvScene:
            sc = _FakeEnvScene(*args, **kwargs)
            scenes.append(sc)
            return sc

        fake_sim_cfg = cast(Any, SimpleNamespace(dt=1.0 / 120.0))
        with (
            mock.patch("openvitac_sim.env._seed_runtime", side_effect=lambda s: s),
            mock.patch("openvitac_sim.scene.Scene", side_effect=fake_scene_factory),
        ):
            with Env(task, fake_sim_cfg, max_steps=2) as env:
                obs0 = env.reset(seed=0)
                self.assertIn("head", obs0.images)
                self.assertEqual(obs0.state.shape, (8,))
                self.assertTrue(obs0.instruction)

                res_cart = env.step(
                    _CartesianAction((0.4, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0), 0.02)
                )
                self.assertEqual(res_cart.step, 1)
                self.assertFalse(res_cart.truncated)
                self.assertEqual(len(scenes[0].arm.ee_targets), 1)
                self.assertEqual(scenes[0].arm.gripper.targets, [0.02])

                res_joint = env.step(np.ones(8, dtype=np.float32) * 0.1)
                self.assertEqual(res_joint.step, 2)
                self.assertTrue(res_joint.truncated)
                self.assertEqual(len(scenes[0].arm.joint_targets), 1)

                with self.assertRaises(StepLimitExceeded):
                    env.step(np.zeros(8, dtype=np.float32))

                obs1 = env.reset(seed=1)
                self.assertTrue(scenes[0].closed)
                self.assertFalse(scenes[1].closed)
                self.assertEqual(obs1.physics_step, 0)
                for sc in scenes:
                    dyn = [a for a in sc.spec.actors if a.dynamic]
                    self.assertEqual(
                        [a.prim_path for a in dyn], ["/World/actors/block"]
                    )
                self.assertEqual(
                    [a.density for a in scenes[1].spec.actors if a.dynamic],
                    [float(env.randomization_metadata["block_density"])],
                )
                assert env.tactile_cfg is not None
                non_fixed = [o for o in env.tactile_cfg.objects if not o.fixed]
                self.assertEqual([o.name for o in non_fixed], ["block"])
                self.assertEqual(
                    non_fixed[0].density_kg_m3,
                    float(env.randomization_metadata["block_density"]),
                )
            self.assertTrue(scenes[1].closed)

    def test_steps_for_timeout_and_env_default(self) -> None:
        self.assertEqual(steps_for_timeout(20.0, 1.0 / 120.0), 2400)
        self.assertEqual(steps_for_timeout(25.0, 1.0 / 120.0), 3000)
        self.assertEqual(steps_for_timeout(20.0, 1.0 / 60.0), 1200)
        with self.assertRaises(ValueError):
            steps_for_timeout(0.0, 1.0 / 120.0)
        with self.assertRaises(ValueError):
            steps_for_timeout(20.0, 0.0)

        sim_120 = cast(Any, SimpleNamespace(dt=1.0 / 120.0))
        sim_60 = cast(Any, SimpleNamespace(dt=1.0 / 60.0))
        with (
            mock.patch("openvitac_sim.env._seed_runtime", side_effect=lambda s: s),
            mock.patch("openvitac_sim.scene.Scene", side_effect=_FakeEnvScene),
        ):
            with Env(TASKS["weight_classification"], sim_120) as env_wc:
                self.assertEqual(env_wc.max_steps, 2400)
            with Env(TASKS["roughness_guided_regrasp"], sim_120) as env_rr:
                self.assertEqual(env_rr.max_steps, 3000)
            with Env(TASKS["weight_classification"], sim_60) as env_wc60:
                self.assertEqual(env_wc60.max_steps, 1200)
            with Env(TASKS["roughness_guided_regrasp"], sim_60) as env_rr60:
                self.assertEqual(env_rr60.max_steps, 1500)

    def test_scene_close_stops_and_clears_sim_context(self) -> None:
        from openvitac_sim.scene import Scene

        events: list[str] = []

        class _FakeBridge:
            def close(self) -> None:
                events.append("bridge_close")

        class _FakeSim:
            def get_setting(self, _key: str) -> bool:
                return False

            def stop(self) -> None:
                events.append("sim_stop")

            def clear_instance(self) -> None:
                events.append("sim_clear")

        scene = Scene.__new__(Scene)
        scene._closed = False
        scene._tactile_bridge = cast(Any, _FakeBridge())
        scene._tactile_started = True
        scene._sim = cast(Any, _FakeSim())

        scene.close()
        scene.close()
        self.assertEqual(events, ["bridge_close", "sim_stop", "sim_clear"])

    def test_fracture_runs_aftermath_steps_then_terminates(self) -> None:
        task = TASKS["weight_classification"]
        scenes: list[_FakeEnvScene] = []

        def fake_scene_factory(*args: Any, **kwargs: Any) -> _FakeEnvScene:
            sc = _FakeEnvScene(*args, **kwargs)
            scenes.append(sc)
            return sc

        fake_sim_cfg = cast(Any, SimpleNamespace(dt=1.0 / 120.0))
        with (
            mock.patch("openvitac_sim.env._seed_runtime", side_effect=lambda s: s),
            mock.patch("openvitac_sim.scene.Scene", side_effect=fake_scene_factory),
            Env(task, fake_sim_cfg, max_steps=500) as env,
        ):
            env.reset(seed=0)
            scenes[0].tactile = TactileObservation(
                seq=1,
                finger_seq=1,
                physx_step=1,
                objects={
                    "chip": ObjectObservation(
                        name="chip",
                        pose_xyzw=np.zeros(7, dtype=np.float32),
                        valid=True,
                        strain=0.001,
                        fractured=True,
                        fracture_reason="squeeze",
                    )
                },
            )
            first = env.step(np.zeros(8, dtype=np.float32))
            self.assertFalse(first.success)
            self.assertFalse(first.terminated)
            self.assertEqual(first.info.get("fracture_reason"), "squeeze")
            for _ in range(FRACTURE_AFTERMATH_STEPS - 1):
                mid = env.step(np.zeros(8, dtype=np.float32))
                self.assertFalse(mid.success)
                self.assertFalse(mid.terminated)
            final = env.step(np.zeros(8, dtype=np.float32))
            self.assertFalse(final.success)
            self.assertTrue(final.terminated)
            self.assertFalse(final.truncated)


if __name__ == "__main__":
    unittest.main()

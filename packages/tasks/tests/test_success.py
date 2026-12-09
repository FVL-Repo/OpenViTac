"""Success generators: every registered task exposes one per-tick verdict."""

from __future__ import annotations

import inspect
import unittest
from typing import Any, cast

from openvitac_tasks import TASKS


class SuccessGeneratorTests(unittest.TestCase):
    def test_all_task_success_checks_are_generators(self) -> None:
        for name, task in TASKS.items():
            with self.subTest(task=name):
                self.assertTrue(inspect.isgeneratorfunction(task.success))

    def test_unimplemented_success_stubs_fail_on_first_read(self) -> None:
        for name in ("hardness_classification", "gear_assembly"):
            with (
                self.subTest(task=name),
                self.assertRaises(NotImplementedError),
            ):
                next(TASKS[name].success(cast(Any, object())))


class TaskContextGateTests(unittest.TestCase):
    def _make_ctx(
        self,
        *,
        closed_at_upper: bool,
        open_q: float,
        close_q: float,
        live_q: float,
        ee_pos: tuple[float, float, float],
    ) -> Any:
        from openvitac_spec import ToolGeometry
        from openvitac_tasks.context import TaskContext

        class _Gripper:
            def __init__(self) -> None:
                self.open_qpos = open_q
                self.close_qpos = close_q

            def joint_pos(self) -> float:
                return live_q

        class _Arm:
            def __init__(self) -> None:
                self.gripper = _Gripper()
                self.tool = ToolGeometry(
                    ee_link="panda_hand",
                    center_in_ee=(0.0, 0.0, 0.1),
                    pad_normal_in_ee=(0.0, -1.0, 0.0),
                    pad_extent=(0.02, 0.004, 0.02),
                    pad_gap_closed=0.001,
                    open_travel=0.04,
                    finger_count=2 if not closed_at_upper else 1,
                    finger_q=(0.0, 0.04) if not closed_at_upper else (0.0, 0.8203),
                    closed_at_upper=closed_at_upper,
                )

            def ee_pose(
                self,
            ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
                return ee_pos, (0.0, 0.0, 0.0, 1.0)

        class _World:
            def __init__(self) -> None:
                self.arm = _Arm()

        return TaskContext(
            world=cast(Any, _World()),
            task=TASKS["roughness_classification"],
            actors={},
        )

    def test_released_handles_lower_and_upper_closed_grippers(self) -> None:
        # Prismatic lower-closed (Panda)
        self.assertFalse(
            self._make_ctx(
                closed_at_upper=False,
                open_q=0.039,
                close_q=0.0,
                live_q=0.015,
                ee_pos=(0.0, 0.0, 0.3),
            ).released()
        )
        self.assertTrue(
            self._make_ctx(
                closed_at_upper=False,
                open_q=0.039,
                close_q=0.0,
                live_q=0.035,
                ee_pos=(0.0, 0.0, 0.3),
            ).released()
        )
        # Revolute upper-closed (Robotiq 2F-85: open=0.0, close=0.8203 rad)
        self.assertFalse(
            self._make_ctx(
                closed_at_upper=True,
                open_q=0.0,
                close_q=0.8203,
                live_q=0.8203,
                ee_pos=(0.0, 0.0, 0.3),
            ).released()
        )
        self.assertFalse(
            self._make_ctx(
                closed_at_upper=True,
                open_q=0.0,
                close_q=0.8203,
                live_q=0.40,
                ee_pos=(0.0, 0.0, 0.3),
            ).released()
        )
        self.assertTrue(
            self._make_ctx(
                closed_at_upper=True,
                open_q=0.0,
                close_q=0.8203,
                live_q=0.05,
                ee_pos=(0.0, 0.0, 0.3),
            ).released()
        )

    def test_retracted_above_checks_vertical_clearance_only(self) -> None:
        # Lateral (x, y) offset should still pass if z >= z_min - tol
        self.assertTrue(
            self._make_ctx(
                closed_at_upper=False,
                open_q=0.039,
                close_q=0.0,
                live_q=0.039,
                ee_pos=(0.9, -0.5, 0.30),
            ).retracted_above(0.30)
        )
        self.assertTrue(
            self._make_ctx(
                closed_at_upper=False,
                open_q=0.039,
                close_q=0.0,
                live_q=0.039,
                ee_pos=(0.9, -0.5, 0.295),
            ).retracted_above((0.4, 0.1, 0.30))
        )
        self.assertFalse(
            self._make_ctx(
                closed_at_upper=False,
                open_q=0.039,
                close_q=0.0,
                live_q=0.039,
                ee_pos=(0.4, 0.1, 0.28),
            ).retracted_above(0.30)
        )


class TaskHardwareDefaultsTests(unittest.TestCase):
    def test_defaults_and_opt_out(self) -> None:
        from pathlib import Path

        from pxr import Usd

        from openvitac_spec import (
            FRANKA_PANDA_GSMINI,
            FRANKA_ROBOTIQ_XENSE,
            Actor,
            CameraSpec,
        )
        from openvitac_tasks import Task

        rc = TASKS["roughness_classification"]
        self.assertEqual(rc.embodiment, FRANKA_PANDA_GSMINI)
        self.assertEqual(len(rc.sensors), 2)
        self.assertEqual([s.sensor.kind for s in rc.sensors], ["gsmini", "gsmini"])
        self.assertIn("wrist", [c.role for c in rc.cameras])

        # Explicit empty sensors stays empty
        no_sensor = Task(
            name="plain",
            cameras=(CameraSpec("/World/Camera", "head", 32, 24),),
            actors=(
                Actor(
                    "plate.usda",
                    "/World/plate",
                    authority="physx",
                    dynamic=False,
                ),
            ),
            instruction="test",
            expert=rc.expert,
            success=rc.success,
            sensors=(),
        )
        self.assertEqual(no_sensor.sensors, ())
        self.assertEqual([c.role for c in no_sensor.cameras], ["head", "wrist"])

        # Switching embodiment and sensor kind
        neote_rc = rc.with_embodiment(FRANKA_PANDA_GSMINI, sensor_kind="neote")
        self.assertEqual(
            [s.sensor.kind for s in neote_rc.sensors], ["neote", "neote"]
        )
        robotiq_rc = rc.with_embodiment(FRANKA_ROBOTIQ_XENSE)
        self.assertEqual(robotiq_rc.embodiment, FRANKA_ROBOTIQ_XENSE)
        self.assertEqual(
            [s.sensor.kind for s in robotiq_rc.sensors], ["xense_ws", "xense_ws"]
        )

        # GearAssembly sensors resolve to real prims inside franka_robotiq_xense.usda
        ga = TASKS["gear_assembly"]
        self.assertEqual(ga.embodiment, FRANKA_ROBOTIQ_XENSE)
        self.assertEqual(
            [s.sensor.kind for s in ga.sensors], ["xense_ws", "xense_ws"]
        )
        usd_path = (
            Path(__file__).resolve().parents[3]
            / "assets/embodiment/franka_robotiq_xense.usda"
        )
        stage = Usd.Stage.Open(str(usd_path))
        root_path = str(stage.GetDefaultPrim().GetPath())
        for binding in ga.sensors:
            for p in (binding.case_prim_path, binding.gelpad_prim_path):
                rel = p.removeprefix("/World/Robot")
                self.assertTrue(
                    stage.GetPrimAtPath(f"{root_path}{rel}").IsValid(),
                    f"missing prim {root_path}{rel} in franka_robotiq_xense.usda",
                )

    def test_task_timeout_s_defaults_and_validation(self) -> None:
        from openvitac_spec import CameraSpec
        from openvitac_tasks import Task

        self.assertEqual(TASKS["weight_classification"].timeout_s, 20.0)
        self.assertEqual(TASKS["roughness_guided_regrasp"].timeout_s, 25.0)
        self.assertEqual(TASKS["pull_drawer"].timeout_s, 25.0)
        with self.assertRaisesRegex(ValueError, "timeout_s"):
            Task(
                name="bad_timeout",
                cameras=(CameraSpec("/World/Camera", "head", 32, 24),),
                actors=TASKS["weight_classification"].actors,
                instruction="test",
                expert=TASKS["weight_classification"].expert,
                success=TASKS["weight_classification"].success,
                sensors=(),
                timeout_s=0.0,
            )


if __name__ == "__main__":
    unittest.main()

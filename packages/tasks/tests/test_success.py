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


if __name__ == "__main__":
    unittest.main()

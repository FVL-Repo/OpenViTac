"""Grasp-chip randomization, strain-regulated expert, and fracture unit tests."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, cast

from _fake_world import FakeWorld, Pose3D, QuatXYZW, drive_policy

from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    FRANKA_PANDA_XENSE,
    FRANKA_ROBOTIQ_XENSE,
    EmbodimentSpec,
    ToolGeometry,
    read_tool_geometry,
)
from openvitac_tasks import TASKS, GraspChip, context_for
from openvitac_tasks.motion import tool_center
from openvitac_tasks.tasks.grasp_chip import (
    _CHIP,
    _CHIP_NOMINAL_POS,
    _FRACTURE_STRAIN,
    _GRASP_DZ,
    _LANDED_TICKS,
    _MIN_GAP_M,
    _TARGET_GRIP_STRAIN,
    _TRAY,
    _TRAY_FLOOR_OFFSET_M,
)

_ASSETS = Path(__file__).resolve().parents[3] / "assets"


def _tool_for(embodiment: EmbodimentSpec) -> ToolGeometry:
    return read_tool_geometry(
        _ASSETS / embodiment.asset.usd, ee_link=embodiment.arm.ee_link
    )


def _make_world(embodiment: EmbodimentSpec, *, seed: int = 0) -> FakeWorld:
    task = (
        GraspChip
        if embodiment is FRANKA_PANDA_GSMINI
        else GraspChip.with_embodiment(embodiment)
    )
    tool = _tool_for(embodiment)
    rand = task.setup(seed)
    chip_init = rand.actor_poses[_CHIP.prim_path]
    tray_init = rand.actor_poses[_TRAY.prim_path]

    def on_gripper(world: FakeWorld, qpos: float, _prev: float) -> None:
        gap = tool.pad_gap(qpos)
        chip_pos = world.poses[_CHIP.prim_path][0]
        tc_x, tc_y, tc_z = tool_center(world.ee, world.quat, tool)
        near_chip = (
            abs(tc_x - chip_pos[0]) < 0.015
            and abs(tc_y - chip_pos[1]) < 0.015
            and abs((tc_z - _GRASP_DZ) - chip_pos[2]) < 0.015
        )
        if near_chip and gap <= 0.0635:
            world.strains[_CHIP.prim_path] = _TARGET_GRIP_STRAIN
            if not world.holding:
                world.holding = True
                world.extra["held_gap"] = gap
        else:
            world.strains[_CHIP.prim_path] = 0.0
            if gap > 0.066:
                world.holding = False

    def on_move(world: FakeWorld, pos: Pose3D, quat: QuatXYZW) -> None:
        if not world.holding:
            return
        tc_x, tc_y, tc_z = tool_center(pos, quat, tool)
        world.poses[_CHIP.prim_path] = (
            (tc_x, tc_y, tc_z - _GRASP_DZ),
            world.poses[_CHIP.prim_path][1],
        )

    return FakeWorld(
        poses={
            _CHIP.prim_path: (chip_init.position, chip_init.quaternion_xyzw),
            _TRAY.prim_path: (tray_init.position, tray_init.quaternion_xyzw),
        },
        params=rand.expert_context(),
        tool=tool,
        open_qpos=embodiment.gripper.open_value,
        close_qpos=embodiment.gripper.close_value,
        init_qpos=embodiment.gripper.open_value,
        ee_pos=(0.38, -0.05, 0.30),
        ee_quat=(1.0, 0.0, 0.0, 0.0),
        on_gripper=on_gripper,
        on_move=on_move,
    )


class GraspChipTests(unittest.TestCase):
    def test_registered_and_builds_across_all_four_configs(self) -> None:
        self.assertIn("grasp_chip", TASKS)
        self.assertIs(TASKS["grasp_chip"], GraspChip)
        self.assertFalse(
            any("finger" in k for k in (GraspChip.joint_pos or {}))
        )

        configs = (
            GraspChip,
            GraspChip.with_embodiment(FRANKA_PANDA_GSMINI, sensor_kind="neote"),
            GraspChip.with_embodiment(FRANKA_PANDA_XENSE),
            GraspChip.with_embodiment(FRANKA_ROBOTIQ_XENSE),
        )
        for task in configs:
            with self.subTest(
                embodiment=task.embodiment.name,
                sensor=task.sensors[0].sensor.kind,
            ):
                spec = task.scene_spec()
                self.assertIn("head", {c.role for c in spec.cameras})
                self.assertIn("wrist", {c.role for c in spec.cameras})
                self.assertEqual(
                    len([a for a in spec.actors if a.contact_object]), 1
                )

    def test_rollout_succeeds_across_all_three_embodiments(self) -> None:
        for embodiment in (
            FRANKA_PANDA_GSMINI,
            FRANKA_PANDA_XENSE,
            FRANKA_ROBOTIQ_XENSE,
        ):
            with self.subTest(embodiment=embodiment.name):
                task = (
                    GraspChip
                    if embodiment is FRANKA_PANDA_GSMINI
                    else GraspChip.with_embodiment(embodiment)
                )
                world = _make_world(embodiment, seed=0)
                policy = task.expert(task)
                verdicts = task.success(cast(Any, context_for(world, task)))
                final_verdict = False
                for _ in range(2000):
                    action = policy.step(cast(Any, world))
                    if action is None:
                        break
                    world.apply(action)
                    final_verdict = next(verdicts)
                self.assertTrue(final_verdict)
                held_gap = float(world.extra["held_gap"])
                self.assertGreater(held_gap, _MIN_GAP_M)
                self.assertLess(world.strains[_CHIP.prim_path], _FRACTURE_STRAIN)

    def test_rollout_via_shared_driver(self) -> None:
        world = _make_world(FRANKA_PANDA_GSMINI, seed=3)
        drive_policy(GraspChip, cast(Any, world))
        tray_pos = world.poses[_TRAY.prim_path][0]
        chip_pos = world.poses[_CHIP.prim_path][0]
        self.assertAlmostEqual(chip_pos[0], tray_pos[0], places=3)
        self.assertAlmostEqual(chip_pos[1], tray_pos[1], places=3)

    def test_success_requires_five_landed_ticks_and_latches_fracture_fail(
        self,
    ) -> None:
        tray_pos = (0.55, 0.15, 0.010)
        landed_chip_pos = (tray_pos[0], tray_pos[1], tray_pos[2] + _TRAY_FLOOR_OFFSET_M)
        world = FakeWorld(
            poses={
                _CHIP.prim_path: (landed_chip_pos, (0.0, 0.0, 0.0, 1.0)),
                _TRAY.prim_path: (tray_pos, (0.0, 0.0, 0.0, 1.0)),
            },
            tool=_tool_for(FRANKA_PANDA_GSMINI),
            open_qpos=FRANKA_PANDA_GSMINI.gripper.open_value,
            close_qpos=FRANKA_PANDA_GSMINI.gripper.close_value,
            init_qpos=FRANKA_PANDA_GSMINI.gripper.open_value,
            ee_pos=(tray_pos[0], tray_pos[1], tray_pos[2] + 0.18),
            ee_quat=(1.0, 0.0, 0.0, 0.0),
        )
        verdicts = GraspChip.success(cast(Any, context_for(world, GraspChip)))
        for _ in range(_LANDED_TICKS - 1):
            self.assertFalse(next(verdicts))
        self.assertTrue(next(verdicts))

        world.fractured_actors.add(_CHIP.prim_path)
        self.assertFalse(next(verdicts))
        # Stays False permanently even if fracture flag cleared later.
        world.fractured_actors.clear()
        self.assertFalse(next(verdicts))

    def test_randomizer_bounds(self) -> None:
        for seed in range(20):
            rand = GraspChip.setup(seed)
            chip_p = rand.actor_poses[_CHIP.prim_path].position
            self.assertLessEqual(abs(chip_p[0] - _CHIP_NOMINAL_POS[0]), 0.030 + 1e-9)
            self.assertLessEqual(abs(chip_p[1] - _CHIP_NOMINAL_POS[1]), 0.030 + 1e-9)


if __name__ == "__main__":
    unittest.main()

"""Gear-assembly randomization/expert/success tests without Isaac."""

from __future__ import annotations

import math
import unittest
from pathlib import Path
from typing import Any, cast

from _fake_world import FakeWorld, Pose3D, QuatXYZW, drive_policy

from openvitac_spec import (
    FRANKA_ROBOTIQ_XENSE,
    ToolGeometry,
    read_tool_geometry,
)
from openvitac_tasks import Action, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import Command, MoveToolTo
from openvitac_tasks.tasks.gear_assembly import (
    _BLUE_GEAR,
    _GRASP_HEIGHT,
    _GRASP_OVERTRAVEL,
    _PICK_XY_NOISE,
    _RED_GEAR,
    _RED_GEAR_ASSEMBLY_POS,
    _RED_GEAR_PICK_POS,
    _TURN_RAD,
    GearAssembly,
    _GearPolicy,
    _TurnTool,
    _world_z_turn,
)

_ROBOTIQ_ASSET = (
    Path(__file__).resolve().parents[3]
    / "assets/embodiment/franka_robotiq_xense.usda"
)
_TOOL: ToolGeometry = read_tool_geometry(
    _ROBOTIQ_ASSET, ee_link=FRANKA_ROBOTIQ_XENSE.arm.ee_link
)
_CLOSE_Q = pad_close_q(
    _TOOL, cast(float, _RED_GEAR.span_m), overtravel=_GRASP_OVERTRAVEL
)
_OPEN_Q = FRANKA_ROBOTIQ_XENSE.gripper.open_value


def _quat_yaw(quat: QuatXYZW) -> float:
    return math.atan2(
        2.0 * (quat[0] * quat[1] + quat[2] * quat[3]),
        1.0 - 2.0 * (quat[1] * quat[1] + quat[2] * quat[2]),
    )


def _make_world(seed: int = 0) -> FakeWorld:
    randomization = GearAssembly.setup(seed)
    red_init = randomization.actor_poses[_RED_GEAR.prim_path]

    def on_gripper(world: FakeWorld, qpos: float, prev: float) -> None:
        if abs(qpos - _OPEN_Q) < 1e-12:
            if abs(prev - _OPEN_Q) > 1e-12:
                world.events.append(("open", 1))
                world.holding = False
        elif abs(qpos - _CLOSE_Q) < 1e-12 and abs(prev - qpos) > 1e-12:
            world.events.append(("close", qpos))
            world.holding = True
            world.extra["grasp_hand_quat"] = world.quat

    def on_move(world: FakeWorld, pos: Pose3D, quat: QuatXYZW) -> None:
        if not world.holding:
            return
        grasp_quat = cast(
            QuatXYZW, world.extra.get("grasp_hand_quat", (1.0, 0.0, 0.0, 0.0))
        )
        pad_x, pad_y, pad_z = tool_center(pos, quat, _TOOL)
        yaw_delta = _quat_yaw(quat) - _quat_yaw(grasp_quat)
        red_q = (0.0, 0.0, math.sin(0.5 * yaw_delta), math.cos(0.5 * yaw_delta))
        world.poses[_RED_GEAR.prim_path] = (
            (pad_x, pad_y, pad_z - _GRASP_HEIGHT),
            red_q,
        )
        if (
            math.hypot(
                pad_x - _RED_GEAR_ASSEMBLY_POS[0],
                pad_y - _RED_GEAR_ASSEMBLY_POS[1],
            )
            < 0.015
            and abs(pad_z - _GRASP_HEIGHT - _RED_GEAR_ASSEMBLY_POS[2]) < 0.01
        ):
            blue_q = (
                0.0,
                0.0,
                math.sin(-0.5 * yaw_delta),
                math.cos(-0.5 * yaw_delta),
            )
            world.poses[_BLUE_GEAR.prim_path] = (
                world.poses[_BLUE_GEAR.prim_path][0],
                blue_q,
            )

    return FakeWorld(
        poses={
            _RED_GEAR.prim_path: (red_init.position, red_init.quaternion_xyzw),
            _BLUE_GEAR.prim_path: (_BLUE_GEAR.pos, _BLUE_GEAR.rot),
        },
        params={k: str(v) for k, v in randomization.metadata.items()},
        tool=_TOOL,
        open_qpos=_OPEN_Q,
        close_qpos=FRANKA_ROBOTIQ_XENSE.gripper.close_value,
        init_qpos=_OPEN_Q,
        ee_pos=(0.45, 0.0, 0.35),
        ee_quat=(1.0, 0.0, 0.0, 0.0),
        on_gripper=on_gripper,
        on_move=on_move,
    )


class GearAssemblyTests(unittest.TestCase):
    def test_randomizer_jitters_red_gear_within_bounds(self) -> None:
        r0a = GearAssembly.setup(0)
        r0b = GearAssembly.setup(0)
        self.assertEqual(r0a.actor_poses, r0b.actor_poses)
        self.assertEqual(r0a.contact_object, _RED_GEAR.prim_path)

        seen_positions = set()
        for seed in range(5):
            rand = GearAssembly.setup(seed)
            pos = rand.actor_poses[_RED_GEAR.prim_path].position
            seen_positions.add(pos)
            self.assertLessEqual(
                abs(pos[0] - _RED_GEAR_PICK_POS[0]), _PICK_XY_NOISE
            )
            self.assertLessEqual(
                abs(pos[1] - _RED_GEAR_PICK_POS[1]), _PICK_XY_NOISE
            )
            self.assertEqual(pos[2], _RED_GEAR_PICK_POS[2])
        self.assertGreater(len(seen_positions), 1)

    def test_grasp_clears_gear_teeth_and_aligns_robotiq(self) -> None:
        pad_bottom = _GRASP_HEIGHT - 0.5 * _TOOL.pad_extent[2]
        self.assertGreater(pad_bottom, 0.010)
        self.assertAlmostEqual(_TOOL.pad_gap(_CLOSE_Q), 0.028, places=6)
        self.assertEqual(_RED_GEAR_PICK_POS[2], 0.004)
        self.assertEqual(_RED_GEAR.authority, "uipc")
        self.assertEqual(_BLUE_GEAR.authority, "uipc")
        self.assertEqual(_RED_GEAR.tactile_mesh, "gear_assembly/gear_tet.npz")
        self.assertEqual(_BLUE_GEAR.tactile_mesh, "gear_assembly/gear_tet.npz")

    def test_turn_tool_rotates_around_world_z_with_fixed_tool_center(self) -> None:
        world = _make_world(0)
        ctx = context_for(cast(Any, world), GearAssembly)
        target = (_RED_GEAR_ASSEMBLY_POS[0], _RED_GEAR_ASSEMBLY_POS[1], 0.036)
        start_quat = (1.0, 0.0, 0.0, 0.0)
        turn = _TurnTool(target, start_quat, _TURN_RAD, ticks=10, settle_ticks=4)
        cmd = GearAssembly.expert(GearAssembly).step(cast(Any, world))
        assert cmd is not None

        cur_cmd = Command(cmd.ee_pos, cmd.ee_quat, _CLOSE_Q)
        actions: list[Action] = []
        while True:
            act = turn.step(ctx, cur_cmd)
            if act is None:
                break
            actions.append(act)
            cur_cmd = Command(act.ee_pos, act.ee_quat, act.gripper_qpos)
        self.assertEqual(len(actions), 14)
        for act in actions:
            center = tool_center(act.ee_pos, act.ee_quat, _TOOL)
            for got, want in zip(center, target, strict=True):
                self.assertAlmostEqual(got, want, places=10)
            self.assertEqual(act.gripper_qpos, _CLOSE_Q)
        want_end = _world_z_turn(start_quat, _TURN_RAD)
        for got, want in zip(actions[-1].ee_quat, want_end, strict=True):
            self.assertAlmostEqual(got, want, places=10)

    def test_success_predicate_checks_opposite_rotation_and_seating(self) -> None:
        world = _make_world(0)
        verdicts = GearAssembly.success(context_for(cast(Any, world), GearAssembly))
        self.assertFalse(next(verdicts))

        q_pos = (
            0.0,
            0.0,
            math.sin(math.radians(35) / 2),
            math.cos(math.radians(35) / 2),
        )
        q_neg = (
            0.0,
            0.0,
            math.sin(math.radians(-35) / 2),
            math.cos(math.radians(-35) / 2),
        )

        world.poses[_RED_GEAR.prim_path] = (_RED_GEAR_ASSEMBLY_POS, q_pos)
        world.poses[_BLUE_GEAR.prim_path] = (_BLUE_GEAR.pos, q_pos)
        self.assertFalse(next(verdicts))

        world.poses[_BLUE_GEAR.prim_path] = (_BLUE_GEAR.pos, q_neg)
        self.assertTrue(next(verdicts))

        world.poses[_RED_GEAR.prim_path] = (
            (
                _RED_GEAR_ASSEMBLY_POS[0] + 0.02,
                _RED_GEAR_ASSEMBLY_POS[1],
                _RED_GEAR_ASSEMBLY_POS[2],
            ),
            q_pos,
        )
        self.assertFalse(next(verdicts))

    def test_expert_picks_inserts_turns_and_releases(self) -> None:
        world = _make_world(0)
        policy, phases, _ = drive_policy(GearAssembly, world)
        assert isinstance(policy, _GearPolicy)
        self.assertIn("CloseTo", phases)
        self.assertIn("_TurnTool", phases)
        self.assertIn("OpenGripper", phases)
        self.assertLess(phases.index("CloseTo"), phases.index("_TurnTool"))
        self.assertLess(phases.index("_TurnTool"), phases.index("OpenGripper"))
        assert policy.steps is not None
        self.assertIsInstance(tuple(policy.steps)[-1], MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps))
        self.assertFalse(world.holding)
        red_pos = world.poses[_RED_GEAR.prim_path][0]
        self.assertLess(
            math.hypot(
                red_pos[0] - _RED_GEAR_ASSEMBLY_POS[0],
                red_pos[1] - _RED_GEAR_ASSEMBLY_POS[1],
            ),
            1e-4,
        )


if __name__ == "__main__":
    unittest.main()

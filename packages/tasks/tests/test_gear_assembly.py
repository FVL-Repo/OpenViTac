"""Gear-assembly randomization/expert/success tests without Isaac."""

from __future__ import annotations

import logging
import math
import unittest
from pathlib import Path
from typing import Any, cast

from openvitac_spec import (
    FRANKA_ROBOTIQ_XENSE,
    GripperCapability,
    ToolGeometry,
    read_tool_geometry,
)
from openvitac_tasks import Action, TaskContext, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import MoveToolTo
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


class _Gripper:
    open_qpos = FRANKA_ROBOTIQ_XENSE.gripper.open_value
    close_qpos = FRANKA_ROBOTIQ_XENSE.gripper.close_value

    @property
    def capabilities(self) -> frozenset[GripperCapability]:
        return FRANKA_ROBOTIQ_XENSE.gripper.capabilities

    def __init__(self, world: _World) -> None:
        self._world = world
        self._qpos = self.open_qpos

    def set_target(self, qpos: float) -> None:
        world = self._world
        if abs(qpos - self.open_qpos) < 1e-12:
            if abs(self._qpos - self.open_qpos) > 1e-12:
                world.events.append(("open", 1))
                world.holding = False
        elif abs(qpos - _CLOSE_Q) < 1e-12 and abs(self._qpos - qpos) > 1e-12:
            world.events.append(("close", qpos))
            world.holding = True
        self._qpos = qpos

    def joint_pos(self) -> float:
        return self._qpos


class _Arm:
    def joint_pos(self) -> Any:
        return None

    def gripper_contact(self, *, force_threshold: float = 1.0) -> tuple[bool, bool]:
        return (False, False)

    def __init__(self, world: _World) -> None:
        self._world = world

    @property
    def gripper(self) -> _Gripper:
        return self._world._gripper

    @property
    def tool(self) -> ToolGeometry:
        return _TOOL

    def ee_pose(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        return self._world.ee, self._world.quat

    def set_ee_target(
        self,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> None:
        world = self._world
        world.ee = pos
        world.quat = quat
        world.events.append(("move", pos, quat))
        if world.holding:
            pad_x, pad_y, pad_z = tool_center(pos, quat, _TOOL)
            yaw_delta = math.atan2(
                2.0 * (quat[0] * quat[1] + quat[2] * quat[3]),
                1.0 - 2.0 * (quat[1] * quat[1] + quat[2] * quat[2]),
            ) - math.atan2(
                2.0
                * (
                    world.grasp_hand_quat[0] * world.grasp_hand_quat[1]
                    + world.grasp_hand_quat[2] * world.grasp_hand_quat[3]
                ),
                1.0
                - 2.0
                * (
                    world.grasp_hand_quat[1] * world.grasp_hand_quat[1]
                    + world.grasp_hand_quat[2] * world.grasp_hand_quat[2]
                ),
            )
            red_q = (0.0, 0.0, math.sin(0.5 * yaw_delta), math.cos(0.5 * yaw_delta))
            world.red_pose = ((pad_x, pad_y, pad_z - _GRASP_HEIGHT), red_q)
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
                world.blue_pose = (world.blue_pose[0], blue_q)


class _World:
    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    def __init__(self, seed: int = 0) -> None:
        randomization = GearAssembly.setup(seed)
        red_init = randomization.actor_poses[_RED_GEAR.prim_path]
        self.red_pose = (red_init.position, red_init.quaternion_xyzw)
        self.blue_pose = (_BLUE_GEAR.pos, _BLUE_GEAR.rot)
        self.params = {k: str(v) for k, v in randomization.metadata.items()}
        self.ee = (0.45, 0.0, 0.35)
        self.quat = (1.0, 0.0, 0.0, 0.0)
        self.grasp_hand_quat = (1.0, 0.0, 0.0, 0.0)
        self.holding = False
        self.steps = 0
        self.events: list[tuple[Any, ...]] = []
        self._gripper = _Gripper(self)
        self._arm = _Arm(self)

    def apply(self, action: Action) -> None:
        was_holding = self.holding
        self.arm.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)
        if not was_holding and self.holding:
            self.grasp_hand_quat = action.ee_quat
        self.steps += 1

    @property
    def arm(self) -> _Arm:
        return self._arm

    def expert_param(self, name: str) -> str:
        return self.params[name]

    def object_pose(
        self, prim_name: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        leaf = prim_name.rsplit("/", 1)[-1]
        if leaf == "red_gear":
            return self.red_pose
        if leaf == "blue_gear":
            return self.blue_pose
        raise KeyError(prim_name)


def _policy() -> _GearPolicy:
    policy = GearAssembly.expert(GearAssembly)
    assert isinstance(policy, _GearPolicy)
    return policy


def _ctx(world: _World) -> TaskContext:
    return context_for(cast(Any, world), GearAssembly)


def _run(world: _World) -> tuple[_GearPolicy, list[str]]:
    policy = _policy()
    phases: list[str] = []
    verdicts = GearAssembly.success(_ctx(world))
    while True:
        action = policy.step(world)
        if action is None:
            return policy, phases
        assert policy.steps is not None
        current = policy.steps.current
        assert current is not None
        phases.append(type(current).__name__)
        world.apply(action)
        next(verdicts)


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
            self.assertLessEqual(abs(pos[0] - _RED_GEAR_PICK_POS[0]), _PICK_XY_NOISE)
            self.assertLessEqual(abs(pos[1] - _RED_GEAR_PICK_POS[1]), _PICK_XY_NOISE)
            self.assertEqual(pos[2], _RED_GEAR_PICK_POS[2])
        self.assertGreater(len(seen_positions), 1)

    def test_grasp_clears_gear_teeth_and_aligns_robotiq(self) -> None:
        # Teeth disk top is at 10 mm; pad lower edge must clear 10 mm.
        pad_bottom = _GRASP_HEIGHT - 0.5 * _TOOL.pad_extent[2]
        self.assertGreater(pad_bottom, 0.010)
        self.assertAlmostEqual(_TOOL.pad_gap(_CLOSE_Q), 0.028, places=6)
        self.assertEqual(_RED_GEAR_PICK_POS[2], 0.004)
        self.assertEqual(_RED_GEAR.authority, "uipc")
        self.assertEqual(_BLUE_GEAR.authority, "uipc")
        self.assertEqual(_RED_GEAR.tactile_mesh, "gear_assembly/gear_tet.npz")
        self.assertEqual(_BLUE_GEAR.tactile_mesh, "gear_assembly/gear_tet.npz")

    def test_turn_tool_rotates_around_world_z_with_fixed_tool_center(self) -> None:
        world = _World(0)
        ctx = _ctx(world)
        target = (_RED_GEAR_ASSEMBLY_POS[0], _RED_GEAR_ASSEMBLY_POS[1], 0.036)
        start_quat = (1.0, 0.0, 0.0, 0.0)
        turn = _TurnTool(target, start_quat, _TURN_RAD, ticks=10, settle_ticks=4)
        cmd = GearAssembly.expert(GearAssembly).step(world)
        assert cmd is not None
        from openvitac_tasks.steps import Command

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
        world = _World(0)
        verdicts = GearAssembly.success(_ctx(world))
        # First tick captures baselines -> False
        self.assertFalse(next(verdicts))

        world.red_pose = (_RED_GEAR_ASSEMBLY_POS, (0.0, 0.0, 0.0, 1.0))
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

        # Same direction -> False
        world.red_pose = (_RED_GEAR_ASSEMBLY_POS, q_pos)
        world.blue_pose = (_BLUE_GEAR.pos, q_pos)
        self.assertFalse(next(verdicts))

        # Opposite >= 30 deg, seated -> True
        world.blue_pose = (_BLUE_GEAR.pos, q_neg)
        self.assertTrue(next(verdicts))

        # Displaced red gear -> False
        world.red_pose = (
            (
                _RED_GEAR_ASSEMBLY_POS[0] + 0.02,
                _RED_GEAR_ASSEMBLY_POS[1],
                _RED_GEAR_ASSEMBLY_POS[2],
            ),
            q_pos,
        )
        self.assertFalse(next(verdicts))

    def test_expert_picks_inserts_turns_and_releases(self) -> None:
        world = _World(0)
        policy, phases = _run(world)
        self.assertIn("CloseTo", phases)
        self.assertIn("_TurnTool", phases)
        self.assertIn("OpenGripper", phases)
        self.assertLess(phases.index("CloseTo"), phases.index("_TurnTool"))
        self.assertLess(phases.index("_TurnTool"), phases.index("OpenGripper"))
        assert policy.steps is not None
        self.assertIsInstance(tuple(policy.steps)[-1], MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps))
        self.assertFalse(world.holding)
        self.assertLess(
            math.hypot(
                world.red_pose[0][0] - _RED_GEAR_ASSEMBLY_POS[0],
                world.red_pose[0][1] - _RED_GEAR_ASSEMBLY_POS[1],
            ),
            1e-4,
        )


if __name__ == "__main__":
    unittest.main()

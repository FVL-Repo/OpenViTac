"""Roughness-regrasp expert/success tests without Isaac."""

from __future__ import annotations

import logging
import unittest
from typing import Any, cast

from _tool import gsmini_tool

from openvitac_spec import GripperCapability
from openvitac_tasks import Action, TaskContext, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import MoveToolTo
from openvitac_tasks.tasks.roughness_guided_regrasp import (
    _APPROACH_CLEARANCE,
    _GRASP_HEIGHT,
    _ROUGH_BLOCK,
    _SMOOTH_BLOCK,
    _SUCCESS_Z_TOLERANCE,
    _TARGET_BLOCK_Z,
    _YELLOW_PLATE,
    RoughnessGuidedRegrasp,
    _RegraspPolicy,
)

_TOOL = gsmini_tool()
_CLOSE_Q_BY_BLOCK = {
    actor.id: pad_close_q(_TOOL, cast(float, actor.span_m))
    for actor in (_SMOOTH_BLOCK, _ROUGH_BLOCK)
}

_LEFT = (0.40, 0.12, 0.004)
_RIGHT = (0.40, -0.12, 0.004)
_PARK_RIGHT = (0.30, -0.30, 0.004)
_YELLOW = (0.48, -0.08, 0.002)
_BLUE = (0.48, 0.08, 0.002)


class _Gripper:
    open_qpos = 0.04
    close_qpos = 0.0

    @property
    def capabilities(self) -> frozenset[GripperCapability]:
        return frozenset({"binary_close"})

    def __init__(self, world: _World) -> None:
        self._world = world
        self._qpos = 0.02

    def set_target(self, qpos: float) -> None:
        world = self._world
        # The task commands the width-derived close q, not the hardware limit.
        if qpos == self.open_qpos:
            if self._qpos != self.open_qpos:
                world.events.append(("open", 1))
                world.holding = None
        elif qpos in _CLOSE_Q_BY_BLOCK.values() and qpos != self._qpos:
            world.events.append(("close", qpos))
            world.holding = world.nearest_block()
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
    def tool(self) -> Any:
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
        world.events.append(("move", pos))
        if world.holding is not None:
            # The pad midpoint holds the block at the grasp height.
            pad_x, pad_y, pad_z = tool_center(pos, quat, _TOOL)
            world.blocks[world.holding] = (pad_x, pad_y, pad_z - _GRASP_HEIGHT)


class _World:

    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    def __init__(self, params: dict[str, str]) -> None:
        self.params = params
        rough_side = params["rough_block_side"]
        smooth_side = params["smooth_block_side"]
        self.blocks = {
            "smooth": _LEFT if smooth_side == "left" else _RIGHT,
            "rough": _LEFT if rough_side == "left" else _RIGHT,
        }
        self.ee = (0.40, 0.0, 0.30)
        self.quat = (0.0, 0.0, 0.0, 1.0)
        self.holding: str | None = None
        self.steps = 0
        self.events: list[tuple[object, ...]] = []
        self._gripper = _Gripper(self)
        self._arm = _Arm(self)

    def apply(self, action: Action) -> None:
        self.arm.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)
        self.steps += 1

    @property
    def arm(self) -> _Arm:
        return self._arm

    def expert_param(self, name: str) -> str:
        return self.params[name]

    def object_pose(
        self, prim_name: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        # An Actor handle always sends the full prim path; the leaf form stays
        # accepted because sim.Scene accepts it too.
        leaf = prim_name.rsplit("/", 1)[-1]
        if leaf == "smooth_block":
            return self.blocks["smooth"], (0.0, 0.0, 0.0, 1.0)
        if leaf == "rough_block":
            return self.blocks["rough"], (0.0, 0.0, 0.0, 1.0)
        if leaf == "yellow_plate":
            return _YELLOW, (0.0, 0.0, 0.0, 1.0)
        if leaf == "blue_plate":
            return _BLUE, (0.0, 0.0, 0.0, 1.0)
        raise KeyError(prim_name)

    def nearest_block(self) -> str:
        return min(
            self.blocks,
            key=lambda name: (self.blocks[name][0] - self.ee[0]) ** 2
            + (self.blocks[name][1] - self.ee[1]) ** 2,
        )


def _world(seed: int) -> tuple[dict[str, str], _World]:
    randomization = RoughnessGuidedRegrasp.setup(seed)
    params = {k: str(v) for k, v in randomization.metadata.items()}
    return params, _World(params)


def _policy() -> _RegraspPolicy:
    """The task's registered expert, as its concrete policy type."""
    policy = RoughnessGuidedRegrasp.expert(RoughnessGuidedRegrasp)
    assert isinstance(policy, _RegraspPolicy)
    return policy


def _ctx(world: _World) -> TaskContext:
    """The per-episode context the collector builds for this fake world."""
    return context_for(cast(Any, world), RoughnessGuidedRegrasp)


def _run(world: _World) -> _RegraspPolicy:
    """Drive the registered policy to its end."""
    policy = _policy()
    while True:
        action = policy.step(world)
        if action is None:
            return policy
        world.apply(action)


def _run_until_success(world: _World) -> tuple[_RegraspPolicy, float]:
    """Drive the policy like the collector; return it at the first-true tick."""
    policy = _policy()
    verdicts = RoughnessGuidedRegrasp.success(_ctx(world))
    while True:
        action = policy.step(world)
        if action is None:
            raise AssertionError("policy ended before the success gate")
        world.apply(action)
        if next(verdicts):
            return policy, world.arm.gripper.joint_pos()


def _shape(policy: _RegraspPolicy) -> tuple[str, ...]:
    """The step types of the planned sequence, in order."""
    assert policy.steps is not None
    return tuple(type(step).__name__ for step in policy.steps)


class RoughnessGuidedRegraspTests(unittest.TestCase):
    def test_randomizer_sides_are_seeded_and_on_table(self) -> None:
        randomization = RoughnessGuidedRegrasp.setup(0)
        self.assertEqual(randomization.metadata["rough_block_side"], "right")
        self.assertEqual(randomization.metadata["initial_grasp_side"], "right")
        self.assertEqual(randomization.metadata["smooth_block_side"], "left")

        params, _ = _world(4)
        self.assertEqual(params["rough_block_side"], "left")
        self.assertEqual(params["smooth_block_side"], "right")
        self.assertEqual(params["initial_grasp_side"], "right")

    def test_fixed_nominal_success_uses_rough_on_yellow(self) -> None:
        _, world = _world(0)
        world.blocks["rough"] = (
            _YELLOW[0],
            _YELLOW[1],
            _YELLOW[2] + _TARGET_BLOCK_Z,
        )
        world.arm.gripper.set_target(world.arm.gripper.open_qpos)
        world.ee = (
            _YELLOW[0],
            _YELLOW[1],
            _YELLOW[2]
            + _TARGET_BLOCK_Z
            + _GRASP_HEIGHT
            + _TOOL.center_in_ee[2]
            + _APPROACH_CLEARANCE,
        )
        self.assertTrue(next(RoughnessGuidedRegrasp.success(_ctx(world))))
        world.blocks["rough"] = (
            _YELLOW[0] + 0.05,
            _YELLOW[1],
            _YELLOW[2] + _TARGET_BLOCK_Z,
        )
        self.assertFalse(next(RoughnessGuidedRegrasp.success(_ctx(world))))

    def test_close_position_per_block(self) -> None:
        # 15.00 mm -> 2.936 mm, 15.88 mm -> 3.376 mm (1 mm gel overtravel;
        # measured pad-face gap 7.1276 mm at q=0); the wider block closes more.
        self.assertAlmostEqual(
            _CLOSE_Q_BY_BLOCK["smooth_block"], 0.0029362, places=7
        )
        self.assertAlmostEqual(
            _CLOSE_Q_BY_BLOCK["rough_block"], 0.0033762, places=7
        )
        self.assertLess(
            _CLOSE_Q_BY_BLOCK["smooth_block"],
            _CLOSE_Q_BY_BLOCK["rough_block"],
        )

    def test_first_true_is_after_open_and_retract(self) -> None:
        _, world = _world(0)
        plate, _ = world.object_pose(_YELLOW_PLATE.prim_path)
        policy, gripper_qpos = _run_until_success(world)
        assert policy.steps is not None
        # The place retract is the last step, so the first true verdict lands in it.
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps) - 1)
        self.assertGreaterEqual(
            gripper_qpos, world.arm.gripper.open_qpos - _SUCCESS_Z_TOLERANCE
        )
        retract_z = (
            plate[2]
            + _TARGET_BLOCK_Z
            + _GRASP_HEIGHT
            + _TOOL.center_in_ee[2]
            + _APPROACH_CLEARANCE
        )
        self.assertGreaterEqual(world.ee[2], retract_z - _SUCCESS_Z_TOLERANCE)

    def test_expert_places_rough_directly_when_first_grasp_is_rough(self) -> None:
        _, world = _world(0)
        policy = _run(world)
        self.assertEqual(sum(event[0] == "close" for event in world.events), 1)
        # Grasping the rough block first plans no park at all: one grasp and one
        # place, in that order.
        self.assertEqual(
            _shape(policy),
            (
                "MoveToolTo",
                "MoveToolTo",
                "CloseTo",
                "MoveToolTo",
                "MoveToolTo",
                "MoveToolTo",
                "OpenGripper",
                "MoveToolTo",
            ),
        )
        assert policy.steps is not None
        self.assertEqual(policy.steps.index, len(policy.steps))
        for got, expected in zip(world.blocks["smooth"], _LEFT, strict=True):
            self.assertAlmostEqual(got, expected, places=6)
        self.assertAlmostEqual(world.blocks["rough"][0], _YELLOW[0], places=6)
        self.assertAlmostEqual(world.blocks["rough"][1], _YELLOW[1], places=6)
        self.assertAlmostEqual(
            world.blocks["rough"][2], _YELLOW[2] + _TARGET_BLOCK_Z, places=6
        )
        self.assertTrue(next(RoughnessGuidedRegrasp.success(_ctx(world))))

    def test_expert_parks_smooth_then_grasps_rough(self) -> None:
        params, world = _world(4)
        self.assertEqual(params["rough_block_side"], "left")
        self.assertEqual(params["initial_grasp_side"], "right")
        policy = _run(world)
        self.assertEqual(sum(event[0] == "close" for event in world.events), 2)
        # Park the smooth block, grasp the rough one, then place it: two grasps
        # and two releases, in that order.
        self.assertEqual(
            _shape(policy),
            (
                "MoveToolTo",
                "MoveToolTo",
                "CloseTo",
                "MoveToolTo",
                "MoveToolTo",
                "MoveToolTo",
                "OpenGripper",
                "MoveToolTo",
                "MoveToolTo",
                "MoveToolTo",
                "CloseTo",
                "MoveToolTo",
                "MoveToolTo",
                "MoveToolTo",
                "OpenGripper",
                "MoveToolTo",
            ),
        )
        assert policy.steps is not None
        self.assertEqual(policy.steps.index, len(policy.steps))
        for got, expected in zip(world.blocks["smooth"], _PARK_RIGHT, strict=True):
            self.assertAlmostEqual(got, expected, places=6)
        self.assertAlmostEqual(world.blocks["rough"][0], _YELLOW[0], places=6)
        self.assertAlmostEqual(world.blocks["rough"][1], _YELLOW[1], places=6)
        self.assertAlmostEqual(
            world.blocks["rough"][2], _YELLOW[2] + _TARGET_BLOCK_Z, places=6
        )
        self.assertTrue(next(RoughnessGuidedRegrasp.success(_ctx(world))))


if __name__ == "__main__":
    unittest.main()

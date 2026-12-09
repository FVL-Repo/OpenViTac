"""Weight-classify randomization/expert/success tests without Isaac."""

from __future__ import annotations

import logging
import unittest
from typing import Any, cast

from _tool import gsmini_tool

from openvitac_spec import GripperCapability
from openvitac_tasks import Action, TaskContext, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import MoveToolTo
from openvitac_tasks.tasks.weight_classification import (
    _APPROACH_CLEARANCE,
    _BLOCK_STANDBY_BY_LABEL,
    _BLOCK_START_POS,
    _DENSITY_BY_LABEL,
    _GRASP_HEIGHT,
    _LIGHT_BLOCK,
    _SUCCESS_Z_TOLERANCE,
    _TARGET_BLOCK_Z,
    WeightClassification,
    _WeightPolicy,
)

_TOOL = gsmini_tool()

_PLATES = {
    "blue_plate": (0.45, 0.08, 0.002),
    "yellow_plate": (0.45, -0.08, 0.002),
}
_BLOCKS = {"light": "light_block", "heavy": "heavy_block"}
_TARGETS = {"light": "blue_plate", "heavy": "yellow_plate"}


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
                world.holding = False
        elif not world.holding and qpos < self._qpos:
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
        if world.holding:
            # The pad midpoint holds the block at the grasp height.
            pad_x, pad_y, pad_z = tool_center(pos, quat, _TOOL)
            world.blocks[world.label] = (pad_x, pad_y, pad_z - _GRASP_HEIGHT)


class _World:

    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    def __init__(self, label: str) -> None:
        self.label = label
        self.ee = (0.38, 0.0, 0.30)
        self.quat = (0.0, 0.0, 0.0, 1.0)
        self.blocks = {
            name: _BLOCK_STANDBY_BY_LABEL[name] for name in _BLOCKS
        }
        self.blocks[label] = _BLOCK_START_POS
        self.holding = False
        self.steps = 0
        self.events: list[tuple[str, Any]] = []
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
        if name == "weight_label":
            return self.label
        raise KeyError(name)

    def object_pose(
        self, prim_name: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        # An Actor handle always sends the full prim path; the leaf form stays
        # accepted because sim.Scene accepts it too.
        leaf = prim_name.rsplit("/", 1)[-1]
        for label, block in _BLOCKS.items():
            if leaf == block:
                return self.blocks[label], (0.0, 0.0, 0.0, 1.0)
        if leaf in _PLATES:
            return _PLATES[leaf], (0.0, 0.0, 0.0, 1.0)
        raise KeyError(prim_name)


def _policy() -> _WeightPolicy:
    """The task's registered expert, as its concrete policy type."""
    policy = WeightClassification.expert(WeightClassification)
    assert isinstance(policy, _WeightPolicy)
    return policy


def _ctx(world: _World) -> TaskContext:
    """The per-episode context the collector builds for this fake world."""
    return context_for(cast(Any, world), WeightClassification)


def _run(world: _World) -> tuple[_WeightPolicy, list[str]]:
    """Drive the registered policy and record the step that commanded each tick."""
    policy = _policy()
    steps: list[str] = []
    while True:
        action = policy.step(world)
        if action is None:
            return policy, steps
        assert policy.steps is not None
        current = policy.steps.current
        assert current is not None
        steps.append(type(current).__name__)
        world.apply(action)


def _run_until_success(world: _World) -> tuple[_WeightPolicy, float]:
    """Drive the policy like the collector; return it at the first-true tick."""
    policy = _policy()
    verdicts = WeightClassification.success(_ctx(world))
    while True:
        action = policy.step(world)
        if action is None:
            raise AssertionError("policy ended before the success gate")
        world.apply(action)
        if next(verdicts):
            return policy, world.arm.gripper.joint_pos()


class WeightClassificationTests(unittest.TestCase):
    def test_randomizer_samples_both_labels_and_legacy_mapping(self) -> None:
        seen: set[str] = set()
        for seed in range(8):
            randomization = WeightClassification.setup(seed)
            label = randomization.metadata["weight_label"]
            target = randomization.metadata["target_plate"]
            density = randomization.metadata["block_density"]
            assert isinstance(label, str)
            assert isinstance(target, str)
            seen.add(label)
            self.assertIn(label, _BLOCKS)
            self.assertEqual(target, _TARGETS[label])
            self.assertEqual(density, _DENSITY_BY_LABEL[label])
            plate = target.removesuffix("_plate")
            self.assertEqual(
                randomization.instruction,
                "Classify the block weight by touch: "
                f"place the {label} block on the {plate} plate.",
            )
            selected = _BLOCKS[label]
            other = "heavy" if label == "light" else "light"
            self.assertEqual(
                randomization.actor_poses[f"/World/actors/{selected}"].position,
                _BLOCK_START_POS,
            )
            self.assertEqual(
                randomization.actor_poses[f"/World/actors/{_BLOCKS[other]}"].position,
                _BLOCK_STANDBY_BY_LABEL[other],
            )
        self.assertEqual(seen, {"light", "heavy"})

    def test_task_uses_weight_densities_and_one_usd(self) -> None:
        blocks = {
            actor.prim_path: actor
            for actor in WeightClassification.actors
            if actor.prim_path.endswith("_block")
        }
        self.assertEqual(set(blocks), {
            "/World/actors/light_block",
            "/World/actors/heavy_block",
        })
        self.assertEqual(blocks["/World/actors/light_block"].density, 1.0e2)
        self.assertEqual(blocks["/World/actors/heavy_block"].density, 3.0e4)
        self.assertEqual(
            blocks["/World/actors/light_block"].usd,
            blocks["/World/actors/heavy_block"].usd,
        )

    def test_close_position_per_block(self) -> None:
        # 15.00 mm block -> 2.936 mm (1 mm gel overtravel; measured pad-face
        # gap 7.1276 mm at q=0), and the expert commands exactly that.
        want = pad_close_q(_TOOL, cast(float, _LIGHT_BLOCK.span_m))
        self.assertAlmostEqual(want, 0.0029362, places=7)
        world = _World("heavy")
        _run(world)
        close_q = next(event[1] for event in world.events if event[0] == "close")
        self.assertAlmostEqual(close_q, want, places=12)

    def test_success_uses_selected_label_and_plate(self) -> None:
        for label in _BLOCKS:
            target = _PLATES[_TARGETS[label]]
            world = _World(label)
            world.blocks[label] = (target[0], target[1], target[2] + 0.01)
            world.arm.gripper.set_target(world.arm.gripper.open_qpos)
            world.ee = (
                target[0],
                target[1],
                target[2]
                + _TARGET_BLOCK_Z
                + _GRASP_HEIGHT
                + _TOOL.center_in_ee[2]
                + _APPROACH_CLEARANCE,
            )
            self.assertTrue(next(WeightClassification.success(_ctx(world))))

            world.blocks[label] = (target[0] + 0.05, target[1], target[2] + 0.01)
            self.assertFalse(next(WeightClassification.success(_ctx(world))))

    def test_first_true_is_after_open_and_retract(self) -> None:
        target = _PLATES[_TARGETS["light"]]
        world = _World("light")
        policy, gripper_qpos = _run_until_success(world)
        assert policy.steps is not None
        # The retract move is the last step, so the first true verdict lands in it.
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps) - 1)
        self.assertGreaterEqual(
            gripper_qpos, world.arm.gripper.open_qpos - _SUCCESS_Z_TOLERANCE
        )
        retract_z = (
            target[2]
            + _TARGET_BLOCK_Z
            + _GRASP_HEIGHT
            + _TOOL.center_in_ee[2]
            + _APPROACH_CLEARANCE
        )
        self.assertGreaterEqual(world.ee[2], retract_z - _SUCCESS_Z_TOLERANCE)

    def test_expert_moves_selected_block_to_its_plate(self) -> None:
        for label in _BLOCKS:
            target = _PLATES[_TARGETS[label]]
            world = _World(label)
            policy, phases = _run(world)

            close = next(
                i for i, event in enumerate(world.events) if event[0] == "close"
            )
            open_ = next(
                i for i, event in enumerate(world.events) if event[0] == "open"
            )
            target_move = next(
                i
                for i, event in enumerate(world.events)
                if event[0] == "move" and abs(event[1][1] - target[1]) < 0.001
            )
            self.assertLess(close, target_move)
            self.assertLess(target_move, open_)
            self.assertLess(phases.index("CloseTo"), phases.index("OpenGripper"))
            # Every step ran to the end, so the episode closed in RETRACT.
            assert policy.steps is not None
            self.assertEqual(policy.steps.index, len(policy.steps))
            placed = world.blocks[label]
            self.assertAlmostEqual(placed[0], target[0], places=6)
            self.assertAlmostEqual(placed[1], target[1], places=6)
            self.assertAlmostEqual(
                placed[2], target[2] + _TARGET_BLOCK_Z, places=6
            )
            other = "heavy" if label == "light" else "light"
            self.assertEqual(world.blocks[other], _BLOCK_STANDBY_BY_LABEL[other])
            self.assertTrue(next(WeightClassification.success(_ctx(world))))


if __name__ == "__main__":
    unittest.main()

"""Weight-classify randomization/expert/success tests without Isaac."""

from __future__ import annotations

import unittest
from typing import Any, cast

from _fake_world import FakeWorld, drive_policy, make_classification_world
from _tool import gsmini_tool

from openvitac_tasks import TaskContext, context_for
from openvitac_tasks.motion import pad_close_q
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
)

_TOOL = gsmini_tool()
_PLATES = {"blue_plate": (0.45, 0.08, 0.002), "yellow_plate": (0.45, -0.08, 0.002)}
_BLOCKS = {"light": "light_block", "heavy": "heavy_block"}
_TARGETS = {"light": "blue_plate", "heavy": "yellow_plate"}


def _world(label: str) -> FakeWorld:
    return make_classification_world(
        param_name="weight_label",
        label=label,
        blocks=_BLOCKS,
        plates=_PLATES,
        start_pos=_BLOCK_START_POS,
        standby_by_label=_BLOCK_STANDBY_BY_LABEL,
        grasp_height=_GRASP_HEIGHT,
    )


def _ctx(world: FakeWorld) -> TaskContext:
    return context_for(cast(Any, world), WeightClassification)


class WeightClassificationTests(unittest.TestCase):
    def test_randomizer_and_densities(self) -> None:
        seen: set[str] = set()
        for seed in range(8):
            r = WeightClassification.setup(seed)
            label = str(r.metadata["weight_label"])
            seen.add(label)
            self.assertEqual(r.metadata["target_plate"], _TARGETS[label])
            self.assertEqual(r.metadata["block_density"], _DENSITY_BY_LABEL[label])
            self.assertEqual(
                r.actor_poses[f"/World/actors/{_BLOCKS[label]}"].position,
                _BLOCK_START_POS,
            )
        self.assertEqual(seen, {"light", "heavy"})
        blocks = {
            a.prim_path: a
            for a in WeightClassification.actors
            if a.prim_path.endswith("_block")
        }
        self.assertEqual(blocks["/World/actors/light_block"].density, 1.0e2)
        self.assertEqual(blocks["/World/actors/heavy_block"].density, 3.0e4)

    def test_close_position_and_first_true_after_retract(self) -> None:
        want = pad_close_q(_TOOL, cast(float, _LIGHT_BLOCK.span_m))
        self.assertAlmostEqual(want, 0.0029362, places=7)
        world = _world("light")
        policy, _, gripper_qpos = drive_policy(
            WeightClassification, world, stop_on_success=True
        )
        close_q = next(e[1] for e in world.events if e[0] == "close")
        self.assertAlmostEqual(close_q, want, places=12)
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertGreaterEqual(gripper_qpos, 0.04 - _SUCCESS_Z_TOLERANCE)

    def test_expert_and_success_for_both_labels(self) -> None:
        for label in _BLOCKS:
            target = _PLATES[_TARGETS[label]]
            world = _world(label)
            policy, phases, _ = drive_policy(WeightClassification, world)
            self.assertLess(phases.index("CloseTo"), phases.index("OpenGripper"))
            self.assertEqual(policy.steps.index, len(policy.steps))
            placed, _ = world.object_pose(_BLOCKS[label])
            self.assertAlmostEqual(placed[0], target[0], places=6)
            self.assertAlmostEqual(placed[1], target[1], places=6)
            self.assertAlmostEqual(placed[2], target[2] + _TARGET_BLOCK_Z, places=6)
            self.assertTrue(next(WeightClassification.success(_ctx(world))))
            world.poses[_BLOCKS[label]] = (
                (target[0] + 0.05, target[1], target[2] + 0.01),
                (0, 0, 0, 1),
            )
            self.assertFalse(next(WeightClassification.success(_ctx(world))))
            world.ee = (
                target[0],
                target[1],
                target[2]
                + _TARGET_BLOCK_Z
                + _GRASP_HEIGHT
                + _TOOL.center_in_ee[2]
                + _APPROACH_CLEARANCE,
            )
            world.poses[_BLOCKS[label]] = (
                (target[0], target[1], target[2] + 0.01),
                (0, 0, 0, 1),
            )
            self.assertTrue(next(WeightClassification.success(_ctx(world))))


if __name__ == "__main__":
    unittest.main()

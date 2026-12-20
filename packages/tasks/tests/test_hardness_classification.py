"""Hardness-classification randomization/expert/success tests without Isaac."""

from __future__ import annotations

import unittest
from typing import Any, cast

from _fake_world import FakeWorld, drive_policy, make_classification_world
from _tool import gsmini_tool

from openvitac_tasks import TaskContext, context_for
from openvitac_tasks.motion import pad_close_q
from openvitac_tasks.steps import MoveToolTo
from openvitac_tasks.tasks.hardness_classification import (
    _APPROACH_CLEARANCE,
    _BLOCK_START_POS,
    _GRASP_HEIGHT,
    _HARD_BLOCK,
    _SOFT_BLOCK,
    _SOFT_POISSON,
    _SOFT_YOUNGS_MPA,
    _SUCCESS_Z_TOLERANCE,
    _TARGET_BLOCK_Z,
    HardnessClassification,
)

_TOOL = gsmini_tool()
_PLATES = {"blue_plate": (0.45, 0.08, 0.002), "yellow_plate": (0.45, -0.08, 0.002)}
_TARGETS = {"soft": "blue_plate", "hard": "yellow_plate"}


def _world(label: str) -> FakeWorld:
    return make_classification_world(
        param_name="hardness_label",
        label=label,
        plates=_PLATES,
        start_pos=_BLOCK_START_POS,
        grasp_height=_GRASP_HEIGHT,
    )


def _ctx(world: FakeWorld) -> TaskContext:
    return context_for(cast(Any, world), HardnessClassification)


class HardnessClassificationTests(unittest.TestCase):
    def test_randomizer_samples_both_labels_and_spawns_single_block(self) -> None:
        r0 = HardnessClassification.setup(0)
        self.assertEqual(r0.metadata["hardness_label"], "soft")
        self.assertEqual(r0.contact_object, "/World/actors/block")
        self.assertEqual(r0.metadata["soft_block_youngs_mpa"], _SOFT_YOUNGS_MPA)

        seen: set[str] = set()
        for seed in range(8):
            r = HardnessClassification.setup(seed)
            label = str(r.metadata["hardness_label"])
            target = str(r.metadata["target_plate"])
            seen.add(label)
            self.assertEqual(target, _TARGETS[label])
            expected_const = "fem" if label == "soft" else "abd"
            self.assertEqual(r.metadata["block_constitution"], expected_const)
            self.assertEqual(list(r.actor_poses), ["/World/actors/block"])
            self.assertEqual(
                r.actor_poses["/World/actors/block"].position,
                _BLOCK_START_POS,
            )
            spec = HardnessClassification.scene_spec(r)
            dynamic = [a for a in spec.actors if a.dynamic]
            self.assertEqual(len(dynamic), 1)
            self.assertEqual(dynamic[0].prim_path, "/World/actors/block")
            self.assertEqual(dynamic[0].constitution, expected_const)
        self.assertEqual(seen, {"soft", "hard"})

    def test_variants_use_fem_soft_and_abd_hard_with_shared_slot(self) -> None:
        self.assertEqual(_SOFT_BLOCK.prim_path, "/World/actors/block")
        self.assertEqual(_HARD_BLOCK.prim_path, "/World/actors/block")
        self.assertEqual(
            (
                _SOFT_BLOCK.constitution,
                _SOFT_BLOCK.youngs_mpa,
                _SOFT_BLOCK.poisson,
                _SOFT_BLOCK.density,
            ),
            ("fem", _SOFT_YOUNGS_MPA, _SOFT_POISSON, 300.0),
        )
        self.assertEqual(
            (_HARD_BLOCK.constitution, _HARD_BLOCK.density, _HARD_BLOCK.usd),
            ("abd", 1000.0, _SOFT_BLOCK.usd),
        )

    def test_close_position_and_first_true_after_retract(self) -> None:
        want = pad_close_q(_TOOL, cast(float, _SOFT_BLOCK.span_m))
        self.assertAlmostEqual(want, 0.0029362, places=7)
        world = _world("soft")
        policy, _, gripper_qpos = drive_policy(
            HardnessClassification, world, stop_on_success=True
        )
        close_q = next(e[1] for e in world.events if e[0] == "close")
        self.assertAlmostEqual(close_q, want, places=12)
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps) - 1)
        self.assertGreaterEqual(gripper_qpos, 0.04 - _SUCCESS_Z_TOLERANCE)

    def test_expert_and_success_for_both_labels(self) -> None:
        for label, target_name in _TARGETS.items():
            target = _PLATES[target_name]
            world = _world(label)
            policy, phases, _ = drive_policy(HardnessClassification, world)
            self.assertLess(phases.index("CloseTo"), phases.index("OpenGripper"))
            self.assertEqual(policy.steps.index, len(policy.steps))
            placed, _ = world.object_pose("block")
            self.assertAlmostEqual(placed[0], target[0], places=6)
            self.assertAlmostEqual(placed[1], target[1], places=6)
            self.assertAlmostEqual(placed[2], target[2] + _TARGET_BLOCK_Z, places=6)
            self.assertTrue(next(HardnessClassification.success(_ctx(world))))
            world.poses["block"] = (
                (target[0] + 0.05, target[1], target[2] + 0.01),
                (0, 0, 0, 1),
            )
            self.assertFalse(next(HardnessClassification.success(_ctx(world))))
            world.ee = (
                target[0],
                target[1],
                target[2]
                + _TARGET_BLOCK_Z
                + _GRASP_HEIGHT
                + _TOOL.center_in_ee[2]
                + _APPROACH_CLEARANCE,
            )
            world.poses["block"] = (
                (target[0], target[1], target[2] + 0.01),
                (0, 0, 0, 1),
            )
            self.assertTrue(next(HardnessClassification.success(_ctx(world))))


if __name__ == "__main__":
    unittest.main()

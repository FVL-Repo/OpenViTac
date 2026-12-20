"""Roughness-classify randomization/expert/success tests without Isaac."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np
from _fake_world import FakeWorld, drive_policy, make_classification_world
from _tool import gsmini_tool

from openvitac_tasks import TaskContext, context_for
from openvitac_tasks.motion import pad_close_q
from openvitac_tasks.steps import MoveToolTo
from openvitac_tasks.tasks.roughness_classification import (
    _GRASP_HEIGHT,
    _ROUGH_BLOCK,
    _SMOOTH_BLOCK,
    _SUCCESS_Z_TOLERANCE,
    _TARGET_BLOCK_Z,
    RoughnessClassification,
)

_TOOL = gsmini_tool()
_CLOSE_Q = {
    "smooth": pad_close_q(_TOOL, cast(float, _SMOOTH_BLOCK.span_m)),
    "rough": pad_close_q(_TOOL, cast(float, _ROUGH_BLOCK.span_m)),
}
_PLATES = {"blue_plate": (0.45, 0.08, 0.002), "yellow_plate": (0.45, -0.08, 0.002)}
_TARGETS = {"smooth": "blue_plate", "rough": "yellow_plate"}
_START = (0.38, 0.0, 0.004)


def _world(label: str) -> FakeWorld:
    return make_classification_world(
        param_name="roughness_label",
        label=label,
        plates=_PLATES,
        start_pos=_START,
        grasp_height=_GRASP_HEIGHT,
        valid_close_qs=set(_CLOSE_Q.values()),
    )


def _ctx(world: FakeWorld) -> TaskContext:
    return context_for(cast(Any, world), RoughnessClassification)


class RoughnessClassificationTests(unittest.TestCase):
    def test_pad_normal_matches_authored_mount(self) -> None:
        from pxr import Usd, UsdGeom

        asset = (
            Path(__file__).resolve().parents[3]
            / "assets/embodiment/franka_panda_gsmini.usda"
        )
        stage = Usd.Stage.Open(str(asset))
        cache = UsdGeom.XformCache()
        hand = np.array(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/panda/panda_hand"))
        ).T
        gelpad = np.array(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/panda/gelpad_left"))
        ).T
        normal = (np.linalg.inv(hand) @ gelpad)[:3, 2]
        for got, want in zip(normal, _TOOL.pad_normal_in_ee, strict=True):
            self.assertAlmostEqual(float(got), want, places=4)

    def test_close_position_and_randomizer(self) -> None:
        self.assertAlmostEqual(_CLOSE_Q["smooth"], 0.0029362, places=7)
        self.assertAlmostEqual(_CLOSE_Q["rough"], 0.0033762, places=7)
        seen: set[str] = set()
        for seed in range(4):
            r = RoughnessClassification.setup(seed)
            label = str(r.metadata["roughness_label"])
            seen.add(label)
            self.assertEqual(r.metadata["target_plate"], _TARGETS[label])
            self.assertEqual(r.contact_object, "/World/actors/block")
            self.assertEqual(list(r.actor_poses), ["/World/actors/block"])
            spec = RoughnessClassification.scene_spec(r)
            dynamic = [a for a in spec.actors if a.dynamic]
            self.assertEqual(len(dynamic), 1)
            self.assertEqual(dynamic[0].prim_path, "/World/actors/block")
            self.assertEqual(
                dynamic[0].usd,
                "roughness_task/black_smooth_cuboid.usd"
                if label == "smooth"
                else "roughness_task/black_rough_cuboid.usd",
            )
        self.assertEqual(seen, {"smooth", "rough"})

    def test_expert_and_success_gate(self) -> None:
        policy, _, gripper_qpos = drive_policy(
            RoughnessClassification, _world("smooth"), stop_on_success=True
        )
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertGreaterEqual(gripper_qpos, 0.04 - _SUCCESS_Z_TOLERANCE)

        for label in ("smooth", "rough"):
            target = _PLATES[_TARGETS[label]]
            world = _world(label)
            policy, phases, _ = drive_policy(RoughnessClassification, world)
            self.assertLess(phases.index("CloseTo"), phases.index("OpenGripper"))
            self.assertEqual(phases[-1], "MoveToolTo")
            close_q = next(e[1] for e in world.events if e[0] == "close")
            self.assertAlmostEqual(close_q, _CLOSE_Q[label], places=12)
            placed, _ = world.object_pose("block")
            self.assertAlmostEqual(placed[0], target[0], places=6)
            self.assertAlmostEqual(placed[1], target[1], places=6)
            self.assertAlmostEqual(placed[2], target[2] + _TARGET_BLOCK_Z, places=6)
            self.assertTrue(next(RoughnessClassification.success(_ctx(world))))


if __name__ == "__main__":
    unittest.main()

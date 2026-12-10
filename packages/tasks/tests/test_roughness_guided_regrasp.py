"""Roughness-regrasp expert/success tests without Isaac."""

from __future__ import annotations

import unittest
from typing import Any, cast

from _fake_world import FakeWorld, Pose3D, QuatXYZW, drive_policy
from _tool import gsmini_tool

from openvitac_tasks import TaskContext, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import MoveToolTo
from openvitac_tasks.tasks.roughness_guided_regrasp import (
    _GRASP_HEIGHT,
    _ROUGH_BLOCK,
    _SMOOTH_BLOCK,
    _SUCCESS_Z_TOLERANCE,
    _TARGET_BLOCK_Z,
    RoughnessGuidedRegrasp,
)

_TOOL = gsmini_tool()
_CLOSE_QS = {
    pad_close_q(_TOOL, cast(float, a.span_m)) for a in (_SMOOTH_BLOCK, _ROUGH_BLOCK)
}
_LEFT = (0.40, 0.12, 0.004)
_RIGHT = (0.40, -0.12, 0.004)
_PARK_RIGHT = (0.30, -0.30, 0.004)
_YELLOW = (0.48, -0.08, 0.002)
_BLUE = (0.48, 0.08, 0.002)


def _world(seed: int) -> tuple[dict[str, str], FakeWorld]:
    r = RoughnessGuidedRegrasp.setup(seed)
    params = {k: str(v) for k, v in r.metadata.items()}
    poses = {
        "smooth_block": (
            _LEFT if params["smooth_block_side"] == "left" else _RIGHT,
            (0.0, 0.0, 0.0, 1.0),
        ),
        "rough_block": (
            _LEFT if params["rough_block_side"] == "left" else _RIGHT,
            (0.0, 0.0, 0.0, 1.0),
        ),
        "yellow_plate": (_YELLOW, (0.0, 0.0, 0.0, 1.0)),
        "blue_plate": (_BLUE, (0.0, 0.0, 0.0, 1.0)),
    }

    def on_gripper(w: FakeWorld, q: float, prev: float) -> None:
        if abs(q - 0.04) < 1e-12:
            if abs(prev - 0.04) > 1e-12:
                w.events.append(("open", 1))
                w.holding = None
        elif q in _CLOSE_QS and abs(q - prev) > 1e-12:
            w.events.append(("close", q))
            w.holding = min(
                ("smooth_block", "rough_block"),
                key=lambda k: (
                    (w.poses[k][0][0] - w.ee[0]) ** 2
                    + (w.poses[k][0][1] - w.ee[1]) ** 2
                ),
            )

    def on_move(w: FakeWorld, pos: Pose3D, quat: QuatXYZW) -> None:
        if w.holding is not None:
            px, py, pz = tool_center(pos, quat, _TOOL)
            w.poses[w.holding] = ((px, py, pz - _GRASP_HEIGHT), (0.0, 0.0, 0.0, 1.0))

    w = FakeWorld(
        poses=poses,
        params=params,
        tool=_TOOL,
        ee_pos=(0.40, 0.0, 0.30),
        on_gripper=on_gripper,
        on_move=on_move,
    )
    return params, w


def _ctx(world: FakeWorld) -> TaskContext:
    return context_for(cast(Any, world), RoughnessGuidedRegrasp)


class RoughnessGuidedRegraspTests(unittest.TestCase):
    def test_randomizer_sides_and_close_positions(self) -> None:
        r0 = RoughnessGuidedRegrasp.setup(0)
        self.assertEqual(r0.metadata["rough_block_side"], "right")
        p4, _ = _world(4)
        self.assertEqual(p4["rough_block_side"], "left")
        self.assertAlmostEqual(
            pad_close_q(_TOOL, cast(float, _SMOOTH_BLOCK.span_m)), 0.0029362, places=7
        )
        self.assertAlmostEqual(
            pad_close_q(_TOOL, cast(float, _ROUGH_BLOCK.span_m)), 0.0033762, places=7
        )

    def test_first_true_is_after_open_and_retract(self) -> None:
        _, world = _world(0)
        policy, _, gripper_qpos = drive_policy(
            RoughnessGuidedRegrasp, world, stop_on_success=True
        )
        self.assertIsInstance(policy.steps.current, MoveToolTo)
        self.assertEqual(policy.steps.index, len(policy.steps) - 1)
        self.assertGreaterEqual(gripper_qpos, 0.04 - _SUCCESS_Z_TOLERANCE)

    def test_direct_and_regrasp_paths(self) -> None:
        _, w0 = _world(0)
        p0, _, _ = drive_policy(RoughnessGuidedRegrasp, w0)
        self.assertEqual(sum(e[0] == "close" for e in w0.events), 1)
        self.assertEqual(p0.steps.index, len(p0.steps))
        self.assertTrue(next(RoughnessGuidedRegrasp.success(_ctx(w0))))

        _, w4 = _world(4)
        p4, _, _ = drive_policy(RoughnessGuidedRegrasp, w4)
        self.assertEqual(sum(e[0] == "close" for e in w4.events), 2)
        self.assertEqual(p4.steps.index, len(p4.steps))
        for got, exp in zip(w4.poses["smooth_block"][0], _PARK_RIGHT, strict=True):
            self.assertAlmostEqual(got, exp, places=6)
        for got, exp in zip(
            w4.poses["rough_block"][0],
            (_YELLOW[0], _YELLOW[1], _YELLOW[2] + _TARGET_BLOCK_Z),
            strict=True,
        ):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertTrue(next(RoughnessGuidedRegrasp.success(_ctx(w4))))


if __name__ == "__main__":
    unittest.main()

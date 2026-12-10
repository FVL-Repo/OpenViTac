"""PD geometry tests: drawer poses stay derived from the cabinet and joint anchors."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import cast

import numpy as np
from _fake_world import FakeWorld, Pose3D, QuatXYZW, drive_policy
from _tool import gsmini_tool

from openvitac_tasks.motion import pad_close_q, quat_conjugate, quat_rotate
from openvitac_tasks.tasks import pull_drawer

_TOOL = gsmini_tool()
_CLOSE_Q = pad_close_q(_TOOL, 0.020, 0.0015)


class PullDrawerGeometryTests(unittest.TestCase):
    def test_drawer_poses_match_cabinet_pose_and_joint_anchors(self) -> None:
        cases = (
            (
                pull_drawer._LOWER_DRAWER_POS,
                pull_drawer._LOWER_DRAWER_CLOSED_POS,
                0.0115,
            ),
            (
                pull_drawer._UPPER_DRAWER_POS,
                pull_drawer._UPPER_DRAWER_CLOSED_POS,
                0.0730,
            ),
        )
        for drawer_pos, anchor, expected_z in cases:
            derived = pull_drawer._add(
                pull_drawer._CABINET_POS,
                quat_rotate(pull_drawer._CABINET_ROT_XYZW, anchor),
            )
            for got, want in zip(drawer_pos, derived, strict=True):
                self.assertAlmostEqual(got, want, places=12)
            self.assertAlmostEqual(drawer_pos[0], 0.74, places=12)
            self.assertAlmostEqual(drawer_pos[1], 0.0, places=12)
            self.assertAlmostEqual(drawer_pos[2], expected_z, places=12)

    def test_joint_anchors_are_the_closed_drawer_centres(self) -> None:
        for anchor, expected_z in (
            (pull_drawer._LOWER_DRAWER_CLOSED_POS, 0.0095),
            (pull_drawer._UPPER_DRAWER_CLOSED_POS, 0.0710),
        ):
            self.assertAlmostEqual(anchor[0], 0.0, places=12)
            self.assertAlmostEqual(anchor[1], 0.010, places=12)
            self.assertAlmostEqual(anchor[2], expected_z, places=12)

    def test_close_target_presses_the_gel_into_the_handle_nub(self) -> None:
        close_q = pad_close_q(
            _TOOL, cast(float, pull_drawer._UPPER_DRAWER.span_m), 0.0015
        )
        self.assertAlmostEqual(close_q, 0.0049362, delta=1e-7)
        self.assertAlmostEqual(
            close_q, pad_close_q(_TOOL, 0.020, pull_drawer._GRASP_OVERTRAVEL), places=12
        )
        self.assertLess(close_q, pad_close_q(_TOOL, 0.020))

    def test_drawer_hull_has_the_nub_and_the_outer_silhouette(self) -> None:
        asset = (
            Path(__file__).resolve().parents[3]
            / "assets/pull_drawer/upper_drawer_tet.npz"
        )
        with np.load(asset) as data:
            verts = np.asarray(data["verts"])
        lo = verts.min(0)
        hi = verts.max(0)
        for got, want in zip(lo, (-0.075, -0.105, 0.0), strict=True):
            self.assertAlmostEqual(got, want, delta=5e-4)
        for got, want in zip(hi, (0.075, 0.130, 0.050), strict=True):
            self.assertAlmostEqual(got, want, delta=5e-4)
        nub = verts[verts[:, 1] > 0.115]
        self.assertGreater(len(nub), 0, "no nub vertices in the hull")
        self.assertAlmostEqual(float(nub[:, 0].min()), -0.010, delta=5e-4)
        self.assertAlmostEqual(float(nub[:, 0].max()), 0.010, delta=5e-4)
        self.assertAlmostEqual(float(nub[:, 2].min()), 0.015, delta=5e-4)
        self.assertAlmostEqual(float(nub[:, 2].max()), 0.035, delta=5e-4)

    def test_cabinet_boxes_leave_the_drawers_clear(self) -> None:
        for anchor in (
            pull_drawer._UPPER_DRAWER_CLOSED_POS,
            pull_drawer._LOWER_DRAWER_CLOSED_POS,
        ):
            lo = np.array(anchor) + np.array((-0.075, -0.105, 0.0))
            hi = np.array(anchor) + np.array((0.075, 0.105, 0.050))
            for centre, bhalf in pull_drawer._CABINET_CAVITY_BOXES:
                blo = np.array(centre) - np.array(bhalf)
                bhi = np.array(centre) + np.array(bhalf)
                overlap = np.minimum(hi, bhi) - np.maximum(lo, blo)
                self.assertTrue(
                    bool(np.any(overlap < 0.0)),
                    f"cabinet box at {centre} intersects the drawer at "
                    f"{anchor}",
                )


def _make_world() -> FakeWorld:
    def on_gripper(world: FakeWorld, qpos: float, prev: float) -> None:
        if abs(qpos - _CLOSE_Q) < 1e-12 and abs(prev - _CLOSE_Q) > 1e-12:
            world.holding = True
        elif abs(qpos - 0.04) < 1e-12 and abs(prev - 0.04) > 1e-12:
            world.holding = False

    def on_move(world: FakeWorld, pos: Pose3D, _quat: QuatXYZW) -> None:
        if world.holding:
            dx, dy, dz = world.poses["/World/actors/upper_drawer"][0]
            world.poses["/World/actors/upper_drawer"] = (
                (
                    dx + pos[0] - world.prev_ee[0],
                    dy + pos[1] - world.prev_ee[1],
                    dz + pos[2] - world.prev_ee[2],
                ),
                pull_drawer._CABINET_ROT_XYZW,
            )

    return FakeWorld(
        poses={
            "/World/actors/upper_drawer": (
                pull_drawer._UPPER_DRAWER_POS,
                pull_drawer._CABINET_ROT_XYZW,
            ),
            "/World/actors/cabinet": (
                pull_drawer._CABINET_POS,
                pull_drawer._CABINET_ROT_XYZW,
            ),
        },
        tool=_TOOL,
        open_qpos=0.04,
        close_qpos=_CLOSE_Q,
        init_qpos=0.02,
        ee_pos=(0.74, 0.0, 0.30),
        ee_quat=(0.0, 0.0, 0.0, 1.0),
        on_gripper=on_gripper,
        on_move=on_move,
    )


class PullDrawerExpertTests(unittest.TestCase):
    def test_first_true_is_during_pull_with_gripper_closed(self) -> None:
        world = _make_world()
        policy, _, qpos = drive_policy(
            pull_drawer.PullDrawer, world, stop_on_success=True
        )
        assert isinstance(policy, pull_drawer._PullPolicy)
        assert policy.steps is not None
        self.assertIsInstance(policy.steps.current, pull_drawer._PullSegment)
        self.assertEqual(policy.steps.index, len(policy.steps) - 1)
        self.assertAlmostEqual(qpos, _CLOSE_Q)
        drawer = world.poses["/World/actors/upper_drawer"][0]
        cabinet = world.poses["/World/actors/cabinet"][0]
        local = quat_rotate(
            quat_conjugate(pull_drawer._CABINET_ROT_XYZW),
            (
                drawer[0] - cabinet[0],
                drawer[1] - cabinet[1],
                drawer[2] - cabinet[2],
            ),
        )
        pull = local[1] - pull_drawer._UPPER_DRAWER_CLOSED_POS[1]
        self.assertGreater(pull, pull_drawer._SUCCESS_PULL_DISTANCE)


if __name__ == "__main__":
    unittest.main()

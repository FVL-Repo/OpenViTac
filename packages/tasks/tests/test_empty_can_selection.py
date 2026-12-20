"""Empty-can-selection randomization/expert/success tests without Isaac."""

from __future__ import annotations

import unittest
from typing import Any, cast

from _fake_world import FakeWorld, Pose, Pose3D, QuatXYZW, drive_policy
from _tool import gsmini_tool

from openvitac_tasks import Action, TaskContext, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import MoveToolTo, OpenGripper
from openvitac_tasks.tasks.empty_can_selection import (
    _BASKET,
    _BASKET_CARRY_BOTTOM_Z,
    _CAN_BY_KEY,
    _CAN_SPANS,
    _GRASP_OVERTRAVEL,
    _HEAVY_CAN_DENSITY,
    _LIGHT_CAN_DENSITY,
    _RETRACT_ABOVE_BASKET,
    _WORK_POS_BY_BRAND,
    EmptyCanSelection,
    _can_grasp_height,
)

_TOOL = gsmini_tool()


def _world(seed: int) -> tuple[Any, FakeWorld]:
    r = EmptyCanSelection.setup(seed)
    poses: dict[str, Pose] = {
        path: (pose.position, pose.quaternion_xyzw)
        for path, pose in r.actor_poses.items()
    }
    poses[_BASKET.prim_path] = (_BASKET.pos, _BASKET.rot)
    active = [
        _CAN_BY_KEY[b, str(r.metadata[f"{b}_weight"])].prim_path
        for b in ("fanta", "pepsi")
    ]

    def on_gripper(w: FakeWorld, q: float, prev: float) -> None:
        if abs(q - 0.04) < 1e-12:
            if abs(prev - 0.04) > 1e-12:
                w.events.append(("open", w.holding))
                w.holding = None
        elif w.holding is None and q < prev:
            px, py, _ = tool_center(w.ee, w.quat, _TOOL)
            w.holding = min(
                active,
                key=lambda p: (
                    (w.poses[p][0][0] - px) ** 2 + (w.poses[p][0][1] - py) ** 2
                ),
            )
            w.events.append(("close", w.holding, q))

    def on_move(w: FakeWorld, pos: Pose3D, quat: QuatXYZW) -> None:
        if w.holding is not None:
            px, py, pz = tool_center(pos, quat, _TOOL)
            brand = "fanta" if "fanta" in w.holding else "pepsi"
            w.poses[w.holding] = (
                (px, py, pz - _can_grasp_height(brand)),
                (0.0, 0.0, 0.0, 1.0),
            )

    def on_apply(w: FakeWorld, _action: Action) -> None:
        if w.holding is None:
            for brand in ("fanta", "pepsi"):
                if str(r.metadata["empty_can"]) == brand:
                    path = _CAN_BY_KEY[brand, "light"].prim_path
                    p = w.poses[path][0]
                    if (
                        abs(p[0] - _BASKET.pos[0]) < 0.05
                        and abs(p[1] - _BASKET.pos[1]) < 0.05
                        and p[2] > _BASKET.pos[2] + 0.05
                    ):
                        w.poses[path] = (
                            (p[0], p[1], _BASKET.pos[2] + 0.012),
                            (0.0, 0.0, 0.0, 1.0),
                        )

    w = FakeWorld(
        poses=poses,
        params=r.metadata,
        tool=_TOOL,
        init_qpos=0.04,
        on_gripper=on_gripper,
        on_move=on_move,
        on_apply=on_apply,
    )
    return r, w


def _ctx(world: FakeWorld) -> TaskContext:
    return context_for(cast(Any, world), EmptyCanSelection)


class EmptyCanSelectionTests(unittest.TestCase):
    def test_randomizer_spawns_only_two_active_cans(self) -> None:
        r0 = EmptyCanSelection.setup(0)
        self.assertEqual(
            (r0.metadata["empty_can"], r0.metadata["pepsi_weight"]), ("pepsi", "light")
        )
        self.assertEqual(r0.contact_object, "/World/actors/pepsi_can")
        self.assertEqual(
            sorted(r0.actor_poses),
            ["/World/actors/fanta_can", "/World/actors/pepsi_can"],
        )
        spec0 = EmptyCanSelection.scene_spec(r0)
        dyn0 = {a.prim_path: a for a in spec0.actors if a.dynamic}
        self.assertEqual(
            sorted(dyn0), ["/World/actors/fanta_can", "/World/actors/pepsi_can"]
        )
        self.assertEqual(dyn0["/World/actors/fanta_can"].density, _HEAVY_CAN_DENSITY)
        self.assertEqual(dyn0["/World/actors/pepsi_can"].density, _LIGHT_CAN_DENSITY)
        self.assertFalse(dyn0["/World/actors/fanta_can"].contact_object)
        self.assertTrue(dyn0["/World/actors/pepsi_can"].contact_object)

        r1 = EmptyCanSelection.setup(1)
        self.assertEqual(r1.metadata["empty_can"], "fanta")
        self.assertEqual(r1.contact_object, "/World/actors/fanta_can")
        spec1 = EmptyCanSelection.scene_spec(r1)
        dyn1 = {a.prim_path: a for a in spec1.actors if a.dynamic}
        self.assertEqual(dyn1["/World/actors/fanta_can"].density, _LIGHT_CAN_DENSITY)
        self.assertEqual(dyn1["/World/actors/pepsi_can"].density, _HEAVY_CAN_DENSITY)
        self.assertTrue(dyn1["/World/actors/fanta_can"].contact_object)
        self.assertFalse(dyn1["/World/actors/pepsi_can"].contact_object)
        self.assertEqual(len(_BASKET.uipc_fixed_boxes), 5)

    def test_expert_searches_two_or_one_can_and_opens_if_closed(self) -> None:
        _, w0 = _world(0)
        p0, _, _ = drive_policy(EmptyCanSelection, w0)
        closes0 = [e for e in w0.events if e[0] == "close"]
        self.assertEqual(
            [c[1] for c in closes0],
            [
                _CAN_BY_KEY["fanta", "heavy"].prim_path,
                _CAN_BY_KEY["pepsi", "light"].prim_path,
            ],
        )
        self.assertAlmostEqual(
            closes0[0][2],
            pad_close_q(_TOOL, _CAN_SPANS["fanta"], _GRASP_OVERTRAVEL),
            places=12,
        )
        self.assertIsInstance(tuple(p0.steps)[-1], MoveToolTo)
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w0))))

        _, w1 = _world(1)
        drive_policy(EmptyCanSelection, w1)
        self.assertEqual(
            [e[1] for e in w1.events if e[0] == "close"],
            [_CAN_BY_KEY["fanta", "light"].prim_path],
        )
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w1))))

        _, wc = _world(0)
        wc._gripper._qpos = 0.02
        pc, _, _ = drive_policy(EmptyCanSelection, wc)
        self.assertIsInstance(next(iter(pc.steps)), OpenGripper)
        self.assertEqual(
            next(e for e in wc.events if e[0] != "move"), ("open", None)
        )
        self.assertTrue(next(EmptyCanSelection.success(_ctx(wc))))

    def test_success_gate_checks_basket_containment_and_retract(self) -> None:
        _, w = _world(0)
        self.assertFalse(next(EmptyCanSelection.success(_ctx(w))))
        empty_path = _CAN_BY_KEY["pepsi", "light"].prim_path
        w.poses[empty_path] = (
            (_BASKET.pos[0], _BASKET.pos[1], _BASKET.pos[2] + 0.012),
            (0, 0, 0, 1),
        )
        retract_pos = (
            _BASKET.pos[0],
            _BASKET.pos[1],
            _BASKET_CARRY_BOTTOM_Z
            + _can_grasp_height("pepsi")
            + _TOOL.center_in_ee[2]
            + _RETRACT_ABOVE_BASKET,
        )
        w.ee = retract_pos
        w.arm.pos = retract_pos
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w))))
        w.poses[empty_path] = (_WORK_POS_BY_BRAND["pepsi"], (0, 0, 0, 1))
        self.assertFalse(next(EmptyCanSelection.success(_ctx(w))))


if __name__ == "__main__":
    unittest.main()

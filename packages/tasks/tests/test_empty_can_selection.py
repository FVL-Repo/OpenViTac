"""Empty-can-selection randomization/expert/success tests without Isaac."""

from __future__ import annotations

import logging
import unittest
from typing import Any, cast

from _tool import gsmini_tool

from openvitac_spec import GripperCapability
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
    _STANDBY_POS_BY_KEY,
    _WORK_POS_BY_BRAND,
    EmptyCanSelection,
    _can_grasp_height,
    _EmptyCanPolicy,
)

_TOOL = gsmini_tool()


class _Gripper:
    open_qpos = 0.04
    close_qpos = 0.0

    @property
    def capabilities(self) -> frozenset[GripperCapability]:
        return frozenset({"binary_close"})

    def __init__(self, world: _World) -> None:
        self._world = world
        self._qpos = self.open_qpos

    def set_target(self, qpos: float) -> None:
        world = self._world
        if qpos == self.open_qpos:
            if self._qpos != self.open_qpos:
                world.events.append(("open", world.holding))
                world.holding = None
        elif world.holding is None and qpos < self._qpos:
            # Determine which active can is nearest the current tool center.
            pad_x, pad_y, _ = tool_center(world.ee, world.quat, _TOOL)
            nearest = min(
                world.active_prims,
                key=lambda path: (
                    (world.poses[path][0] - pad_x) ** 2
                    + (world.poses[path][1] - pad_y) ** 2
                ),
            )
            world.holding = nearest
            world.events.append(("close", nearest, qpos))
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
        if world.holding is not None:
            pad_x, pad_y, pad_z = tool_center(pos, quat, _TOOL)
            brand = "fanta" if "fanta" in world.holding else "pepsi"
            world.poses[world.holding] = (
                pad_x,
                pad_y,
                pad_z - _can_grasp_height(brand),
            )


class _World:
    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    def __init__(self, seed: int) -> None:
        r = EmptyCanSelection.setup(seed)
        self.rand = r
        self.ee = (0.38, 0.0, 0.30)
        self.quat = (0.0, 0.0, 0.0, 1.0)
        self.poses: dict[str, tuple[float, float, float]] = {
            path: pose.position for path, pose in r.actor_poses.items()
        }
        self.poses[_BASKET.prim_path] = _BASKET.pos
        self.active_prims = [
            _CAN_BY_KEY[b, str(r.metadata[f"{b}_weight"])].prim_path
            for b in ("fanta", "pepsi")
        ]
        self.holding: str | None = None
        self.events: list[tuple[Any, ...]] = []
        self._gripper = _Gripper(self)
        self._arm = _Arm(self)

    def apply(self, action: Action) -> None:
        self.arm.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)
        if self.holding is None:
            # Drop held can onto basket floor when released above basket.
            for brand in ("fanta", "pepsi"):
                if str(self.rand.metadata["empty_can"]) == brand:
                    p = self.poses[_CAN_BY_KEY[brand, "light"].prim_path]
                    if (
                        abs(p[0] - _BASKET.pos[0]) < 0.05
                        and abs(p[1] - _BASKET.pos[1]) < 0.05
                        and p[2] > _BASKET.pos[2] + 0.05
                    ):
                        self.poses[_CAN_BY_KEY[brand, "light"].prim_path] = (
                            p[0],
                            p[1],
                            _BASKET.pos[2] + 0.012,
                        )

    @property
    def arm(self) -> _Arm:
        return self._arm

    def expert_param(self, name: str) -> str | float:
        return self.rand.metadata[name]

    def object_pose(
        self, prim_name: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        return self.poses[prim_name], (0.0, 0.0, 0.0, 1.0)


def _policy() -> _EmptyCanPolicy:
    policy = EmptyCanSelection.expert(EmptyCanSelection)
    assert isinstance(policy, _EmptyCanPolicy)
    return policy


def _ctx(world: _World) -> TaskContext:
    return context_for(cast(Any, world), EmptyCanSelection)


def _run(world: _World) -> _EmptyCanPolicy:
    policy = _policy()
    while True:
        action = policy.step(world)
        if action is None:
            return policy
        world.apply(action)


class EmptyCanSelectionTests(unittest.TestCase):
    def test_randomizer_samples_both_brands_and_seed0_is_pepsi(self) -> None:
        r0 = EmptyCanSelection.setup(0)
        self.assertEqual(r0.metadata["empty_can"], "pepsi")
        self.assertEqual(r0.metadata["fanta_weight"], "heavy")
        self.assertEqual(r0.metadata["pepsi_weight"], "light")
        self.assertEqual(r0.contact_object, _CAN_BY_KEY["pepsi", "light"].prim_path)

        r1 = EmptyCanSelection.setup(1)
        self.assertEqual(r1.metadata["empty_can"], "fanta")
        self.assertEqual(r1.metadata["fanta_weight"], "light")
        self.assertEqual(r1.metadata["pepsi_weight"], "heavy")
        self.assertEqual(r1.contact_object, _CAN_BY_KEY["fanta", "light"].prim_path)

    def test_can_densities_and_basket_setup(self) -> None:
        self.assertEqual(_CAN_BY_KEY["fanta", "light"].density, _LIGHT_CAN_DENSITY)
        self.assertEqual(_CAN_BY_KEY["fanta", "heavy"].density, _HEAVY_CAN_DENSITY)
        self.assertEqual(_CAN_BY_KEY["pepsi", "light"].density, _LIGHT_CAN_DENSITY)
        self.assertEqual(_CAN_BY_KEY["pepsi", "heavy"].density, _HEAVY_CAN_DENSITY)
        self.assertEqual(len(_BASKET.uipc_fixed_boxes), 5)

    def test_expert_searches_both_when_pepsi_empty_and_single_when_fanta_empty(
        self,
    ) -> None:
        # pepsi empty -> grasps fanta_heavy, returns it, then pepsi_light
        w0 = _World(0)
        p0 = _run(w0)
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
        self.assertAlmostEqual(
            closes0[1][2],
            pad_close_q(_TOOL, _CAN_SPANS["pepsi"], _GRASP_OVERTRAVEL),
            places=12,
        )
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w0))))
        assert p0.steps is not None
        self.assertIsInstance(tuple(p0.steps)[-1], MoveToolTo)

        w1 = _World(1)  # fanta empty -> single grasp and drop
        _run(w1)
        closes1 = [e for e in w1.events if e[0] == "close"]
        self.assertEqual(
            [c[1] for c in closes1],
            [_CAN_BY_KEY["fanta", "light"].prim_path],
        )
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w1))))

    def test_expert_opens_gripper_before_first_approach_when_initially_closed(
        self,
    ) -> None:
        w = _World(0)
        w._gripper._qpos = 0.02
        p = _run(w)
        assert p.steps is not None
        self.assertIsInstance(next(iter(p.steps)), OpenGripper)
        self.assertEqual(w.events[0], ("open", None))
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w))))

    def test_standby_poses_unchanged_for_inactive_pair(self) -> None:
        r0 = EmptyCanSelection.setup(0)
        self.assertEqual(
            r0.actor_poses[_CAN_BY_KEY["fanta", "light"].prim_path].position,
            _STANDBY_POS_BY_KEY["fanta", "light"],
        )
        self.assertEqual(
            r0.actor_poses[_CAN_BY_KEY["pepsi", "heavy"].prim_path].position,
            _STANDBY_POS_BY_KEY["pepsi", "heavy"],
        )

    def test_success_gate_checks_basket_containment_and_retract(self) -> None:
        w = _World(0)
        self.assertFalse(next(EmptyCanSelection.success(_ctx(w))))
        empty_path = _CAN_BY_KEY["pepsi", "light"].prim_path
        w.poses[empty_path] = (_BASKET.pos[0], _BASKET.pos[1], _BASKET.pos[2] + 0.012)
        w.ee = (
            _BASKET.pos[0],
            _BASKET.pos[1],
            _BASKET_CARRY_BOTTOM_Z
            + _can_grasp_height("pepsi")
            + _TOOL.center_in_ee[2]
            + _RETRACT_ABOVE_BASKET,
        )
        self.assertTrue(next(EmptyCanSelection.success(_ctx(w))))
        w.poses[empty_path] = (
            _WORK_POS_BY_BRAND["pepsi"][0],
            _WORK_POS_BY_BRAND["pepsi"][1],
            _WORK_POS_BY_BRAND["pepsi"][2],
        )
        self.assertFalse(next(EmptyCanSelection.success(_ctx(w))))


if __name__ == "__main__":
    unittest.main()

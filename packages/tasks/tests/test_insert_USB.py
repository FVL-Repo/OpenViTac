"""insert_USB randomization, calibration, policy, and success tests (no Isaac)."""

from __future__ import annotations

import inspect
import unittest
from typing import Any, cast

from _fake_world import FakeWorld, Pose3D, QuatXYZW
from _tool import gsmini_tool

from openvitac_tasks import TASKS, Action, InsertUsb, context_for
from openvitac_tasks.motion import pad_close_q, tool_center
from openvitac_tasks.steps import CloseTo, OpenGripper
from openvitac_tasks.tasks.insert_USB import (
    _APPROACH_CLEARANCE,
    _EE_RETRACT_Z,
    _GRASP_HEIGHT,
    _GRASP_OVERTRAVEL,
    _INSERT_Z,
    _LIFT_HEIGHT,
    _SLOT_HEIGHT,
    _START_SUPPORT_BOXES,
    _USB,
    _grasp_target,
    _UsbPolicy,
)

_TOOL = gsmini_tool()

_USB_START = (0.4, 0.0, 0.0085)
_SLOT = (0.52, 0.0, 0.002)
_USB_PATH = "/World/actors/usb"
_SLOT_PATH = "/World/actors/slot"
_PHASE_ORDER = (
    "PREGRASP",
    "DESCEND",
    "CLOSE",
    "LIFT",
    "CARRY",
    "ALIGN",
    "CORRECT_1",
    "CORRECT_2",
    "INSERT",
    "OPEN",
    "RETRACT",
)
_PHASE_KINDS = (
    "_UsbMove",
    "_UsbMove",
    "CloseTo",
    "_UsbMove",
    "_UsbMove",
    "_UsbMove",
    "_UsbMove",
    "_UsbMove",
    "_UsbMove",
    "OpenGripper",
    "_UsbMove",
)
_FACE_DOWN = (1.0, 0.0, 0.0, 0.0)


def _make_world() -> FakeWorld:
    def on_gripper(world: FakeWorld, qpos: float, _prev: float) -> None:
        if abs(qpos) < 1e-12:
            world.holding = True
        elif abs(qpos - 0.039) < 1e-12:
            world.holding = False

    def on_move(world: FakeWorld, pos: Pose3D, _quat: QuatXYZW) -> None:
        if world.holding:
            (ux, uy, uz), uq = world.poses[_USB_PATH]
            world.poses[_USB_PATH] = (
                (
                    ux + pos[0] - world.prev_ee[0],
                    uy + pos[1] - world.prev_ee[1],
                    uz + pos[2] - world.prev_ee[2],
                ),
                uq,
            )

    return FakeWorld(
        poses={
            _USB_PATH: (_USB_START, (0.0, 0.0, 0.0, 1.0)),
            _SLOT_PATH: (_SLOT, (0.0, 0.0, 0.0, 1.0)),
        },
        tool=_TOOL,
        open_qpos=0.039,
        close_qpos=0.0,
        init_qpos=0.02,
        ee_pos=(0.4, 0.0, 0.25),
        ee_quat=(0.0, 0.0, 0.0, 1.0),
        on_gripper=on_gripper,
        on_move=on_move,
    )


class InsertUsbRandomizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = TASKS["insert_USB"]
        self.actors = {actor.prim_path: actor for actor in self.task.actors}

    def test_start_and_target_slots_are_static_fixtures(self) -> None:
        self.assertFalse(self.actors["/World/actors/slot"].dynamic)
        self.assertFalse(self.actors["/World/actors/start_slot"].dynamic)

    def test_usb_starts_with_clearance_above_start_support(self) -> None:
        start_z = self.actors["/World/actors/start_slot"].pos[2]
        bottom_center, bottom_half = _START_SUPPORT_BOXES[-1]
        support_top = start_z + bottom_center[2] + bottom_half[2]
        usb_tip = self.actors["/World/actors/usb"].pos[2]
        self.assertGreaterEqual(usb_tip - support_top, 0.001)

    def test_seed_is_deterministic_and_instruction_is_preserved(self) -> None:
        first = self.task.setup(7)
        second = self.task.setup(7)
        self.assertEqual(first, second)
        self.assertEqual(first.seed, 7)
        self.assertEqual(first.instruction, self.task.instruction)
        self.assertNotEqual(first.actor_poses, self.task.setup(8).actor_poses)

    def test_slot_xy_bounds_and_nominal_z_quat(self) -> None:
        dr = self.task.setup(0)
        for leaf in ("start_slot", "slot"):
            path = f"/World/actors/{leaf}"
            pose = dr.actor_poses[path]
            nominal = self.actors[path]
            self.assertGreaterEqual(pose.position[0], nominal.pos[0] - 0.030)
            self.assertLessEqual(pose.position[0], nominal.pos[0] + 0.030)
            self.assertGreaterEqual(pose.position[1], nominal.pos[1] - 0.030)
            self.assertLessEqual(pose.position[1], nominal.pos[1] + 0.030)
            self.assertEqual(pose.position[2], nominal.pos[2])
            self.assertEqual(pose.quaternion_xyzw, nominal.rot)

    def test_usb_follows_start_slot_without_independent_sampling(self) -> None:
        dr = self.task.setup(3)
        start = dr.actor_poses["/World/actors/start_slot"]
        usb = dr.actor_poses["/World/actors/usb"]
        nominal_start = self.actors["/World/actors/start_slot"]
        nominal_usb = self.actors["/World/actors/usb"]
        self.assertAlmostEqual(
            usb.position[0] - start.position[0],
            nominal_usb.pos[0] - nominal_start.pos[0],
        )
        self.assertAlmostEqual(
            usb.position[1] - start.position[1],
            nominal_usb.pos[1] - nominal_start.pos[1],
        )
        self.assertEqual(usb.position[2], nominal_usb.pos[2])
        self.assertEqual(usb.quaternion_xyzw, nominal_usb.rot)

    def test_metadata_is_flat_and_contains_actor_pose(self) -> None:
        dr = self.task.setup(1)
        meta = dr.to_metadata()
        self.assertEqual(dr.expert_params, {})
        self.assertEqual(meta["dr.version"], "insert_USB.scene_pose.v1")
        self.assertAlmostEqual(float(meta["dr.slot_xy_half_m"]), 0.030)
        self.assertIn("actor.start_slot.pos_x", meta)
        self.assertIn("actor.start_slot.quat_w", meta)
        self.assertTrue(
            all(isinstance(value, (float, str)) for value in meta.values())
        )


class InsertUsbGraspTargetTests(unittest.TestCase):
    def test_target_puts_pad_midpoint_at_grasp_point(self) -> None:
        grasp = (0.4, -0.01, 0.05)
        target = _grasp_target(_TOOL, _FACE_DOWN, *grasp)
        for got, want in zip(
            tool_center(target, _FACE_DOWN, _TOOL), grasp, strict=True
        ):
            self.assertAlmostEqual(got, want, places=12)

    def test_clearance_only_lifts_the_target(self) -> None:
        base = _grasp_target(_TOOL, _FACE_DOWN, 0.4, 0.0, 0.05)
        lifted = _grasp_target(
            _TOOL, _FACE_DOWN, 0.4, 0.0, 0.05, clearance=0.01
        )
        self.assertAlmostEqual(lifted[2] - base[2], 0.01, places=12)
        self.assertAlmostEqual(lifted[0], base[0], places=12)
        self.assertAlmostEqual(lifted[1], base[1], places=12)


class InsertUsbPolicyTests(unittest.TestCase):
    def _run(self) -> tuple[FakeWorld, list[str], dict[str, Action], _UsbPolicy]:
        policy = InsertUsb.expert(InsertUsb)
        assert isinstance(policy, _UsbPolicy)
        world = _make_world()
        phases: list[str] = []
        last_action: dict[str, Action] = {}
        phase = ""
        for _ in range(4096):
            action = policy.step(cast(Any, world))
            if action is None:
                break
            assert policy.steps is not None
            self.assertLess(policy.steps.index, len(_PHASE_ORDER))
            phase = _PHASE_ORDER[policy.steps.index]
            if not phases or phases[-1] != phase:
                phases.append(phase)
            last_action[phase] = action
            self.assertEqual(len(action.ee_pos), 3)
            self.assertEqual(len(action.ee_quat), 4)
            world.apply(action)
        else:
            self.fail("policy did not terminate within 4096 ticks")
        self.assertEqual(phase, "RETRACT")
        assert policy.steps is not None
        self.assertEqual(policy.steps.index, len(policy.steps))
        return world, phases, last_action, policy

    def test_phase_order_and_representative_targets(self) -> None:
        world, phases, last, policy = self._run()
        self.assertEqual(tuple(phases), _PHASE_ORDER)
        assert policy.steps is not None
        steps = tuple(policy.steps)
        self.assertEqual(tuple(type(step).__name__ for step in steps), _PHASE_KINDS)
        self.assertIsInstance(steps[2], CloseTo)
        self.assertIsInstance(steps[9], OpenGripper)

        grasp_z = _USB_START[2] + _GRASP_HEIGHT
        quat = world.arm.quat
        descend = _grasp_target(_TOOL, quat, _USB_START[0], _USB_START[1], grasp_z)
        hover = _grasp_target(
            _TOOL,
            quat,
            _USB_START[0],
            _USB_START[1],
            grasp_z,
            clearance=_APPROACH_CLEARANCE,
        )
        lift = _grasp_target(
            _TOOL, quat, _USB_START[0], _USB_START[1], grasp_z + _LIFT_HEIGHT
        )
        carry = _grasp_target(
            _TOOL,
            quat,
            _SLOT[0],
            _SLOT[1],
            _SLOT[2] + _SLOT_HEIGHT + _GRASP_HEIGHT,
            clearance=_APPROACH_CLEARANCE,
        )
        align = _grasp_target(
            _TOOL,
            quat,
            _SLOT[0],
            _SLOT[1],
            _SLOT[2] + _SLOT_HEIGHT + _GRASP_HEIGHT,
        )

        self.assertAlmostEqual(last["PREGRASP"].ee_pos[2], hover[2], places=9)
        self.assertAlmostEqual(last["DESCEND"].ee_pos[2], descend[2], places=9)
        self.assertAlmostEqual(
            last["CLOSE"].gripper_qpos,
            pad_close_q(_TOOL, cast(float, _USB.span_m), _GRASP_OVERTRAVEL),
            places=12,
        )
        self.assertAlmostEqual(last["LIFT"].ee_pos[2], lift[2], places=9)
        self.assertAlmostEqual(last["CARRY"].ee_pos[0], carry[0], places=9)
        self.assertAlmostEqual(last["ALIGN"].ee_pos[2], align[2], places=9)
        self.assertLess(last["INSERT"].ee_pos[2], last["ALIGN"].ee_pos[2])
        self.assertAlmostEqual(last["OPEN"].gripper_qpos, 0.039, places=12)
        self.assertAlmostEqual(last["RETRACT"].ee_pos[2], _EE_RETRACT_Z, places=9)

        (ux, uy, uz), _ = world.object_pose(_USB_PATH)
        self.assertAlmostEqual(ux, _SLOT[0], places=9)
        self.assertAlmostEqual(uy, _SLOT[1], places=9)
        self.assertAlmostEqual(uz, _SLOT[2] + _INSERT_Z, places=9)

    def test_done_is_sticky_and_stops_emitting(self) -> None:
        world, _, _, policy = self._run()
        with self.assertRaisesRegex(RuntimeError, "already finished"):
            policy.step(cast(Any, world))
        with self.assertRaisesRegex(RuntimeError, "already finished"):
            policy.step(cast(Any, world))


class InsertUsbSuccessGeneratorTests(unittest.TestCase):
    def test_success_iterator_reads_live_world_across_ticks(self) -> None:
        self.assertTrue(inspect.isgeneratorfunction(InsertUsb.success))
        world = _make_world()
        verdicts = InsertUsb.success(context_for(cast(Any, world), InsertUsb))
        self.assertFalse(next(verdicts))

        usb_quat = world.poses[_USB_PATH][1]
        world.poses[_USB_PATH] = (
            (_SLOT[0], _SLOT[1], _SLOT[2] + _INSERT_Z),
            usb_quat,
        )
        world.arm.pos = (_SLOT[0], _SLOT[1], _EE_RETRACT_Z)
        self.assertTrue(next(verdicts))

        world.arm.pos = (_SLOT[0], _SLOT[1], _SLOT[2])
        self.assertFalse(next(verdicts))
        world.arm.pos = (_SLOT[0], _SLOT[1], _EE_RETRACT_Z)

        world.poses[_USB_PATH] = (
            (_SLOT[0] + 0.01, _SLOT[1], _SLOT[2] + _INSERT_Z),
            usb_quat,
        )
        self.assertFalse(next(verdicts))


if __name__ == "__main__":
    unittest.main()

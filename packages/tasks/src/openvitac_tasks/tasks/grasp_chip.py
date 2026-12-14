"""GC (paper abbreviation): grasp a fragile potato chip and place it on a serving plate.

The intact chip is a dynamic UIPC affine body monitored for both ABD von Mises
squeeze strain (``>= 0.0008``) and flight-to-support downward impact speed
(``>= 0.09 m/s``). Exceeding either limit swaps the intact chip for six live UIPC
ABD shards inside ``UipcScene`` while running 90 passive aftermath steps before
terminating as failure.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator

from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    Actor,
    ActorPose,
    CameraSpec,
    FractureSpec,
    PinholeIntrinsics,
    Quat,
    Vec3,
)

from ..base import EpisodeRandomization, Task
from ..context import TaskContext
from ..expert import Action
from ..motion import align_pad_to_face, tool_center
from ..policy import Policy
from ..steps import Command, Sequence

_HEAD_CAM_QUAT_XYZW: Quat = (0.206402, 0.206402, 0.676210, 0.676210)

_INITIAL_JOINT_POS: dict[str, float] = {
    "panda_joint1": -0.010809095,
    "panda_joint2": 0.096037410,
    "panda_joint3": 0.000734462,
    "panda_joint4": -2.433035851,
    "panda_joint5": 0.035354517,
    "panda_joint6": 2.500859022,
    "panda_joint7": 0.741,
}

_TABLE_TOP_Z = 0.0025
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.35, 0.35, 0.0012))

_CHIP_BASE_YAW = -0.5 * math.pi
_CHIP_NOMINAL_POS: Vec3 = (0.475, -0.075, 0.0035)
_CHIP_XY_NOISE_M = 0.030
_CHIP_YAW_NOISE_RAD = math.radians(18.0)

_TRAY_NOMINAL_POS: Vec3 = (0.555, 0.155, _TABLE_TOP_Z + 0.0004)
_TRAY_XY_NOISE_M = 0.030
_TRAY_Z_NOISE_M = 0.015
_TRAY_FLOOR_OFFSET_M = 0.006

_PARK_POS: Vec3 = (0.46, -1.10, 0.45)
_FRACTURE_STRAIN = 0.0008
_CRITICAL_IMPACT_SPEED_MPS = 0.09
_TARGET_GRIP_STRAIN = 0.00022

_GRASP_DZ = 0.019
_LIFT_DZ = 0.080
_PRE_PLACE_CLEARANCE_M = 0.012
_TOUCHDOWN_STEP_M = 0.00010
_TOUCHDOWN_MAX_DESCENT_M = 0.024
_TOUCHDOWN_GAP_M = 0.00035
_TOUCHDOWN_HOLD_TICKS = 15
_MIN_GAP_M = 0.056
_SLOW_GAP_THRESHOLD_M = 0.0675
_FAST_GAP_STEP_M = 0.0004
_CONTACT_GAP_STEP_M = 0.000025
_HOLD_TICKS = 24
_LANDED_TICKS = 5


def _quat_z(yaw_rad: float) -> Quat:
    half = 0.5 * yaw_rad
    return (0.0, 0.0, math.sin(half), math.cos(half))


_SHARD_PRIMS = tuple(f"/World/actors/chip_shard_{i}" for i in range(6))

_PLATE = Actor(
    "plate.usda",
    "/World/plate",
    pos=(0.5, 0.0, 0.0),
    dynamic=False,
    uipc_fixed_boxes=(_TABLE_SUPPORT_BOX,),
    authority="physx",
    name="plate",
)
_DECORATION = Actor(
    "grasp_chip/chip_kitchen_decoration.usda",
    "/World/actors/kitchen_decoration",
    pos=(0.475, -0.075, _TABLE_TOP_Z),
    dynamic=False,
    authority="physx",
    name="kitchen_decoration",
)
_TRAY = Actor(
    "grasp_chip/chip_serving_plate_visual.usda",
    "/World/actors/tray",
    pos=_TRAY_NOMINAL_POS,
    dynamic=False,
    authority="physx",
    uipc_fixed_mesh="grasp_chip/chip_landing_tray_tet.npz",
    name="tray",
)
_CHIP = Actor(
    "grasp_chip/chip_curved_medium_visual.usda",
    "/World/actors/chip",
    pos=_CHIP_NOMINAL_POS,
    rot=_quat_z(_CHIP_BASE_YAW),
    authority="uipc",
    contact_object=True,
    tactile_mesh="grasp_chip/chip_curved_medium_tet.npz",
    density=1000.0,
    kappa_mpa=150.0,
    fracture=FractureSpec(
        shard_prims=_SHARD_PRIMS,
        fracture_strain=_FRACTURE_STRAIN,
        critical_impact_speed_mps=_CRITICAL_IMPACT_SPEED_MPS,
        park_pos=_PARK_POS,
    ),
    name="chip",
    span_m=0.064,
)
_SHARDS = tuple(
    Actor(
        f"grasp_chip/chip_curved_shard_{i}_visual.usda",
        f"/World/actors/chip_shard_{i}",
        pos=(_PARK_POS[0], _PARK_POS[1] - 0.08 * i, _PARK_POS[2]),
        authority="uipc",
        tactile_mesh=f"grasp_chip/chip_curved_shard_{i}_tet.npz",
        density=1000.0,
        kappa_mpa=150.0,
        name=f"chip_shard_{i}",
    )
    for i in range(6)
)


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample XY + yaw on the chip and XY + Z height on the serving plate."""
    rng = random.Random(seed)
    chip_dx = rng.uniform(-_CHIP_XY_NOISE_M, _CHIP_XY_NOISE_M)
    chip_dy = rng.uniform(-_CHIP_XY_NOISE_M, _CHIP_XY_NOISE_M)
    chip_yaw_jitter = rng.uniform(-_CHIP_YAW_NOISE_RAD, _CHIP_YAW_NOISE_RAD)
    chip_yaw = _CHIP_BASE_YAW + chip_yaw_jitter
    chip_pos: Vec3 = (
        _CHIP_NOMINAL_POS[0] + chip_dx,
        _CHIP_NOMINAL_POS[1] + chip_dy,
        _CHIP_NOMINAL_POS[2],
    )
    chip_rot = _quat_z(chip_yaw)

    tray_dx = rng.uniform(-_TRAY_XY_NOISE_M, _TRAY_XY_NOISE_M)
    tray_dy = rng.uniform(-_TRAY_XY_NOISE_M, _TRAY_XY_NOISE_M)
    tray_dz = rng.uniform(0.0, _TRAY_Z_NOISE_M)
    tray_pos: Vec3 = (
        _TRAY_NOMINAL_POS[0] + tray_dx,
        _TRAY_NOMINAL_POS[1] + tray_dy,
        _TRAY_NOMINAL_POS[2] + tray_dz,
    )
    return EpisodeRandomization(
        seed=seed,
        instruction=task.instruction,
        actor_poses={
            _CHIP.prim_path: ActorPose(chip_pos, chip_rot),
            _TRAY.prim_path: ActorPose(tray_pos, (0.0, 0.0, 0.0, 1.0)),
        },
        contact_object=_CHIP.prim_path,
        metadata={
            "chip_x": float(chip_pos[0]),
            "chip_y": float(chip_pos[1]),
            "chip_yaw_rad": float(chip_yaw),
            "tray_x": float(tray_pos[0]),
            "tray_y": float(tray_pos[1]),
            "tray_z": float(tray_pos[2]),
        },
    )


class _GentleChipClose:
    """Close jaws in pad-gap space until chip squeeze strain signals secure contact."""

    def __init__(self, *, hold_ticks: int = _HOLD_TICKS) -> None:
        if hold_ticks < 0:
            raise ValueError(f"hold_ticks must be non-negative, got {hold_ticks}")
        self.hold_ticks = hold_ticks
        self.finished = False
        self._gap: float | None = None
        self._hold_left: int | None = None

    def step(self, ctx: TaskContext, cmd: Command) -> Action | None:
        if self.finished:
            raise RuntimeError("gentle chip close already finished")
        if self._gap is None:
            self._gap = ctx.tool.pad_gap(cmd.gripper_qpos)
        if self._hold_left is None:
            if ctx.strain(_CHIP) >= _TARGET_GRIP_STRAIN or self._gap <= _MIN_GAP_M:
                live_gap = ctx.tool.pad_gap(ctx.arm.gripper.joint_pos())
                self._gap = max(self._gap, live_gap)
                self._hold_left = self.hold_ticks
            else:
                step_gap = (
                    _FAST_GAP_STEP_M
                    if self._gap > _SLOW_GAP_THRESHOLD_M
                    else _CONTACT_GAP_STEP_M
                )
                self._gap = max(_MIN_GAP_M, self._gap - step_gap)
                return Action(
                    cmd.ee_pos,
                    cmd.ee_quat,
                    ctx.tool.finger_command_for_gap(self._gap),
                )
        if self._hold_left <= 0:
            self.finished = True
            return None
        self._hold_left -= 1
        return Action(
            cmd.ee_pos,
            cmd.ee_quat,
            ctx.tool.finger_command_for_gap(self._gap),
        )


class _SoftTouchdown:
    """Lower the held chip at 12 mm/s until it gently kisses the serving plate."""

    def __init__(
        self,
        *,
        step_m: float = _TOUCHDOWN_STEP_M,
        max_descent_m: float = _TOUCHDOWN_MAX_DESCENT_M,
        hold_ticks: int = _TOUCHDOWN_HOLD_TICKS,
    ) -> None:
        self.step_m = step_m
        self.max_descent_m = max_descent_m
        self.hold_ticks = hold_ticks
        self.finished = False
        self._ee_pos: Vec3 | None = None
        self._baseline_strain = 0.0
        self._descended = 0.0
        self._hold_left: int | None = None

    def step(self, ctx: TaskContext, cmd: Command) -> Action | None:
        if self.finished:
            raise RuntimeError("soft touchdown already finished")
        if self._ee_pos is None:
            self._ee_pos = cmd.ee_pos
            self._baseline_strain = ctx.strain(_CHIP)
        if self._hold_left is None:
            chip_z = ctx.pose(_CHIP)[0][2]
            tray_floor_z = ctx.pose(_TRAY)[0][2] + _TRAY_FLOOR_OFFSET_M
            strain = ctx.strain(_CHIP)
            if (
                chip_z - tray_floor_z <= _TOUCHDOWN_GAP_M
                or strain >= max(0.00045, self._baseline_strain + 0.00018)
                or self._descended >= self.max_descent_m
            ):
                live_ee_z = ctx.arm.ee_pose()[0][2]
                self._ee_pos = (
                    self._ee_pos[0],
                    self._ee_pos[1],
                    max(self._ee_pos[2], live_ee_z),
                )
                self._hold_left = self.hold_ticks
            else:
                self._descended += self.step_m
                self._ee_pos = (
                    self._ee_pos[0],
                    self._ee_pos[1],
                    self._ee_pos[2] - self.step_m,
                )
                return Action(self._ee_pos, cmd.ee_quat, cmd.gripper_qpos)
        if self._hold_left <= 0:
            self.finished = True
            return None
        self._hold_left -= 1
        return Action(self._ee_pos, cmd.ee_quat, cmd.gripper_qpos)


class _GraspChipPolicy(Policy):
    """Align jaws to the chip rim, close by strain, transport gently, and release."""

    def plan(self, ctx: TaskContext) -> Sequence:
        _, quat = ctx.arm.ee_pose()
        quat = align_pad_to_face(ctx.tool, quat, (0.0, 1.0, 0.0))

        grasp = ctx.track(_CHIP, dz=_GRASP_DZ)
        lift = ctx.track(_CHIP, dz=_GRASP_DZ + _LIFT_DZ)
        tray_pos, _ = ctx.pose(_TRAY)
        tray_floor_z = tray_pos[2] + _TRAY_FLOOR_OFFSET_M
        place_ref: Vec3 = (tray_pos[0], tray_pos[1], tray_floor_z + _GRASP_DZ)
        pre_place: Vec3 = (
            tray_pos[0],
            tray_pos[1],
            tray_floor_z + _GRASP_DZ + _PRE_PLACE_CLEARANCE_M,
        )

        return Sequence(
            ctx.open_gripper(hold_ticks=15, ramp_ticks=15),
            ctx.move_tool_to(grasp, quat, clearance=0.075, ticks=90),
            ctx.move_tool_to(grasp, quat, ticks=80),
            _GentleChipClose(hold_ticks=_HOLD_TICKS),
            ctx.move_tool_to(lift, quat, ticks=90),
            ctx.move_tool_to(place_ref, quat, clearance=0.075, ticks=110),
            ctx.move_tool_to(pre_place, quat, ticks=70),
            _SoftTouchdown(),
            ctx.open_gripper(hold_ticks=35, ramp_ticks=45),
            ctx.move_tool_to(place_ref, quat, clearance=0.065, ticks=60),
        )


def _gripper_open_fraction(ctx: TaskContext) -> float:
    gripper = ctx.arm.gripper
    open_gap = ctx.tool.pad_gap(gripper.open_qpos)
    closed_gap = ctx.tool.pad_gap(gripper.close_qpos)
    span = open_gap - closed_gap
    if span <= 1e-9:
        return 0.0
    return (ctx.tool.pad_gap(gripper.joint_pos()) - closed_gap) / span


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Chip rests intact inside the serving plate for 5 ticks after gentle release."""
    failed = False
    landed_ticks = 0
    while True:
        if ctx.fractured(_CHIP):
            failed = True
        if failed:
            landed_ticks = 0
            yield False
            continue
        chip_pos, _ = ctx.pose(_CHIP)
        tray_pos, _ = ctx.pose(_TRAY)
        in_tray = (
            ((chip_pos[0] - tray_pos[0]) / 0.056) ** 2
            + ((chip_pos[1] - tray_pos[1]) / 0.047) ** 2
        ) <= 1.0
        on_floor = abs(chip_pos[2] - (tray_pos[2] + _TRAY_FLOOR_OFFSET_M)) <= 0.006
        released = _gripper_open_fraction(ctx) >= 0.50
        tc_z = tool_center(*ctx.arm.ee_pose(), ctx.tool)[2]
        withdrawn = tc_z >= tray_pos[2] + 0.040
        if in_tray and on_floor and released and withdrawn:
            landed_ticks += 1
        else:
            landed_ticks = 0
        yield landed_ticks >= _LANDED_TICKS


GraspChip = Task(
    name="grasp_chip",
    embodiment=FRANKA_PANDA_GSMINI,
    cameras=(
        CameraSpec(
            prim_path="/World/Camera",
            role="head",
            width=480,
            height=270,
            pos=(0.88, -0.03, 0.36),
            rot=_HEAD_CAM_QUAT_XYZW,
            intrinsics=PinholeIntrinsics(
                focal_length=2.1,
                focus_distance=0.7,
                horizontal_aperture=3.0,
                clipping_range=(0.08, 100.0),
            ),
        ),
    ),
    actors=(
        _PLATE,
        _DECORATION,
        _TRAY,
        _CHIP,
        *_SHARDS,
    ),
    joint_pos=_INITIAL_JOINT_POS,
    instruction=(
        "Gently pick up the fragile potato chip and place it intact onto the "
        "serving plate."
    ),
    expert=_GraspChipPolicy,
    success=_success,
    timeout_s=25.0,
    randomizer=_randomize,
)

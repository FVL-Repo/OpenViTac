"""GA (paper abbreviation): pick up the red gear, assemble it on the base, and turn
the pair. The base is a fixed fixture and the blue gear rides a revolute joint; the
red gear stays a free rigid body until assembly. Gears mesh at a 0.074 m centre
distance with the blue gear authored 6 deg out of phase.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator

from openvitac_spec import (
    FRANKA_ROBOTIQ_XENSE,
    Actor,
    ActorPose,
    CameraSpec,
    PinholeIntrinsics,
    Quat,
    RevoluteJoint,
    Vec3,
)

from ..base import EpisodeRandomization, Task
from ..context import TaskContext
from ..expert import Action
from ..motion import align_pad_to_face, ee_for_tool_center, quat_mul
from ..policy import Policy
from ..steps import Sequence

_HEAD_CAM_QUAT_XYZW = (0.310977, 0.562556, 0.670428, 0.370608)

# Assembly geometry: base centre x=0.45, gears centred +/-0.037 about it.
_GEAR_CENTER_DISTANCE = 0.074
_GEAR_PHASE_OFFSET_DEG = 6.0
_BLUE_GEAR_ROT_XYZW = (
    0.0,
    0.0,
    math.sin(math.radians(_GEAR_PHASE_OFFSET_DEG) / 2),
    math.cos(math.radians(_GEAR_PHASE_OFFSET_DEG) / 2),
)
_BASE_POS = (0.45, 0.0, 0.002)
# Base sits on the 2.5 mm table top; both gears spawn 1.5 mm above table/base.
_RED_GEAR_PICK_POS = (0.45, -0.13, 0.004)
_RED_GEAR_ASSEMBLY_POS = (0.45 - _GEAR_CENTER_DISTANCE * 0.5, 0.0, 0.010)
_BLUE_GEAR_POS = (0.45 + _GEAR_CENTER_DISTANCE * 0.5, 0.0, 0.010)
# Blue gear centre in the base frame; the joint frame is its shaft.
_BLUE_GEAR_JOINT_POS = (0.037, 0.0, 0.008)
_GEAR_JOINT_DAMPING = 0.01  # quells free-spin jitter without resisting the turn

# Fixed UIPC supports mirror the table (top at world 2.5 mm), base shoulder
# pad (world 8.7 mm, leaving 1.3 mm clearance below gears at z=10 mm), and
# left centering pin inside the 7.075 mm gear bore.
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.3, 0.3, 0.0012))
_BASE_SLAB_BOX = ((0.0, 0.0, 0.0046), (0.080, 0.050, 0.0021))
_LEFT_SHAFT_PIN_BOX = ((-0.037, 0.0, 0.01675), (0.0045, 0.0045, 0.00975))
_GEAR_DENSITY = 500.0

_PICK_XY_NOISE = 0.010
# Teeth occupy z in [0, 10] mm and the 30 mm hub spans z in [10, 30] mm.
# 26 mm places the Xense pads (+/-14.68 mm) over [11.32, 40.68] mm, clearing the
# teeth disk while gripping 18.7 mm of the hub.
_GRASP_HEIGHT = 0.026
_GRASP_OVERTRAVEL = 0.001
_PRE_GRASP_CLEARANCE = 0.08
_LIFT_HEIGHT = 0.045
_CARRY_CLEARANCE = 0.055
_PRE_ALIGN_CLEARANCE = 0.025
_RETRACT_CLEARANCE = 0.06
_TURN_RAD = math.radians(50.0)
_TURN_TICKS = 120
_TURN_SETTLE_TICKS = 40
_SUCCESS_MIN_ROTATION_RAD = math.radians(30.0)
_SUCCESS_XY_TOLERANCE = 0.01
_SUCCESS_Z_TOLERANCE = 0.005

_PLATE = Actor(
    "plate.usda",
    "/World/plate",
    pos=(0.5, 0.0, 0.0),
    dynamic=False,
    uipc_fixed_boxes=(_TABLE_SUPPORT_BOX,),
    authority="physx",
    name="plate",
)
# Static base holds fixed UIPC support geometry and anchors the blue gear joint.
_BASE = Actor(
    "gear_assembly/gear_pair_base.usd",
    "/World/actors/base",
    pos=_BASE_POS,
    dynamic=False,
    uipc_fixed_boxes=(_BASE_SLAB_BOX, _LEFT_SHAFT_PIN_BOX),
    authority="physx",
    name="base",
)
_RED_GEAR = Actor(
    "gear_assembly/gear_pair_red.usd",
    "/World/actors/red_gear",
    pos=_RED_GEAR_PICK_POS,
    authority="uipc",
    contact_object=True,
    tactile_mesh="gear_assembly/gear_tet.npz",
    density=_GEAR_DENSITY,
    name="red_gear",
    span_m=0.0300,
)
_BLUE_GEAR = Actor(
    "gear_assembly/gear_pair_blue.usd",
    "/World/actors/blue_gear",
    pos=_BLUE_GEAR_POS,
    rot=_BLUE_GEAR_ROT_XYZW,
    authority="uipc",
    tactile_mesh="gear_assembly/gear_tet.npz",
    density=_GEAR_DENSITY,
    name="blue_gear",
)


def _world_z_turn(base_quat: Quat, angle_rad: float) -> Quat:
    """Rotate ``base_quat`` around the world +Z axis by ``angle_rad``."""
    half = 0.5 * angle_rad
    yaw_q: Quat = (0.0, 0.0, math.sin(half), math.cos(half))
    return quat_mul(yaw_q, base_quat)


class _TurnTool:
    """Smoothly rotate ``tool_center`` around world +Z at ``target``, then settle."""

    def __init__(
        self,
        target: Vec3,
        start_quat: Quat,
        angle_rad: float,
        *,
        ticks: int = _TURN_TICKS,
        settle_ticks: int = _TURN_SETTLE_TICKS,
    ) -> None:
        if ticks < 1:
            raise ValueError(f"ticks must be >= 1, got {ticks}")
        if settle_ticks < 0:
            raise ValueError(f"settle_ticks must be >= 0, got {settle_ticks}")
        self.target = target
        self.start_quat = start_quat
        self.angle_rad = angle_rad
        self.ticks = ticks
        self.settle_ticks = settle_ticks
        self.finished = False
        self._tick = 0
        self._settle_left = settle_ticks

    def step(self, ctx: TaskContext, cmd) -> Action | None:
        if self.finished:
            raise RuntimeError("turn already finished")
        if self._tick < self.ticks:
            self._tick += 1
            quat = _world_z_turn(
                self.start_quat, self.angle_rad * (self._tick / self.ticks)
            )
            ee_pos = ee_for_tool_center(self.target, quat, ctx.tool)
            return Action(ee_pos, quat, cmd.gripper_qpos)
        if self._settle_left > 0:
            self._settle_left -= 1
            end_quat = _world_z_turn(self.start_quat, self.angle_rad)
            ee_pos = ee_for_tool_center(self.target, end_quat, ctx.tool)
            return Action(ee_pos, end_quat, cmd.gripper_qpos)
        self.finished = True
        return None


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample bounded XY jitter on the red gear pick pose."""
    rng = random.Random(seed)
    dx = rng.uniform(-_PICK_XY_NOISE, _PICK_XY_NOISE)
    dy = rng.uniform(-_PICK_XY_NOISE, _PICK_XY_NOISE)
    pick_pos = (
        _RED_GEAR_PICK_POS[0] + dx,
        _RED_GEAR_PICK_POS[1] + dy,
        _RED_GEAR_PICK_POS[2],
    )
    return EpisodeRandomization(
        seed=seed,
        instruction=task.instruction,
        actor_poses={
            _RED_GEAR.prim_path: ActorPose(pick_pos, (0.0, 0.0, 0.0, 1.0)),
        },
        contact_object=_RED_GEAR.prim_path,
        metadata={
            "red_gear_pick_x": float(pick_pos[0]),
            "red_gear_pick_y": float(pick_pos[1]),
        },
    )


class _GearPolicy(Policy):
    """Pick the red gear by its hub, seat it on the base shaft, and turn the pair."""

    def plan(self, ctx: TaskContext) -> Sequence:
        """Square pads to the hub axis, assemble onto the shaft, rotate, release."""
        _, quat = ctx.arm.ee_pose()
        quat = align_pad_to_face(ctx.tool, quat, (0.0, 1.0, 0.0))

        grasp = ctx.track(_RED_GEAR, dz=_GRASP_HEIGHT)
        lift = ctx.track(_RED_GEAR, dz=_GRASP_HEIGHT + _LIFT_HEIGHT)
        insert = (
            _RED_GEAR_ASSEMBLY_POS[0],
            _RED_GEAR_ASSEMBLY_POS[1],
            _RED_GEAR_ASSEMBLY_POS[2] + _GRASP_HEIGHT,
        )
        end_quat = _world_z_turn(quat, _TURN_RAD)

        return Sequence(
            ctx.move_tool_to(  # PREGRASP
                grasp, quat, clearance=_PRE_GRASP_CLEARANCE, ticks=100
            ),
            ctx.move_tool_to(grasp, quat, ticks=80),  # DESCEND
            ctx.close_onto(  # CLOSE
                _RED_GEAR, overtravel=_GRASP_OVERTRAVEL, hold_ticks=60
            ),
            ctx.move_tool_to(lift, quat, ticks=80),  # LIFT
            ctx.move_tool_to(  # CARRY
                insert, quat, clearance=_CARRY_CLEARANCE, ticks=100
            ),
            ctx.move_tool_to(  # PRE_ALIGN
                insert, quat, clearance=_PRE_ALIGN_CLEARANCE, ticks=60
            ),
            ctx.move_tool_to(insert, quat, ticks=80),  # INSERT
            _TurnTool(  # TURN
                insert,
                quat,
                _TURN_RAD,
                ticks=_TURN_TICKS,
                settle_ticks=_TURN_SETTLE_TICKS,
            ),
            ctx.open_gripper(hold_ticks=40),  # OPEN
            ctx.move_tool_to(  # RETRACT
                insert, end_quat, clearance=_RETRACT_CLEARANCE, ticks=60
            ),
        )


def _yaw(quat: Quat) -> float:
    x, y, z, w = quat
    return math.atan2(2.0 * (x * y + z * w), 1.0 - 2.0 * (y * y + z * z))


def _angle_delta(start: float, end: float) -> float:
    return math.atan2(math.sin(end - start), math.cos(end - start))


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Both gears turn >= 30 deg in opposite directions while remaining seated."""
    red_initial: tuple[Vec3, Quat] | None = None
    blue_initial: tuple[Vec3, Quat] | None = None
    while True:
        red_pos, red_quat = ctx.pose(_RED_GEAR)
        blue_pos, blue_quat = ctx.pose(_BLUE_GEAR)
        if red_initial is None:
            red_initial = (red_pos, red_quat)
            blue_initial = (blue_pos, blue_quat)
            yield False
            continue
        assert blue_initial is not None
        red_yaw = _angle_delta(_yaw(red_initial[1]), _yaw(red_quat))
        blue_yaw = _angle_delta(_yaw(blue_initial[1]), _yaw(blue_quat))
        rotation = (
            abs(red_yaw) >= _SUCCESS_MIN_ROTATION_RAD
            and abs(blue_yaw) >= _SUCCESS_MIN_ROTATION_RAD
            and red_yaw * blue_yaw < 0.0
        )
        red_xy = math.hypot(
            red_pos[0] - _RED_GEAR_ASSEMBLY_POS[0],
            red_pos[1] - _RED_GEAR_ASSEMBLY_POS[1],
        )
        red_z = abs(red_pos[2] - _RED_GEAR_ASSEMBLY_POS[2])
        blue_xy = math.hypot(
            blue_pos[0] - blue_initial[0][0],
            blue_pos[1] - blue_initial[0][1],
        )
        position = (
            red_xy <= _SUCCESS_XY_TOLERANCE
            and red_z <= _SUCCESS_Z_TOLERANCE
            and blue_xy <= _SUCCESS_XY_TOLERANCE
        )
        yield rotation and position


GearAssembly = Task(
    name="gear_assembly",
    embodiment=FRANKA_ROBOTIQ_XENSE,
    cameras=(
        CameraSpec(
            prim_path="/World/Camera",
            role="head",
            width=480,
            height=270,
            pos=(0.74, 0.13, 0.15),
            rot=_HEAD_CAM_QUAT_XYZW,
            intrinsics=PinholeIntrinsics(
                focal_length=1.6, focus_distance=1.0, horizontal_aperture=2.4
            ),
        ),
    ),
    actors=(
        _PLATE,
        _BASE,
        _RED_GEAR,
        _BLUE_GEAR,
    ),
    # Static base -> body0 falls to the world; pos is the blue gear's shaft in the
    # base frame. Free spin (no limits), only light damping.
    joints=(
        RevoluteJoint(
            prim_path="/World/joints/blue_gear",
            parent="/World/actors/base",
            child="/World/actors/blue_gear",
            pos=_BLUE_GEAR_JOINT_POS,
            axis="Z",
            limits=None,
            damping=_GEAR_JOINT_DAMPING,
        ),
    ),
    instruction=(
        "Pick up the red gear, assemble it onto the base, and rotate it to turn the "
        "gear pair."
    ),
    expert=_GearPolicy,
    success=_success,
    timeout_s=25.0,
    randomizer=_randomize,
    required_capabilities=frozenset({"adaptive_close", "percent_open"}),
)

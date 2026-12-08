"""In-B v1 (paper abbreviation): insert a block into its matching hole in the
yellow box.

Three blocks share the scene; each episode samples one target and the expert
inserts it into the corresponding hole.  Both published insert-block conditions
use the ``insert_block`` identifier; language-conditioned target selection is
not implemented.  The box is static and hollow:
the block is carried over the hole, lowered through the top plate, released,
and falls to the box floor.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass

from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    Actor,
    ActorPose,
    CameraSpec,
    PinholeIntrinsics,
    gsmini_pair,
)

from ..base import EpisodeRandomization, Task
from ..context import TaskContext
from ..expert import Vec3
from ..motion import align_pad_to_face, quat_rotate
from ..policy import Policy
from ..steps import Sequence

_HEAD_CAM_QUAT_XYZW = (0.362287, 0.344597, 0.596861, 0.627501)

# Geometry from the retired task (asset origins sit at the block/box bottom).
# The box USD uses a triangle-mesh collider (physics:approximation="none"):
# PhysX convex decomposition fills the three through-holes so the block cannot
# enter; the box is static, where a triangle mesh is supported.
# 2.6 mm: the tet-mesh bottom sits 0.1 mm above the UIPC table support top
# (2.5 mm), so the two fixed bodies do not overlap at init; the authored 2 mm
# sank the box 0.5 mm into the table.
_BOX_POS = (0.48, -0.12, 0.0026)
_BOX_SIZE = 0.1500
_BOX_WALL_THICKNESS = 0.0060
_BLOCK_HEIGHT = 0.0400
# +/-15 mm keeps every block pair at least 5 mm apart on each axis in the worst
# draw (the tightest pair, cube/half cylinder, is 80 x 70 mm apart and their
# extents sum to 45 x 34.4 mm); a UIPC body cannot start overlapping another.
_BLOCK_XY_NOISE = 0.015
_GRASP_HEIGHT = _BLOCK_HEIGHT * 0.5
_APPROACH_CLEARANCE = 0.050
# The approach arrives horizontally over a standing 40 mm block; clear its top
# (the pads are taller than that clearance leaves room for, see
# roughness_guided_regrasp) before descending.
_TRANSIT_CLEARANCE = 0.09
# UIPC fixed support for the table (actor-local box; top on the 2.5 mm table).
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.3, 0.3, 0.0012))
_CARRY_BLOCK_Z = 0.200  # block origin above the 152 mm box top
_PRE_INSERT_CLEARANCE = 0.002
_INSERT_DEPTH = 0.010
_RELEASE_RETRACT = 0.060
_TOP_PLATE_UPPER_Z = _BOX_SIZE
_TOP_PLATE_LOWER_Z = _BOX_SIZE - _BOX_WALL_THICKNESS
# USD hole clearances are 1.28..3.00 mm upright (nearest wall from hole_xy is
# 11.88 mm on the half cylinder, nearest other hole edge is 32.0 mm).  10 mm
# absorbs slight entry tilt and fast-drop tick steps while staying inside the
# target hole.
_HOLE_XY_TOL = 0.010
# Measured UIPC resting drift is 0.017 mm over 90 ticks (0.75 s); 1.0 mm sits
# ~60x above settled noise while rejecting bounces, rocking, and slow sliding.
_SETTLE_DISP_M = 0.001
_SETTLE_STEPS = 90
_INNER_X_MIN = -_BOX_SIZE * 0.5 + _BOX_WALL_THICKNESS
_INNER_X_MAX = _BOX_SIZE * 0.5 - _BOX_WALL_THICKNESS
_INNER_Y_MIN = -_BOX_SIZE * 0.5 + _BOX_WALL_THICKNESS
_INNER_Y_MAX = _BOX_SIZE * 0.5 - _BOX_WALL_THICKNESS
# Cavity floor top is 6 mm; a resting block sits on it at z ~ 0.0065 m.
_INNER_Z_MIN = 0.0
# Entire 40 mm block clears the top-plate underside (0.144 m) so a block jammed
# partway in the hole does not count as inside the cavity.
_INNER_Z_MAX = _TOP_PLATE_LOWER_Z - _BLOCK_HEIGHT

# Sim-time mechanism value (not a spec field).
_BLOCK_DENSITY = 1e3

# Nominal arm pose; joint2 carries the initial height lift (-0.104).
_TASK_INITIAL_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.104,
    "panda_joint3": 0.0,
    "panda_joint4": -2.46,
    "panda_joint5": 0.0,
    "panda_joint6": 2.5,
    "panda_joint7": 0.741,
}

_PLATE = Actor(
    "plate.usda",
    "/World/plate",
    pos=(0.5, 0.0, 0.0),
    dynamic=False,
    uipc_fixed_boxes=(_TABLE_SUPPORT_BOX,),
    authority="physx",
    name="plate",
)
# The hollow box needs its through-holes in the collision body, which
# boxes cannot express; the fixed mesh carries them as tets.
_BOX = Actor(
    "insert_block/box_with_holes_yellow.usd",
    "/World/actors/box_with_holes_yellow",
    pos=_BOX_POS,
    dynamic=False,
    uipc_fixed_mesh="insert_block/box_with_holes_yellow_tet.npz",
    authority="physx",
    name="box_with_holes_yellow",
)
# Pad-face widths at the grasp height: cube 40.0 mm; half cylinder 25.0 mm
# (flat face at y=-10.608 mm to the arc apex at +14.392 mm); hexagonal prism
# 31.176 mm across the two grasped flats.  The close law presses 1 mm of gel
# per side, so a blind close would crush the gel on every shape.
_CUBE = Actor(
    "insert_block/block_blue_cube.usd",
    "/World/actors/block_blue_cube",
    pos=(0.45, 0.15, 0.004),
    authority="uipc",
    tactile_mesh="insert_block/block_blue_cube_tet.npz",
    density=_BLOCK_DENSITY,
    name="cube",
    span_m=0.040000,
)
_HALF_CYLINDER = Actor(
    "insert_block/block_blue_half_cylinder.usd",
    "/World/actors/block_blue_half_cylinder",
    pos=(0.37, 0.08, 0.004),
    authority="uipc",
    tactile_mesh="insert_block/block_blue_half_cylinder_tet.npz",
    density=_BLOCK_DENSITY,
    name="half_cylinder",
    span_m=0.025000,
)
_HEXAGON = Actor(
    "insert_block/block_red_hexagonal_prism.usd",
    "/World/actors/block_red_hexagonal_prism",
    pos=(0.36, 0.24, 0.004),
    authority="uipc",
    tactile_mesh="insert_block/block_red_hexagonal_prism_tet.npz",
    density=_BLOCK_DENSITY,
    name="hexagon",
    span_m=0.031176,
)


@dataclass(frozen=True)
class _BlockSpec:
    """What a block needs beyond its :class:`Actor`: how it is named, where it goes."""

    description: str
    hole_xy: tuple[float, float]


_BLOCK_SPECS: dict[Actor, _BlockSpec] = {
    _CUBE: _BlockSpec("blue cube", (-0.035000, 0.030000)),
    _HALF_CYLINDER: _BlockSpec("blue half cylinder", (0.034000, -0.018117)),
    _HEXAGON: _BlockSpec("red hexagonal prism", (-0.026000, -0.036000)),
}
_TARGET_BLOCKS = tuple(_BLOCK_SPECS)


def _target(ctx: TaskContext) -> Actor:
    """Read the sampled target block from the episode setup metadata."""
    key = ctx.param("target_block")
    if not isinstance(key, str):
        raise ValueError(f"unexpected target_block: {key!r}")
    block = ctx.actors.get(key)
    if block not in _BLOCK_SPECS:
        raise ValueError(f"unexpected target_block: {key!r}")
    return block


def _box_to_world(
    xy: tuple[float, float],
    box_pos: tuple[float, float, float],
    box_quat: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Box-local xy (at local z=0) in the world frame."""
    dx, dy, _ = quat_rotate(box_quat, (xy[0], xy[1], 0.0))
    return box_pos[0] + dx, box_pos[1] + dy


def _world_to_box(
    pos: tuple[float, float, float],
    box_pos: tuple[float, float, float],
    box_quat: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """World position in the box frame (inverse of the static box pose)."""
    x, y, z, w = box_quat
    return quat_rotate(
        (-x, -y, -z, w),
        (pos[0] - box_pos[0], pos[1] - box_pos[1], pos[2] - box_pos[2]),
    )


def _align_hand(
    ctx: TaskContext,
    block: Actor,
    hole_xy: tuple[float, float],
    box_pos: tuple[float, float, float],
    box_quat: tuple[float, float, float, float],
    block_z: float,
) -> Vec3:
    """Hand target that puts the held block's origin at ``(hole, block_z)``.

    The grasp can centre the block a few millimetres off the hand axis, so
    null the measured block-to-hand offset against the live hole position.
    """
    (gx, gy, gz), _ = ctx.pose(block)
    (ex, ey, ez), _ = ctx.arm.ee_pose()
    hole_x, hole_y = _box_to_world(hole_xy, box_pos, box_quat)
    return hole_x + (ex - gx), hole_y + (ey - gy), ez + (block_z - gz)


class _BlockPolicy(Policy):
    """Grasp the sampled block, carry it to its hole, release, retract, settle.

    The step sequence spells out the legacy phase order -- PREGRASP, DESCEND,
    CLOSE, LIFT, CARRY, ALIGN, PRE_INSERT, INSERT, OPEN, RETRACT, SETTLE -- with
    the legacy tick budgets, a 40-tick grasp hold and a 60-tick release hold.
    """

    def plan(self, ctx: TaskContext) -> Sequence:
        """Read the target block, square the pads to its face, chain the moves."""
        block = _target(ctx)
        spec = _BLOCK_SPECS[block]
        _, quat = ctx.arm.ee_pose()
        # Parallel the pad plane to the target block's +/-y face; see
        # roughness_classification for the lever-arm rationale.
        _, bquat = ctx.pose(block)
        quat = align_pad_to_face(
            ctx.tool, quat, quat_rotate(bquat, (0.0, 1.0, 0.0))
        )

        # Every goal below is read on the tick its move starts, like the phase
        # machine did -- the block moves under the closing pads and the carry
        # follows it.  ``grasp`` is a *tool-center* point; ``hole`` already is the
        # hand target ``_align_hand`` nulls the grasped block against, like the
        # lift and the retract's own offsets.
        grasp = ctx.track(block, dz=_GRASP_HEIGHT)

        def hole(block_z: float) -> Vec3:
            box_pos, box_quat = ctx.pose(_BOX)
            return _align_hand(ctx, block, spec.hole_xy, box_pos, box_quat, block_z)

        def box_top() -> float:
            return ctx.pose(_BOX)[0][2] + _BOX_SIZE

        def lift() -> Vec3:
            hx, hy, _ = ctx.arm.ee_pose()[0]
            return (hx, hy, hole(_CARRY_BLOCK_Z)[2])

        def carry() -> Vec3:
            return hole(_CARRY_BLOCK_Z)

        def align() -> Vec3:
            return hole(ctx.pose(block)[0][2])

        def pre_insert() -> Vec3:
            return hole(box_top() + _PRE_INSERT_CLEARANCE)

        def insert() -> Vec3:
            return hole(box_top() + _PRE_INSERT_CLEARANCE - _INSERT_DEPTH)

        def retract() -> Vec3:
            rx, ry, rz = ctx.arm.ee_pose()[0]
            return (rx, ry, rz + _RELEASE_RETRACT)

        return Sequence(
            ctx.move_tool_to(  # PREGRASP
                grasp, quat, clearance=_TRANSIT_CLEARANCE, ticks=120
            ),
            ctx.move_tool_to(grasp, quat),  # DESCEND
            ctx.close_onto(block, hold_ticks=40),  # CLOSE
            ctx.move_ee_to(lift, quat, ticks=90),  # LIFT
            ctx.move_ee_to(carry, quat, ticks=150),  # CARRY
            ctx.move_ee_to(align, quat),  # ALIGN
            ctx.move_ee_to(pre_insert, quat, ticks=120),  # PRE_INSERT
            ctx.move_ee_to(insert, quat, ticks=180),  # INSERT
            ctx.open_gripper(hold_ticks=60),  # OPEN
            ctx.move_ee_to(retract, quat),  # RETRACT
            ctx.wait(_SETTLE_STEPS),  # SETTLE
        )


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Target block passed through its matching hole and settled in the cavity.

    States (box-local frame):
    - ``outside`` -> ``above_hole``: aligned over target hole at/above lid top.
    - ``above_hole`` -> ``passed_hole``: descends past lid underside while aligned
      (leaving the hole footprint resets to ``outside``).
    - ``passed_hole``: counts ticks inside the cavity within ``_SETTLE_DISP_M``
      of ``rest_anchor``; exiting above the lid or outside box xy resets.
    """
    block = _target(ctx)
    hole_x, hole_y = _BLOCK_SPECS[block].hole_xy
    state = "outside"
    rest_anchor: Vec3 | None = None
    rest_ticks = 0

    while True:
        block_pos, _ = ctx.pose(block)
        box_pos, box_quat = ctx.pose(_BOX)
        x, y, z = _world_to_box(block_pos, box_pos, box_quat)

        over_hole = math.hypot(x - hole_x, y - hole_y) <= _HOLE_XY_TOL
        in_box_xy = (
            _INNER_X_MIN <= x <= _INNER_X_MAX
            and _INNER_Y_MIN <= y <= _INNER_Y_MAX
        )
        in_cavity = in_box_xy and _INNER_Z_MIN <= z <= _INNER_Z_MAX

        if state == "outside":
            if over_hole and z >= _TOP_PLATE_UPPER_Z:
                state = "above_hole"
        elif state == "above_hole":
            if not over_hole:
                state = "outside"
            elif z <= _TOP_PLATE_LOWER_Z:
                state = "passed_hole"
        else:  # "passed_hole"
            # Anywhere but settled inside the cavity restarts the hold: back
            # above the lid, drifted out of the box, or still up in the hole.
            # over_hole implies in_box_xy, so it alone picks the reset state.
            left = z >= _TOP_PLATE_UPPER_Z or not in_box_xy
            if left or not in_cavity:
                rest_anchor, rest_ticks = None, 0
                if left:
                    state = "above_hole" if over_hole else "outside"
            elif (
                rest_anchor is None
                or math.dist((x, y, z), rest_anchor) > _SETTLE_DISP_M
            ):
                rest_anchor, rest_ticks = (x, y, z), 1
            else:
                rest_ticks += 1

        yield state == "passed_hole" and rest_ticks >= _SETTLE_STEPS


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample the target block and per-block xy offsets.

    The box stays at its nominal pose: static PhysX actors cannot accept
    reset-time pose overrides, and the box is the scene's fixed fixture.
    """
    rng = random.Random(seed)
    target = rng.choice(_TARGET_BLOCKS)
    spec = _BLOCK_SPECS[target]
    poses: dict[str, ActorPose] = {}
    for block in _BLOCK_SPECS:
        poses[block.prim_path] = ActorPose(
            (
                block.pos[0] + rng.uniform(-_BLOCK_XY_NOISE, _BLOCK_XY_NOISE),
                block.pos[1] + rng.uniform(-_BLOCK_XY_NOISE, _BLOCK_XY_NOISE),
                block.pos[2],
            ),
            block.rot,
        )
    return EpisodeRandomization(
        seed=seed,
        instruction=(
            f"Insert the {spec.description} into the matching hole in the "
            "yellow box."
        ),
        actor_poses=poses,
        contact_object=target.prim_path,
        metadata={"target_block": target.id},
    )


InsertBlock = Task(
    name="insert_block",
    embodiment=FRANKA_PANDA_GSMINI,
    sensors=gsmini_pair(streams=("rgb", "depth", "marker_rgb")),
    cameras=(
        CameraSpec(
            prim_path="/World/Camera",
            role="head",
            width=480,
            height=270,
            pos=(0.8, -0.02, 0.26),
            rot=_HEAD_CAM_QUAT_XYZW,
            intrinsics=PinholeIntrinsics(
                focal_length=1.6, focus_distance=1.0, horizontal_aperture=2.4
            ),
        ),
        # Authored in the robot USD; rides the wrist mount.
        CameraSpec(
            prim_path="/World/Robot/WristCamera/Camera",
            role="wrist",
            width=480,
            height=270,
            mount="/World/Robot/WristCamera",
        ),
    ),
    actors=(
        _PLATE,
        _BOX,
        _CUBE,
        _HALF_CYLINDER,
        _HEXAGON,
    ),
    instruction=(
        "Insert the blue half cylinder into the matching hole in the yellow box."
    ),
    expert=_BlockPolicy,
    success=_success,
    randomizer=_randomize,
    joint_pos=_TASK_INITIAL_JOINT_POS,
    required_capabilities=frozenset({"binary_close"}),
)

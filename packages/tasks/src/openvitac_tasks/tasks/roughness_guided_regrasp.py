"""RR (paper abbreviation): find the rough block by touch and place it on the yellow
plate, regrasping when the first block picked is the smooth one.

Both blocks start on the table at x=0.40 (left y=+0.12, right y=-0.12).  ``seed``
samples which side holds the rough block and which side the expert grasps first;
the instruction is always to place the rough block on the yellow plate.
"""
from __future__ import annotations

import random
from collections.abc import Iterator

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
from ..motion import align_pad_to_face, grasp_depth, quat_rotate
from ..policy import Policy
from ..steps import Sequence, Step

_HEAD_CAM_QUAT_XYZW = (0.5, 0.5, 0.5, 0.5)  # 2.x camera offset was WXYZ

# The table top is at 2.5 mm; spawn 1.5 mm above it (UIPC rejects an initial
# overlap with the fixed support body, and PhysX settles the block).
_LEFT_BLOCK_POS = (0.40, 0.12, 0.004)
_RIGHT_BLOCK_POS = (0.40, -0.12, 0.004)
# Park the wrongly grasped block away from the rough block and gripper sweep.
_PARK_BY_SIDE = {
    "left": (0.30, 0.30, 0.004),
    "right": (0.30, -0.30, 0.004),
}
_SIDES = ("left", "right")
_GRASP_HEIGHT = 0.035
# UIPC fixed supports mirror the table and the yellow plate the rough block is
# released onto (box centres/half extents are actor-local metres; the tops sit
# on the authored world z = 2.5 mm table and 8 mm plate, like
# roughness_classification).  The table box is wider than that task's 0.3 m half
# extent because this task parks a block at y = +/-0.30, its edge.
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.35, 0.35, 0.0012))
_PLATE_SUPPORT_BOX = ((0.0, 0.0, 0.0033), (0.04, 0.04, 0.0027))
_APPROACH_CLEARANCE = 0.05
# The grasp approach and the park retract travel horizontally over a standing
# 80 mm block (the target or the just-parked one), and at _APPROACH_CLEARANCE
# the pad's lower edge stays inside the block and sweeps it over; PhysX had no
# pad-block collision there.  Approach high enough that the whole pad clears the
# block top.
_TRANSIT_CLEARANCE = 0.09
_LIFT_HEIGHT = 0.05
_TARGET_BLOCK_Z = 0.01
_SUCCESS_XY_TOLERANCE = 0.04
_SUCCESS_Z_TOLERANCE = 0.01
_SUCCESS_Z_AXIS_DOT = 0.965

_PLATE = Actor(
    "plate.usda",
    "/World/plate",
    pos=(0.5, 0.0, 0.0),
    dynamic=False,
    uipc_fixed_boxes=(_TABLE_SUPPORT_BOX,),
    authority="physx",
    name="plate",
)
# Both plates are static so the UIPC world owns them as fixed bodies
# (a dynamic actor cannot declare a fixed UIPC collision copy); identical
# plates must also share one rest height.
_BLUE_PLATE = Actor(
    "roughness_task/blue_square_plate.usd",
    "/World/actors/blue_plate",
    pos=(0.48, 0.08, 0.002),
    dynamic=False,
    uipc_fixed_boxes=(_PLATE_SUPPORT_BOX,),
    authority="physx",
    name="blue_plate",
)
_YELLOW_PLATE = Actor(
    "roughness_task/yellow_square_plate.usd",
    "/World/actors/yellow_plate",
    pos=(0.48, -0.08, 0.002),
    dynamic=False,
    uipc_fixed_boxes=(_PLATE_SUPPORT_BOX,),
    authority="physx",
    name="yellow_plate",
)
# Both blocks are UIPC bodies, so the close comes from the grasped block's own
# ``span_m`` through the shared close law (motion.pad_close_q); the widths are
# the asset x,y bounds (smooth +/-0.0075 m, rough +/-0.00794 m).
_SMOOTH_BLOCK = Actor(
    "roughness_task/black_smooth_cuboid.usd",
    "/World/actors/smooth_block",
    pos=_LEFT_BLOCK_POS,
    authority="uipc",
    tactile_mesh="roughness_task/black_smooth_cuboid_tet.npz",
    name="smooth_block",
    span_m=0.01500,
)
_ROUGH_BLOCK = Actor(
    "roughness_task/black_rough_cuboid.usd",
    "/World/actors/rough_block",
    pos=_RIGHT_BLOCK_POS,
    authority="uipc",
    tactile_mesh="roughness_task/black_rough_cuboid_tet.npz",
    name="rough_block",
    span_m=0.01588,
)


def _side_param(ctx: TaskContext, name: str) -> str:
    """Read a sampled block/grasp side from the episode metadata."""
    value = ctx.param(name)
    if not isinstance(value, str) or value not in _SIDES:
        raise ValueError(f"unexpected {name}: {value!r}")
    return value


def _other(side: str) -> str:
    return "right" if side == "left" else "left"


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample rough side and first grasp side; keep both blocks on the table."""
    rng = random.Random(seed)
    rough_side = rng.choice(_SIDES)
    initial_side = rng.choice(_SIDES)
    smooth_side = _other(rough_side)
    poses = {
        _SMOOTH_BLOCK.prim_path: ActorPose(
            _LEFT_BLOCK_POS if smooth_side == "left" else _RIGHT_BLOCK_POS,
            (0.0, 0.0, 0.0, 1.0),
        ),
        _ROUGH_BLOCK.prim_path: ActorPose(
            _LEFT_BLOCK_POS if rough_side == "left" else _RIGHT_BLOCK_POS,
            (0.0, 0.0, 0.0, 1.0),
        ),
    }
    return EpisodeRandomization(
        seed=seed,
        instruction="Find the rough block by touch and place it on the yellow plate.",
        actor_poses=poses,
        # The exploratory grasp of the other block has no contact metrics; only
        # the target (success object) needs them.
        contact_object=_ROUGH_BLOCK.prim_path,
        metadata={
            "rough_block_side": rough_side,
            "smooth_block_side": smooth_side,
            "initial_grasp_side": initial_side,
            "target_block": "rough",
            "target_plate": _YELLOW_PLATE.id,
        },
    )


class _RegraspPolicy(Policy):
    """Grasp a block, park it when it is the smooth one, then place the rough one.

    The step sequence spells out the legacy phase order -- GRASP_* (approach,
    descend, close, lift), then either PLACE_* when the rough block was grasped
    first or PARK_* followed by a second GRASP_* for the rough block and
    PLACE_* -- with the legacy tick budgets and the 60-tick re-command.
    """

    def plan(self, ctx: TaskContext) -> Sequence:
        """Read the sampled sides, square the pads, chain the two grasps."""
        rough_side = _side_param(ctx, "rough_block_side")
        initial_side = _side_param(ctx, "initial_grasp_side")
        first_block = _ROUGH_BLOCK if initial_side == rough_side else _SMOOTH_BLOCK
        park = _PARK_BY_SIDE[initial_side]
        _, quat = ctx.arm.ee_pose()
        # Parallel the pad plane to the grasped block's +/-y face; see
        # roughness_classification for the lever-arm rationale.  Both blocks stay
        # axis-aligned (upright on the table), so the second grasp reuses it.
        _, bquat = ctx.pose(first_block)
        quat = align_pad_to_face(
            ctx.tool, quat, quat_rotate(bquat, (0.0, 1.0, 0.0))
        )

        # Every goal below is a *tool-center* point -- the asset's pad midpoint
        # -- read on the tick its move starts, like the phase machine did.
        def grasp_steps(block: Actor) -> list[Step]:
            grasp = ctx.track(block, dz=_GRASP_HEIGHT)
            lift = ctx.track(block, dz=_GRASP_HEIGHT + _LIFT_HEIGHT)
            return [
                ctx.move_tool_to(
                    grasp, quat, clearance=_TRANSIT_CLEARANCE, ticks=100
                ),
                ctx.move_tool_to(grasp, quat),
                ctx.close_onto(block, hold_ticks=60),
                ctx.move_tool_to(lift, quat, ticks=90),
            ]

        def park_steps() -> list[Step]:
            # The park pose is a constant, so the point is one too.
            target = (park[0], park[1], park[2] + _GRASP_HEIGHT)
            return [
                ctx.move_tool_to(
                    target, quat, clearance=_APPROACH_CLEARANCE, ticks=70
                ),
                ctx.move_tool_to(target, quat),
                ctx.open_gripper(hold_ticks=60),
                ctx.move_tool_to(target, quat, clearance=_TRANSIT_CLEARANCE),
            ]

        def place_steps() -> list[Step]:
            place = ctx.track(_YELLOW_PLATE, dz=_TARGET_BLOCK_Z + _GRASP_HEIGHT)
            return [
                ctx.move_tool_to(
                    place, quat, clearance=_APPROACH_CLEARANCE, ticks=100
                ),
                ctx.move_tool_to(place, quat, ticks=90),
                ctx.open_gripper(hold_ticks=60),
                ctx.move_tool_to(
                    place, quat, clearance=_APPROACH_CLEARANCE, ticks=90
                ),
            ]

        steps = grasp_steps(first_block)
        if first_block is _ROUGH_BLOCK:
            steps += place_steps()
        else:
            steps += park_steps()
            steps += grasp_steps(_ROUGH_BLOCK)
            steps += place_steps()
        return Sequence(*steps)


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Rough block on the yellow plate, upright, after release and retract."""
    while True:
        (bx, by, bz), quat = ctx.pose(_ROUGH_BLOCK)
        (tx, ty, tz), _ = ctx.pose(_YELLOW_PLATE)
        dx = bx - tx
        dy = by - ty
        dz = bz - (tz + _TARGET_BLOCK_Z)
        qx, qy = quat[0], quat[1]
        upright = 1.0 - 2.0 * (qx * qx + qy * qy)
        seated = (
            abs(dx) < _SUCCESS_XY_TOLERANCE
            and abs(dy) < _SUCCESS_XY_TOLERANCE
            and abs(dz) < _SUCCESS_Z_TOLERANCE
            and upright > _SUCCESS_Z_AXIS_DOT
        )
        # Release/retract gate: the fingers have opened and the hand has backed
        # off the place point to its retract height, so the block is no longer
        # carried.
        retract_z = (
            tz
            + _TARGET_BLOCK_Z
            + _GRASP_HEIGHT
            + grasp_depth(ctx.tool)
            + _APPROACH_CLEARANCE
        )
        yield seated and ctx.released() and ctx.retracted_above(retract_z)


RoughnessGuidedRegrasp = Task(
    name="roughness_guided_regrasp",
    embodiment=FRANKA_PANDA_GSMINI,
    sensors=gsmini_pair(streams=("rgb", "depth", "marker_rgb")),
    cameras=(
        CameraSpec(
            prim_path="/World/Camera",
            role="head",
            width=480,
            height=270,
            pos=(0.9, 0.0, 0.15),
            rot=_HEAD_CAM_QUAT_XYZW,
            intrinsics=PinholeIntrinsics(
                focal_length=2.5, focus_distance=1.0, horizontal_aperture=3.6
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
        _BLUE_PLATE,
        _YELLOW_PLATE,
        _SMOOTH_BLOCK,
        _ROUGH_BLOCK,
    ),
    instruction="Find the rough block by touch and place it on the yellow plate.",
    expert=_RegraspPolicy,
    success=_success,
    randomizer=_randomize,
    required_capabilities=frozenset({"binary_close"}),
)

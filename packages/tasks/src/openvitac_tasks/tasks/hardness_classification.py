"""HC (paper abbreviation): classify the block hardness by touch, then place it on
the matching plate.  Both blocks share one usd (``red_smooth_cuboid``); the hard
block is ABD rigid (density 1e3) and the soft block is UIPC FEM Neo-Hookean
(youngs 0.1 MPa, poisson 0.45, density 300).

Per episode, ``seed`` samples one label.  That block starts at ``(0.38, 0, 0.004)``;
the other block rests on the table at ``(0.30, +/-0.25, 0.004)``.  Legacy mapping:
soft -> blue plate, hard -> yellow plate.
"""
from __future__ import annotations

import random
from collections.abc import Iterator

from openvitac_spec import (
    Actor,
    ActorPose,
    CameraSpec,
    PinholeIntrinsics,
)

from ..base import EpisodeRandomization, Task
from ..context import TaskContext
from ..motion import align_pad_to_face, grasp_depth, quat_rotate
from ..policy import Policy
from ..steps import Sequence

_HEAD_CAM_QUAT_XYZW = (0.5, 0.5, 0.5, 0.5)  # 2.x camera offset was WXYZ

_LABELS = ("hard", "soft")
_SOFT_YOUNGS_MPA = 0.1
_SOFT_POISSON = 0.45
_SOFT_DENSITY = 300.0
_HARD_DENSITY = 1.0e3
# Both blocks are UIPC bodies: spawn 1.5 mm above the 2.5 mm table top.
_BLOCK_START_POS = (0.38, 0.0, 0.004)
_BLOCK_STANDBY_BY_LABEL = {
    "soft": (0.30, 0.25, 0.004),
    "hard": (0.30, -0.25, 0.004),
}
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.3, 0.3, 0.0012))
_PLATE_SUPPORT_BOX = ((0.0, 0.0, 0.0033), (0.04, 0.04, 0.0027))
_GRASP_HEIGHT = 0.055
_APPROACH_CLEARANCE = 0.05
_TRANSIT_CLEARANCE = 0.09
_LIFT_HEIGHT = 0.06
_TARGET_BLOCK_Z = 0.0075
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
_BLUE_PLATE = Actor(
    "roughness_task/blue_square_plate.usd",
    "/World/actors/blue_plate",
    pos=(0.45, 0.08, 0.002),
    dynamic=False,
    uipc_fixed_boxes=(_PLATE_SUPPORT_BOX,),
    authority="physx",
    name="blue_plate",
)
_YELLOW_PLATE = Actor(
    "roughness_task/yellow_square_plate.usd",
    "/World/actors/yellow_plate",
    pos=(0.45, -0.08, 0.002),
    dynamic=False,
    uipc_fixed_boxes=(_PLATE_SUPPORT_BOX,),
    authority="physx",
    name="yellow_plate",
)
_HARD_BLOCK = Actor(
    "roughness_task/red_smooth_cuboid.usd",
    "/World/actors/hard_red_block",
    pos=_BLOCK_STANDBY_BY_LABEL["hard"],
    authority="uipc",
    constitution="abd",
    tactile_mesh="roughness_task/black_smooth_cuboid_tet.npz",
    density=_HARD_DENSITY,
    name="hard_red_block",
    span_m=0.01500,
)
_SOFT_BLOCK = Actor(
    "roughness_task/red_smooth_cuboid.usd",
    "/World/actors/soft_red_block",
    pos=_BLOCK_STANDBY_BY_LABEL["soft"],
    authority="uipc",
    constitution="fem",
    youngs_mpa=_SOFT_YOUNGS_MPA,
    poisson=_SOFT_POISSON,
    tactile_mesh="roughness_task/black_smooth_cuboid_tet.npz",
    density=_SOFT_DENSITY,
    name="soft_red_block",
    span_m=0.01500,
)
_BLOCK_BY_LABEL = {"hard": _HARD_BLOCK, "soft": _SOFT_BLOCK}
_PLATE_BY_LABEL = {"soft": _BLUE_PLATE, "hard": _YELLOW_PLATE}


def _label(ctx: TaskContext) -> str:
    """Read the sampled hardness label from the task setup metadata."""
    value = ctx.param("hardness_label")
    if not isinstance(value, str) or value not in _LABELS:
        raise ValueError(f"unexpected hardness_label: {value!r}")
    return value


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample the hardness label and move the selected block to the start pose."""
    label = random.Random(seed).choice(_LABELS)
    selected = _BLOCK_BY_LABEL[label]
    other_label = "hard" if label == "soft" else "soft"
    other = _BLOCK_BY_LABEL[other_label]
    target = _PLATE_BY_LABEL[label]
    poses = {
        selected.prim_path: ActorPose(
            _BLOCK_START_POS, (0.0, 0.0, 0.0, 1.0)
        ),
        other.prim_path: ActorPose(
            _BLOCK_STANDBY_BY_LABEL[other_label], (0.0, 0.0, 0.0, 1.0)
        ),
    }
    plate = target.id.removesuffix("_plate")
    metadata: dict[str, str | float] = {
        "hardness_label": label,
        "block_constitution": selected.constitution,
        "target_plate": target.id,
    }
    if label == "soft":
        metadata["soft_block_youngs_mpa"] = _SOFT_YOUNGS_MPA
    return EpisodeRandomization(
        seed=seed,
        instruction=(
            f"Classify the block hardness by touch: place the {label} red "
            f"block on the {plate} plate."
        ),
        actor_poses=poses,
        contact_object=selected.prim_path,
        metadata=metadata,
    )


class _HardnessPolicy(Policy):
    """Grasp the selected block, place it on its plate, release, retract."""

    def plan(self, ctx: TaskContext) -> Sequence:
        """Read the label, square the pads to the block face, chain the moves."""
        label = _label(ctx)
        block = _BLOCK_BY_LABEL[label]
        plate = _PLATE_BY_LABEL[label]
        _, quat = ctx.arm.ee_pose()
        _, bquat = ctx.pose(block)
        quat = align_pad_to_face(
            ctx.tool, quat, quat_rotate(bquat, (0.0, 1.0, 0.0))
        )

        grasp = ctx.track(block, dz=_GRASP_HEIGHT)
        lift = ctx.track(block, dz=_GRASP_HEIGHT + _LIFT_HEIGHT)
        place = ctx.track(plate, dz=_TARGET_BLOCK_Z + _GRASP_HEIGHT)

        return Sequence(
            ctx.move_tool_to(  # PREGRASP
                grasp, quat, clearance=_TRANSIT_CLEARANCE, ticks=120
            ),
            ctx.move_tool_to(grasp, quat),  # DESCEND
            ctx.close_onto(block, hold_ticks=60),  # CLOSE
            ctx.move_tool_to(lift, quat, ticks=90),  # LIFT
            ctx.move_tool_to(  # CARRY
                place, quat, clearance=_APPROACH_CLEARANCE, ticks=120
            ),
            ctx.move_tool_to(place, quat, ticks=90),  # PLACE
            ctx.open_gripper(hold_ticks=60),  # OPEN
            ctx.move_tool_to(  # RETRACT
                place, quat, clearance=_APPROACH_CLEARANCE, ticks=90
            ),
        )


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Selected block on its plate, upright, after gripper release and retract."""
    while True:
        label = _label(ctx)
        (bx, by, bz), quat = ctx.pose(_BLOCK_BY_LABEL[label])
        (tx, ty, tz), _ = ctx.pose(_PLATE_BY_LABEL[label])
        qx, qy = quat[0], quat[1]
        upright = 1.0 - 2.0 * (qx * qx + qy * qy)
        seated = (
            abs(bx - tx) < _SUCCESS_XY_TOLERANCE
            and abs(by - ty) < _SUCCESS_XY_TOLERANCE
            and abs(bz - (tz + _TARGET_BLOCK_Z)) < _SUCCESS_Z_TOLERANCE
            and upright > _SUCCESS_Z_AXIS_DOT
        )
        retract_z = (
            tz
            + _TARGET_BLOCK_Z
            + _GRASP_HEIGHT
            + grasp_depth(ctx.tool)
            + _APPROACH_CLEARANCE
        )
        yield seated and ctx.released() and ctx.retracted_above(retract_z)


HardnessClassification = Task(
    name="hardness_classification",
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
    ),
    actors=(
        _PLATE,
        _BLUE_PLATE,
        _YELLOW_PLATE,
        _HARD_BLOCK,
        _SOFT_BLOCK,
    ),
    instruction=(
        "Classify the block hardness by touch: place the soft red block on the blue "
        "plate and the hard red block on the yellow plate."
    ),
    expert=_HardnessPolicy,
    success=_success,
    timeout_s=25.0,
    randomizer=_randomize,
)

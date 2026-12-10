"""ECS (paper abbreviation): find the empty can by touch and place it in the basket.

Two soda cans (``fanta`` and ``pepsi``) rest on the table; one is light
(100 kg/m^3, empty) and the other is heavy (2000 kg/m^3, full).  Per episode,
``seed`` selects which brand is empty.  The scripted policy grasps ``fanta``
first, performs a short test lift, and if heavy returns it and continues to
``pepsi``; whichever can is empty is lifted clear of the basket rim and dropped
inside the basket.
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
from ..steps import Sequence, Step

_HEAD_CAM_QUAT_XYZW = (0.430459, 0.430459, 0.560985, 0.560985)

_BRANDS = ("fanta", "pepsi")
_LIGHT_CAN_DENSITY = 100.0
_HEAVY_CAN_DENSITY = 2000.0

_CAN_HEIGHTS = {"fanta": 0.1220, "pepsi": 0.1230}
_CAN_SPANS = {"fanta": 0.06620, "pepsi": 0.06600}
_GRASP_HEIGHT_MARGIN = 0.040
_GRASP_OVERTRAVEL = 0.0015
_TRANSIT_CLEARANCE = 0.09
_TEST_LIFT_HEIGHT = 0.05
_BASKET_CARRY_BOTTOM_Z = 0.165
_RETRACT_ABOVE_BASKET = 0.05
_CAN_XY_NOISE = 0.008

# Table support top sits at world z=2.5 mm; UIPC cans spawn 1.5 mm above it.
_TABLE_SUPPORT_BOX = ((0.0, 0.0, 0.0013), (0.3, 0.3, 0.0012))
# Basket physics proxy decomposed into 5 disjoint boxes in basket-local metres
# (floor [0, 12] mm, 4 walls [14, 145] mm); basket rests at z=3 mm above plate.
_BASKET_POS = (0.5, -0.2, 0.003)
_BASKET_FIXED_BOXES = (
    ((0.0, 0.0, 0.006), (0.061, 0.061, 0.006)),
    ((-0.075, 0.0, 0.0795), (0.006, 0.061, 0.0655)),
    ((0.075, 0.0, 0.0795), (0.006, 0.061, 0.0655)),
    ((0.0, -0.075, 0.0795), (0.061, 0.006, 0.0655)),
    ((0.0, 0.075, 0.0795), (0.061, 0.006, 0.0655)),
)
_WORK_POS_BY_BRAND = {
    "fanta": (0.5, 0.02, 0.004),
    "pepsi": (0.5, 0.20, 0.004),
}
_STANDBY_POS_BY_KEY = {
    ("fanta", "light"): (0.25, 0.24, 0.004),
    ("fanta", "heavy"): (0.25, 0.14, 0.004),
    ("pepsi", "light"): (0.25, -0.14, 0.004),
    ("pepsi", "heavy"): (0.25, -0.24, 0.004),
}

_BASKET_CONTAIN_HALF_XY = 0.06108
_BASKET_CONTAIN_Z_MIN = 0.0
_BASKET_CONTAIN_Z_MAX = 0.060

_PLATE = Actor(
    "plate.usda",
    "/World/plate",
    pos=(0.5, 0.0, 0.0),
    dynamic=False,
    uipc_fixed_boxes=(_TABLE_SUPPORT_BOX,),
    authority="physx",
    name="plate",
)
_BASKET = Actor(
    "empty_can_selection/basket_visual.usda",
    "/World/actors/basket",
    pos=_BASKET_POS,
    dynamic=False,
    uipc_fixed_boxes=_BASKET_FIXED_BOXES,
    authority="physx",
    name="basket",
)
_FANTA_LIGHT_CAN = Actor(
    "empty_can_selection/fanta_can_visual.usda",
    "/World/actors/fanta_light_can",
    pos=_STANDBY_POS_BY_KEY["fanta", "light"],
    authority="uipc",
    tactile_mesh="empty_can_selection/fanta_can_tet.npz",
    density=_LIGHT_CAN_DENSITY,
    name="fanta_light_can",
    span_m=_CAN_SPANS["fanta"],
)
_FANTA_HEAVY_CAN = Actor(
    "empty_can_selection/fanta_can_visual.usda",
    "/World/actors/fanta_heavy_can",
    pos=_STANDBY_POS_BY_KEY["fanta", "heavy"],
    authority="uipc",
    tactile_mesh="empty_can_selection/fanta_can_tet.npz",
    density=_HEAVY_CAN_DENSITY,
    name="fanta_heavy_can",
    span_m=_CAN_SPANS["fanta"],
)
_PEPSI_LIGHT_CAN = Actor(
    "empty_can_selection/pepsi_can_visual.usda",
    "/World/actors/pepsi_light_can",
    pos=_STANDBY_POS_BY_KEY["pepsi", "light"],
    authority="uipc",
    tactile_mesh="empty_can_selection/pepsi_can_tet.npz",
    density=_LIGHT_CAN_DENSITY,
    name="pepsi_light_can",
    span_m=_CAN_SPANS["pepsi"],
)
_PEPSI_HEAVY_CAN = Actor(
    "empty_can_selection/pepsi_can_visual.usda",
    "/World/actors/pepsi_heavy_can",
    pos=_STANDBY_POS_BY_KEY["pepsi", "heavy"],
    authority="uipc",
    tactile_mesh="empty_can_selection/pepsi_can_tet.npz",
    density=_HEAVY_CAN_DENSITY,
    name="pepsi_heavy_can",
    span_m=_CAN_SPANS["pepsi"],
)
_CAN_BY_KEY = {
    ("fanta", "light"): _FANTA_LIGHT_CAN,
    ("fanta", "heavy"): _FANTA_HEAVY_CAN,
    ("pepsi", "light"): _PEPSI_LIGHT_CAN,
    ("pepsi", "heavy"): _PEPSI_HEAVY_CAN,
}


def _empty_can(ctx: TaskContext) -> str:
    """Read the sampled empty-can brand from episode metadata."""
    value = ctx.param("empty_can")
    if not isinstance(value, str) or value not in _BRANDS:
        raise ValueError(f"unexpected empty_can: {value!r}")
    return value


def _can_grasp_height(brand: str) -> float:
    return _CAN_HEIGHTS[brand] - _GRASP_HEIGHT_MARGIN


def _randomize(task: Task, seed: int) -> EpisodeRandomization:
    """Sample which can brand is empty and scatter active cans at work poses."""
    rng = random.Random(seed)
    empty_brand = rng.choice(_BRANDS)
    poses: dict[str, ActorPose] = {}
    work_poses: dict[str, tuple[float, float, float]] = {}
    weights: dict[str, str] = {}

    for brand in _BRANDS:
        active_weight = "light" if brand == empty_brand else "heavy"
        standby_weight = "heavy" if active_weight == "light" else "light"
        bx, by, bz = _WORK_POS_BY_BRAND[brand]
        dx = rng.uniform(-_CAN_XY_NOISE, _CAN_XY_NOISE)
        dy = rng.uniform(-_CAN_XY_NOISE, _CAN_XY_NOISE)
        wpos = (bx + dx, by + dy, bz)
        work_poses[brand] = wpos
        weights[brand] = active_weight

        active_can = _CAN_BY_KEY[brand, active_weight]
        standby_can = _CAN_BY_KEY[brand, standby_weight]
        poses[active_can.prim_path] = ActorPose(wpos, (0.0, 0.0, 0.0, 1.0))
        poses[standby_can.prim_path] = ActorPose(
            _STANDBY_POS_BY_KEY[brand, standby_weight], (0.0, 0.0, 0.0, 1.0)
        )

    empty_can = _CAN_BY_KEY[empty_brand, "light"]
    return EpisodeRandomization(
        seed=seed,
        instruction=task.instruction,
        actor_poses=poses,
        contact_object=empty_can.prim_path,
        metadata={
            "empty_can": empty_brand,
            "fanta_weight": weights["fanta"],
            "pepsi_weight": weights["pepsi"],
            "fanta_work_x": float(work_poses["fanta"][0]),
            "fanta_work_y": float(work_poses["fanta"][1]),
            "pepsi_work_x": float(work_poses["pepsi"][0]),
            "pepsi_work_y": float(work_poses["pepsi"][1]),
        },
    )


class _EmptyCanPolicy(Policy):
    """Search cans in fixed order, return any heavy can, drop the empty can."""

    def plan(self, ctx: TaskContext) -> Sequence:
        empty_brand = _empty_can(ctx)
        _, quat = ctx.arm.ee_pose()
        steps: list[Step] = [ctx.open_gripper(hold_ticks=20, ramp_ticks=15)]
        for brand in _BRANDS:
            is_empty = brand == empty_brand
            can = _CAN_BY_KEY[brand, "light" if is_empty else "heavy"]
            grasp_h = _can_grasp_height(brand)
            _, cquat = ctx.pose(can)
            face_quat = align_pad_to_face(
                ctx.tool, quat, quat_rotate(cquat, (0.0, 1.0, 0.0))
            )
            grasp = ctx.track(can, dz=grasp_h)

            steps.extend(
                [
                    ctx.move_tool_to(  # PREGRASP
                        grasp, face_quat, clearance=_TRANSIT_CLEARANCE, ticks=120
                    ),
                    ctx.move_tool_to(grasp, face_quat, ticks=90),  # DESCEND
                    ctx.close_onto(  # CLOSE
                        can, overtravel=_GRASP_OVERTRAVEL, hold_ticks=60
                    ),
                ]
            )

            if not is_empty:
                work_x = float(ctx.param(f"{brand}_work_x"))
                work_y = float(ctx.param(f"{brand}_work_y"))
                test_lift = ctx.track(can, dz=grasp_h + _TEST_LIFT_HEIGHT)
                return_pos = (
                    work_x,
                    work_y,
                    _WORK_POS_BY_BRAND[brand][2] + grasp_h,
                )
                steps.extend(
                    [
                        ctx.move_tool_to(test_lift, face_quat, ticks=80),
                        ctx.wait(20),
                        ctx.move_tool_to(return_pos, face_quat, ticks=90),
                        ctx.open_gripper(hold_ticks=50),
                        ctx.move_tool_to(
                            return_pos,
                            face_quat,
                            clearance=_TRANSIT_CLEARANCE,
                            ticks=90,
                        ),
                    ]
                )
                continue

            lift_high = ctx.track(
                can, dz=_BASKET_CARRY_BOTTOM_Z - _WORK_POS_BY_BRAND[brand][2] + grasp_h
            )
            bx, by, _ = ctx.pose(_BASKET)[0]
            basket_drop = (bx, by, _BASKET_CARRY_BOTTOM_Z + grasp_h)
            steps.extend(
                [
                    ctx.move_tool_to(lift_high, face_quat, ticks=100),
                    ctx.move_tool_to(basket_drop, face_quat, ticks=120),
                    ctx.open_gripper(hold_ticks=50),
                    ctx.wait(80),
                    ctx.move_tool_to(
                        basket_drop,
                        face_quat,
                        clearance=_RETRACT_ABOVE_BASKET,
                        ticks=60,
                    ),
                ]
            )
            break

        return Sequence(*steps)


def _success(ctx: TaskContext) -> Iterator[bool]:
    """Empty can seated inside the basket after release and arm retract."""
    while True:
        brand = _empty_can(ctx)
        empty_can = _CAN_BY_KEY[brand, "light"]
        (ex, ey, ez), _ = ctx.pose(empty_can)
        (bx, by, bz), _ = ctx.pose(_BASKET)
        in_basket = (
            abs(ex - bx) <= _BASKET_CONTAIN_HALF_XY
            and abs(ey - by) <= _BASKET_CONTAIN_HALF_XY
            and _BASKET_CONTAIN_Z_MIN <= (ez - bz) <= _BASKET_CONTAIN_Z_MAX
        )
        retract_z = (
            _BASKET_CARRY_BOTTOM_Z
            + _can_grasp_height(brand)
            + grasp_depth(ctx.tool)
            + _RETRACT_ABOVE_BASKET
        )
        yield in_basket and ctx.released() and ctx.retracted_above(retract_z)


EmptyCanSelection = Task(
    name="empty_can_selection",
    cameras=(
        CameraSpec(
            prim_path="/World/Camera",
            role="head",
            width=480,
            height=270,
            pos=(1.1, 0.02, 0.30),
            rot=_HEAD_CAM_QUAT_XYZW,
            intrinsics=PinholeIntrinsics(
                focal_length=2.5, focus_distance=1.0, horizontal_aperture=3.6
            ),
        ),
    ),
    actors=(
        _PLATE,
        _BASKET,
        _FANTA_LIGHT_CAN,
        _FANTA_HEAVY_CAN,
        _PEPSI_LIGHT_CAN,
        _PEPSI_HEAVY_CAN,
    ),
    instruction="Find the empty can by touch and place it in the basket.",
    expert=_EmptyCanPolicy,
    success=_success,
    timeout_s=35.0,
    randomizer=_randomize,
)

"""Shared minimal fake World/Arm/Gripper harness for task unit tests (no Isaac)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from _tool import gsmini_tool

from openvitac_spec import ToolGeometry
from openvitac_tasks import Action, Task, TaskContext, context_for
from openvitac_tasks.motion import tool_center

type Pose3D = tuple[float, float, float]
type QuatXYZW = tuple[float, float, float, float]
type Pose = tuple[Pose3D, QuatXYZW]
type HeldPoseFn = Callable[[FakeWorld, Pose3D, QuatXYZW], None]


class FakeGripper:
    def __init__(
        self,
        world: FakeWorld,
        *,
        open_qpos: float = 0.04,
        close_qpos: float = 0.0,
        init_qpos: float = 0.02,
        on_target: Callable[[FakeWorld, float, float], None] | None = None,
    ) -> None:
        self._world = world
        self.open_qpos = open_qpos
        self.close_qpos = close_qpos
        self._qpos = init_qpos
        self._on_target = on_target

    def set_target(self, qpos: float) -> None:
        if self._on_target is not None:
            self._on_target(self._world, qpos, self._qpos)
        self._qpos = qpos

    def joint_pos(self) -> float:
        return self._qpos


class FakeArm:
    def __init__(
        self,
        world: FakeWorld,
        gripper: FakeGripper,
        *,
        tool: ToolGeometry,
        ee_pos: Pose3D = (0.38, 0.0, 0.30),
        ee_quat: QuatXYZW = (0.0, 0.0, 0.0, 1.0),
        on_move: HeldPoseFn | None = None,
    ) -> None:
        self._world = world
        self._gripper = gripper
        self.tool = tool
        self.pos = ee_pos
        self.quat = ee_quat
        self._on_move = on_move

    @property
    def gripper(self) -> FakeGripper:
        return self._gripper

    def joint_pos(self) -> Any:
        return None

    def gripper_contact(self, *, force_threshold: float = 1.0) -> tuple[bool, bool]:
        del force_threshold
        return (False, False)

    def ee_pose(self) -> Pose:
        return self.pos, self.quat

    def set_ee_target(self, pos: Pose3D, quat: QuatXYZW) -> None:
        self._world.prev_ee = self.pos
        self.pos = pos
        self.quat = quat
        self._world.ee = pos
        self._world.quat = quat
        self._world.events.append(("move", pos, quat))
        if self._on_move is not None:
            self._on_move(self._world, pos, quat)


class FakeWorld:
    """Minimal ExpertWorld double supporting pose lookups, params, and hooks."""

    def __init__(
        self,
        *,
        poses: Mapping[str, Pose] | None = None,
        params: Mapping[str, str | float] | None = None,
        tool: ToolGeometry | None = None,
        open_qpos: float = 0.04,
        close_qpos: float = 0.0,
        init_qpos: float = 0.02,
        ee_pos: Pose3D = (0.38, 0.0, 0.30),
        ee_quat: QuatXYZW = (0.0, 0.0, 0.0, 1.0),
        on_gripper: Callable[[FakeWorld, float, float], None] | None = None,
        on_move: HeldPoseFn | None = None,
        on_apply: Callable[[FakeWorld, Action], None] | None = None,
        strains: Mapping[str, float] | None = None,
        fractured_actors: Iterable[str] | None = None,
    ) -> None:
        self.poses: dict[str, Pose] = dict(poses or {})
        self.params: dict[str, str | float] = dict(params or {})
        self.strains: dict[str, float] = dict(strains or {})
        self.fractured_actors: set[str] = set(fractured_actors or ())
        self.ee = ee_pos
        self.prev_ee = ee_pos
        self.quat = ee_quat
        self.holding: Any = None
        self.steps = 0
        self.events: list[tuple[Any, ...]] = []
        self.extra: dict[str, Any] = {}
        self._on_apply = on_apply
        self._gripper = FakeGripper(
            self,
            open_qpos=open_qpos,
            close_qpos=close_qpos,
            init_qpos=init_qpos,
            on_target=on_gripper,
        )
        self._arm = FakeArm(
            self,
            self._gripper,
            tool=tool or gsmini_tool(),
            ee_pos=ee_pos,
            ee_quat=ee_quat,
            on_move=on_move,
        )

    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    @property
    def arm(self) -> FakeArm:
        return self._arm

    def apply(self, action: Action) -> None:
        self.arm.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)
        if self._on_apply is not None:
            self._on_apply(self, action)
        self.steps += 1

    def expert_param(self, name: str) -> str | float:
        return self.params[name]

    def object_pose(self, prim_name: str) -> Pose:
        if prim_name in self.poses:
            return self.poses[prim_name]
        leaf = prim_name.rsplit("/", 1)[-1]
        for key, pose in self.poses.items():
            if key.rsplit("/", 1)[-1] == leaf:
                return pose
        raise KeyError(prim_name)

    def object_strain(self, prim_name: str) -> float:
        if prim_name in self.strains:
            return float(self.strains[prim_name])
        leaf = prim_name.rsplit("/", 1)[-1]
        for key, value in self.strains.items():
            if key.rsplit("/", 1)[-1] == leaf:
                return float(value)
        return 0.0

    def object_fractured(self, prim_name: str) -> bool:
        if prim_name in self.fractured_actors:
            return True
        leaf = prim_name.rsplit("/", 1)[-1]
        return any(key.rsplit("/", 1)[-1] == leaf for key in self.fractured_actors)


def make_classification_world(
    *,
    param_name: str,
    label: str,
    blocks: Mapping[str, str],
    plates: Mapping[str, Pose3D],
    start_pos: Pose3D,
    standby_by_label: Mapping[str, Pose3D],
    grasp_height: float,
    valid_close_qs: set[float] | None = None,
) -> FakeWorld:
    """Build a FakeWorld for binary block-classification tasks."""
    tool = gsmini_tool()
    poses: dict[str, Pose] = {
        blocks[name]: (standby_by_label[name], (0.0, 0.0, 0.0, 1.0)) for name in blocks
    }
    poses[blocks[label]] = (start_pos, (0.0, 0.0, 0.0, 1.0))
    for plate_name, plate_pos in plates.items():
        poses[plate_name] = (plate_pos, (0.0, 0.0, 0.0, 1.0))
    target_key = blocks[label]

    def on_gripper(w: FakeWorld, q: float, prev: float) -> None:
        if abs(q - 0.04) < 1e-12:
            if abs(prev - 0.04) > 1e-12:
                w.events.append(("open", 1))
                w.holding = False
        elif (
            not w.holding
            and q < prev
            and (valid_close_qs is None or q in valid_close_qs)
        ):
            w.events.append(("close", q))
            w.holding = True

    def on_move(w: FakeWorld, pos: Pose3D, quat: QuatXYZW) -> None:
        if w.holding:
            px, py, pz = tool_center(pos, quat, tool)
            w.poses[target_key] = ((px, py, pz - grasp_height), (0.0, 0.0, 0.0, 1.0))

    return FakeWorld(
        poses=poses,
        params={param_name: label},
        tool=tool,
        open_qpos=0.04,
        close_qpos=0.0,
        init_qpos=0.02,
        on_gripper=on_gripper,
        on_move=on_move,
    )


def drive_policy(
    task: Task,
    world: FakeWorld,
    *,
    stop_on_success: bool = False,
    max_steps: int = 8000,
) -> tuple[Any, list[str], float]:
    """Drive ``task.expert`` and ``task.success`` on ``world``."""
    policy = task.expert(task)
    ctx: TaskContext = context_for(world, task)  # type: ignore[arg-type]
    verdicts = task.success(ctx)
    phases: list[str] = []
    for _ in range(max_steps):
        action = policy.step(world)  # type: ignore[arg-type]
        if action is None:
            if stop_on_success:
                raise AssertionError(f"{task.name} ended before success gate")
            return policy, phases, world.arm.gripper.joint_pos()
        steps_obj = getattr(policy, "steps", None)
        if steps_obj is not None and steps_obj.current is not None:
            phases.append(type(steps_obj.current).__name__)
        world.apply(action)
        if next(verdicts) and stop_on_success:
            return policy, phases, world.arm.gripper.joint_pos()
    raise AssertionError(f"{task.name} exceeded {max_steps} steps")

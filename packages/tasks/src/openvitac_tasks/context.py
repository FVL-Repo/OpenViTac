"""The per-episode context a task's expert and success check are written against.

``TaskContext`` carries the *verbs* built on :mod:`openvitac_tasks.steps`
(``MoveToolTo``, ``MoveEeTo``, ``CloseTo``, ``OpenGripper``, ``Wait``) plus
object pose lookup by :class:`openvitac_spec.Actor` handle and the world escape
hatch (``arm``, ``tool``, ``logger``, ``param``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openvitac_spec import Actor, Quat, ToolGeometry, Vec3

from .expert import ArmHandle, ExpertWorld, TaskLogger
from .motion import GRASP_OVERTRAVEL
from .steps import (
    DEFAULT_OPEN_RAMP_TICKS,
    CloseTo,
    MoveEeTo,
    MoveToolTo,
    OpenGripper,
    Point,
    Step,
    Wait,
)

if TYPE_CHECKING:
    from .base import Task

# Re-command ticks after each move so the servo converges from the pose reached.
SETTLE_TICKS = 60

# The one tolerance both success gates read: how far from the fully-open target
# a finger still counts as released, and how far from the retract point the hand
# still counts as retracted (each axis).  No task overrides it.
RELEASE_TOL_M = 0.01

# Ticks an untouched step gets when a task does not care: one move segment.
DEFAULT_TICKS = 60


def context_for(world: ExpertWorld, task: Task) -> TaskContext:
    """The tick context of one episode: the world, the task, its actor index.

    The index is keyed by :attr:`openvitac_spec.Actor.id`; a second actor with
    the same id would make a task's lookup ambiguous, so it fails here instead.
    When ``world`` exposes an episode ``spec``, its active actors take precedence
    over the nominal ``task.actors``.
    """
    spec = getattr(world, "spec", None)
    source_actors: tuple[Actor, ...] = (
        spec.actors
        if spec is not None and isinstance(getattr(spec, "actors", None), tuple)
        else task.actors
    )
    actors: dict[str, Actor] = {}
    for actor in source_actors:
        if actor.id in actors:
            raise ValueError(
                f"task {task.name!r} declares two actors with id "
                f"{actor.id!r}: {actors[actor.id].prim_path!r} and "
                f"{actor.prim_path!r}"
            )
        actors[actor.id] = actor
    return TaskContext(world=world, task=task, actors=actors)


@dataclass(frozen=True)
class TaskContext:
    """One episode's world plus the motion verbs a scripted task is written in.

    ``world``, ``arm``, ``tool``, ``logger`` and ``param`` are the escape hatch:
    a task that needs the raw handle uses it and says why.  ``actors`` indexes
    the task's actors by id for traversal and lookup; the *reads* still go
    through the handle the task already holds (``pose``/``track``), so the index
    is never how a goal point is resolved.
    """

    world: ExpertWorld
    task: Task
    actors: Mapping[str, Actor]

    # ---- escape hatch ---------------------------------------------------
    @property
    def arm(self) -> ArmHandle:
        """The arm handle: EE pose, joint positions, contact, gripper."""
        return self.world.arm

    @property
    def tool(self) -> ToolGeometry:
        """Grasp geometry of the tool on this arm, as the robot asset declares it."""
        return self.world.arm.tool

    @property
    def logger(self) -> TaskLogger:
        """Run-scoped logger; task code must not create its own."""
        return self.world.logger

    def param(self, name: str) -> str | float:
        """This episode's sampled setup value, e.g. the classification label."""
        return self.world.expert_param(name)

    # ---- reading poses --------------------------------------------------
    def pose(self, actor: Actor) -> tuple[Vec3, Quat]:
        """Current world pose of ``actor``."""
        return actor.pose(self.world)

    def track(self, actor: Actor, *, dz: float = 0.0) -> Callable[[], Vec3]:
        """A reader for ``actor``'s position, ``dz`` above it, re-read every call."""
        return actor.track(self.world, dz=dz)

    def strain(self, actor: Actor) -> float:
        """Latest tactile ABD relative von Mises strain on ``actor``."""
        return self.world.object_strain(actor.prim_path)

    def fractured(self, actor: Actor) -> bool:
        """Whether ``actor`` has fractured on the UIPC tactile solver."""
        return self.world.object_fractured(actor.prim_path)

    # ---- verbs ----------------------------------------------------------
    def move_tool_to(
        self,
        target: Point,
        quat: Quat,
        *,
        ticks: int = DEFAULT_TICKS,
        clearance: float = 0.0,
    ) -> Step:
        """Move until the *tool center* (pad midpoint) reaches ``target``.

        ``clearance`` backs the EE off further along the hand's own axis, which
        is how a pre-grasp pose clears the object.
        """
        return MoveToolTo(
            target,
            quat,
            clearance=clearance,
            ticks=ticks,
            settle_ticks=SETTLE_TICKS,
        )

    def move_ee_to(
        self,
        target: Point,
        quat: Quat,
        *,
        ticks: int = DEFAULT_TICKS,
    ) -> Step:
        """Move until the arm's *EE link* reaches ``target``.

        There is no clearance to give here: the target already is the point the
        solver drives, so a caller that wants to back off states the point.
        """
        return MoveEeTo(target, quat, ticks=ticks, settle_ticks=SETTLE_TICKS)

    def close_onto(
        self,
        actor: Actor | float,
        *,
        overtravel: float = GRASP_OVERTRAVEL,
        hold_ticks: int = DEFAULT_TICKS,
    ) -> Step:
        """Close the pads onto ``actor``'s own ``span_m``, or onto a raw width."""
        if isinstance(actor, Actor):
            if actor.span_m is None:
                raise ValueError(
                    f"actor {actor.id!r} declares no span_m, so a width-closing "
                    "grasp cannot derive its target from it"
                )
            width = actor.span_m
        else:
            width = actor
        return CloseTo(width, overtravel=overtravel, hold_ticks=hold_ticks)

    def open_gripper(
        self,
        *,
        hold_ticks: int = DEFAULT_TICKS,
        ramp_ticks: int = DEFAULT_OPEN_RAMP_TICKS,
    ) -> Step:
        """Smoothly open the gripper to the embodiment's open target, then hold."""
        return OpenGripper(hold_ticks=hold_ticks, ramp_ticks=ramp_ticks)

    def wait(self, ticks: int) -> Step:
        """Hold the current command unchanged for ``ticks`` ticks."""
        return Wait(ticks)

    # ---- the two shared success gates -----------------------------------
    def released(self, *, tol: float = RELEASE_TOL_M) -> bool:
        """The fingers have opened within ``tol`` metres per jaw of ``open_qpos``."""
        gripper = self.arm.gripper
        open_gap = self.tool.pad_gap(gripper.open_qpos)
        live_gap = self.tool.pad_gap(gripper.joint_pos())
        return live_gap >= open_gap - self.tool.finger_count * tol - 1e-12

    def retracted_above(
        self, target: float | Vec3, *, tol: float = RELEASE_TOL_M
    ) -> bool:
        """EE link has withdrawn to at least ``target`` height (minus ``tol``)."""
        z_min = float(target) if isinstance(target, (int, float)) else target[2]
        return self.arm.ee_pose()[0][2] >= z_min - tol

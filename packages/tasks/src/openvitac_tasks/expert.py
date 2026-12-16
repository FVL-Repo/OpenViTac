"""Pure typing for scripted experts, success checks, and the world handles.

This module is import-safe without isaaclab: numpy appears only under
``TYPE_CHECKING``.  The sim ``Scene`` implements :class:`ExpertWorld` structurally;
the cli holds the conformance assertion, so sim never imports tasks.

Gripper actions use a uniform :class:`GripperHandle` across embodiments whose
methods set the common position target, paired with :attr:`ArmHandle.tool` for
width-derived grasps.

Arm motion/state lives on an explicit :class:`ArmHandle` reached through
``ExpertWorld.arm``; the current worlds are single-arm, so that default arm is
the only handle until a multi-arm world adds an ``arms`` mapping.

The scripted policy is an explicit per-tick :class:`ExpertPolicy`, built fresh
per episode; a success check is an iterator advanced after every physics step.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from openvitac_spec import ToolGeometry

if TYPE_CHECKING:
    import numpy.typing as npt

    from .context import TaskContext

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # XYZW

type TaskLogger = logging.LoggerAdapter[logging.Logger]


class GripperHandle(Protocol):
    """Position-controlled gripper handle shared by all embodiments."""

    @property
    def open_qpos(self) -> float:
        """Joint position target for a fully open gripper."""
        ...

    @property
    def close_qpos(self) -> float:
        """Joint position target for a fully closed gripper."""
        ...

    def set_target(self, qpos: float) -> None:
        """Set the gripper joint target for the next control tick (no step)."""
        ...

    def joint_pos(self) -> float:
        """Current driven gripper position (mean over mirrored jaws)."""
        ...


class ArmHandle(Protocol):
    """One articulated arm and its gripper.

    World frame throughout; quaternions are XYZW.  ``ee_pose`` and
    ``set_ee_target`` address the embodiment's ``arm.ee_link`` body (the
    wrist/flange link the IK solver drives), not the tool center point between
    the fingers; :attr:`tool` carries the asset-declared offset between the two.
    """

    @property
    def gripper(self) -> GripperHandle: ...

    @property
    def tool(self) -> ToolGeometry:
        """Grasp geometry of the tool on this arm, read from the robot asset.

        ``center_in_ee`` is where the asset's ``tool_center`` frame (the pad
        midpoint) sits in the EE frame, and ``finger_command_for_gap`` is its
        close law.  A scripted expert moves the tool-center pose and back-solves
        the EE pose from it, instead of adding a per-gripper constant.
        """
        ...

    def ee_pose(self) -> tuple[Vec3, Quat]:
        """World pose ``(pos, quat_xyzw)`` of the arm's EE link."""
        ...

    def set_ee_target(self, pos: Vec3, quat: Quat) -> None:
        """Set the EE target for the next control tick (no step)."""
        ...

    def joint_pos(self) -> npt.NDArray[Any]:
        """Current joint positions in the articulation's joint order."""
        ...

    def gripper_contact(self, *, force_threshold: float = 1.0) -> tuple[bool, bool]:
        """``(left, right)`` finger-pad contact above ``force_threshold`` N."""
        ...


class ExpertWorld(Protocol):
    """Ground-truth world handle a scripted expert/success fn drives.

    World frame everywhere; quaternions XYZW.  The world layer exposes one
    :class:`ArmHandle` and the task/setup metadata; arm motion and sensing stay
    on the arm.
    """

    @property
    def arm(self) -> ArmHandle:
        """The default arm driven by scripted experts.

        Single-arm worlds expose only this handle; a multi-arm world will add an
        ``arms`` mapping keyed by arm id and keep ``arm`` as the default entry.
        """
        ...

    @property
    def logger(self) -> TaskLogger:
        """Run-scoped logger; task code must not create its own logger."""
        ...

    def object_pose(self, prim_name: str) -> tuple[Vec3, Quat]:
        """Ground-truth world pose of an actor, by full prim path or leaf name.

        Task code does not call this: it holds an ``Actor`` handle and reads
        ``pose``/``track``, which always pass the full prim path.
        """
        ...

    def object_strain(self, prim_name: str) -> float:
        """Latest tactile ABD relative von Mises strain for ``prim_name``."""
        ...

    def object_fractured(self, prim_name: str) -> bool:
        """Whether ``prim_name`` has fractured on the UIPC tactile solver."""
        ...

    def expert_param(self, name: str) -> str | float:
        """Task setup metadata available to the scripted expert/success check.

        Values come from ``EpisodeRandomization.metadata`` and ``expert_params``;
        tasks must not use process globals to recover a sampled label.
        """
        ...


# A success check is a per-tick verdict generator over the episode context: the
# collector builds the context once per episode, creates the iterator from it,
# and advances the iterator after each physics step.
type SuccessFn = Callable[[TaskContext], Iterator[bool]]


@dataclass(frozen=True)
class Action:
    """One control tick's explicit command set (world frame, quaternions XYZW).

    Both targets are always present for each control tick.
    """

    ee_pos: Vec3
    ee_quat: Quat
    gripper_qpos: float


class ExpertPolicy(Protocol):
    """Per-tick scripted policy."""

    def step(self, world: ExpertWorld) -> Action | None:
        """The tick's action, or ``None`` to end the episode.

        ``world`` is the post-step world; raising is a policy error.
        """
        ...

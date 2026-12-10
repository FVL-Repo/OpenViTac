"""Typed episode metadata and observation containers for OpenViTac HDF5 records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Literal

import numpy as np
import numpy.typing as npt
from typing_extensions import TypeVar

SCHEMA_VERSION = 2

Outcome = Literal["success", "fail", "timeout", "unknown", "policy_error"]
TactileImageStream = Literal[
    "rgb",
    "marker_rgb",
    "depth",
    "gel_particle",
    "force_field",
    "force_field_img",
]

T = TypeVar("T", default="EpisodeExtra")


@dataclass(frozen=True)
class CameraMeta:
    """One recorded camera stream; ``role`` keys ``Frame.images``."""

    role: str
    prim_path: str
    width: int
    height: int
    mount: str | None = None


@dataclass(frozen=True)
class ActionSpec:
    """Action representation stored in ``embodiment/action``."""

    representation: Literal["abs_joint_pos"]
    joint_names: tuple[str, ...]


@dataclass(frozen=True)
class EpisodeExtra:
    seed: int
    instruction: str
    outcome: Outcome
    randomization: dict[str, float | str] = field(default_factory=dict)


@dataclass(frozen=True)
class PadTactileMeta:
    """Static description of one recorded tactile pad."""

    side: str
    width: int | None = None
    height: int | None = None
    image_streams: tuple[TactileImageStream, ...] = ()
    contact_object: str | None = None


@dataclass(frozen=True)
class TactileFrame:
    """One pad's tactile payload for a single step or ``(T, ...)`` chunk."""

    side: str
    rgb: npt.NDArray[np.uint8] | None = None
    marker_rgb: npt.NDArray[np.uint8] | None = None
    depth: npt.NDArray[np.float32] | None = None
    gel_particle: npt.NDArray[np.uint8] | None = None
    force_field: npt.NDArray[np.float32] | None = None
    force_field_img: npt.NDArray[np.uint8] | None = None
    pose: npt.NDArray[np.float32] | None = None  # (7,) [x,y,z,qw,qx,qy,qz]


@dataclass(frozen=True)
class EpisodeMeta(Generic[T]):
    schema_version: int
    task_id: str
    sim_dt: int
    joint_names: tuple[str, ...]
    cameras: tuple[CameraMeta, ...]
    action: ActionSpec
    extra: T
    episode_id: str = ""
    tactile: tuple[PadTactileMeta, ...] = ()

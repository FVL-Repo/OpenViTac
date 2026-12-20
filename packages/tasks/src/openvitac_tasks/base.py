"""Task spec: a frozen, pure-data description of a task's nominal contents.

Tasks hold numbers only — USD paths, quaternions, camera parameters, sensor
bindings — and produce the pure :class:`openvitac_spec.SceneSpec` consumed by
``sim.Scene``.  The sim owns mechanism and translates specs into isaaclab cfgs at
build time.  This package imports on any machine; it must not import
``openvitac_sim``, isaaclab, pxr, or pyuipc.

The scripted policy is callable task content: ``expert`` is a factory taking the
task and returning one per-episode :class:`ExpertPolicy`, and ``success`` is a
per-tick verdict generator, both written against
:class:`openvitac_tasks.context.TaskContext`; the collector builds that context
and applies each Action, steps physics once, and advances the success iterator.
The first True ends the episode.  The gripper handle is uniform across embodiments
and does not mention a sensor variant.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    Actor,
    ActorPose,
    CameraSpec,
    EmbodimentSpec,
    Joint,
    LightSpec,
    SceneSpec,
    SensorBinding,
    SensorKind,
    StreamKind,
    default_sensors_for,
    wrist_camera_for,
)

if TYPE_CHECKING:
    from .expert import (
        ExpertPolicy,
        ExpertWorld,
        SuccessFn,
        TaskLogger,
    )


@dataclass(frozen=True)
class EpisodeRandomization:
    """Per-episode sampled content: actor overrides, pose overrides, and metadata.

    ``actors`` optionally replaces ``Task.actors`` when building this episode's
    :class:`~openvitac_spec.SceneSpec` so variant tasks spawn only participating
    props.  ``actor_poses`` keys are full prim paths.  The maps stay pure Python
    data so ``Task.setup`` can run before the sim app is launched.  ``metadata``
    and ``to_metadata`` values are restricted to HDF5-attribute scalar types.
    """

    seed: int
    instruction: str
    actors: tuple[Actor, ...] | None = None
    actor_poses: Mapping[str, ActorPose] = field(
        default_factory=dict[str, ActorPose]
    )
    expert_params: Mapping[str, float] = field(default_factory=dict[str, float])
    contact_object: str | None = None
    metadata: Mapping[str, float | str] = field(
        default_factory=dict[str, float | str]
    )

    def to_metadata(self) -> dict[str, float | str]:
        """Flatten to the ``/meta/randomization`` attribute vocabulary."""
        out: dict[str, float | str] = dict(self.metadata)
        for prim_path, pose in self.actor_poses.items():
            leaf = prim_path.rsplit("/", 1)[-1]
            for axis, value in zip(
                ("x", "y", "z"), pose.position, strict=True
            ):
                out[f"actor.{leaf}.pos_{axis}"] = float(value)
            for axis, value in zip(
                ("x", "y", "z", "w"), pose.quaternion_xyzw, strict=True
            ):
                out[f"actor.{leaf}.quat_{axis}"] = float(value)
        for name, value in self.expert_params.items():
            out[f"expert.{name}"] = float(value)
        return out

    def __post_init__(self) -> None:
        if self.actors is not None and not self.actors:
            raise ValueError("EpisodeRandomization.actors must not be empty")
        duplicates = set(self.expert_params) & set(self.metadata)
        if duplicates:
            raise ValueError(
                "expert_params must not reuse metadata keys: "
                + ", ".join(sorted(duplicates))
            )

    def expert_context(self) -> dict[str, float | str]:
        """Merge metadata and expert-only params for ``ExpertWorld`` lookup."""
        return {**self.metadata, **self.expert_params}


_AUTO_SENSORS: tuple[SensorBinding, ...] = (cast(SensorBinding, object()),)


@dataclass(frozen=True)
class Task:
    """One task's nominal spec, registered in ``openvitac_tasks.TASKS`` by name."""

    name: str
    cameras: tuple[CameraSpec, ...]  # every entry is recorded, keyed by ``role``
    actors: tuple[Actor, ...]  # includes the infrastructure plate explicitly
    instruction: str
    expert: Callable[[Task], ExpertPolicy]
    success: SuccessFn
    embodiment: EmbodimentSpec = FRANKA_PANDA_GSMINI
    sensors: tuple[SensorBinding, ...] = _AUTO_SENSORS
    wrist_camera: bool = True
    light: LightSpec = field(default_factory=LightSpec)
    joints: tuple[Joint, ...] = ()  # mechanism links between actors
    joint_pos: dict[str, float] | None = None  # None = embodiment default
    settle_steps: int = 20  # pre-rollout physics steps; 0 disables settle
    timeout_s: float = 20.0  # simulated-second cap; sim converts from dt
    randomizer: Callable[[Task, int], EpisodeRandomization] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.settle_steps < 0:
            raise ValueError(
                f"task {self.name!r} settle_steps must be non-negative, "
                f"got {self.settle_steps}"
            )
        if self.timeout_s <= 0.0:
            raise ValueError(
                f"task {self.name!r} timeout_s must be positive, "
                f"got {self.timeout_s}"
            )
        if self.sensors is _AUTO_SENSORS:
            object.__setattr__(
                self, "sensors", default_sensors_for(self.embodiment)
            )
        if self.wrist_camera and not any(c.role == "wrist" for c in self.cameras):
            wrist = wrist_camera_for(self.embodiment)
            if wrist is not None:
                object.__setattr__(self, "cameras", (*self.cameras, wrist))

    def with_embodiment(
        self,
        embodiment: EmbodimentSpec,
        *,
        sensor_kind: SensorKind | None = None,
        streams: tuple[StreamKind, ...] | None = None,
    ) -> Task:
        """Return a copy of this task bound to another embodiment or sensor kind."""
        if not self.sensors and sensor_kind is None:
            new_sensors: tuple[SensorBinding, ...] = ()
        elif streams is not None:
            new_sensors = default_sensors_for(
                embodiment, sensor_kind=sensor_kind, streams=streams
            )
        else:
            candidate = default_sensors_for(embodiment, sensor_kind=sensor_kind)
            if (
                self.sensors
                and candidate
                and candidate[0].sensor.kind == self.sensors[0].sensor.kind
            ):
                new_sensors = default_sensors_for(
                    embodiment,
                    sensor_kind=sensor_kind,
                    streams=self.sensors[0].streams,
                )
            else:
                new_sensors = candidate
        new_cameras: list[CameraSpec] = []
        for cam in self.cameras:
            if cam.role == "wrist" and cam.mount is not None:
                remapped = wrist_camera_for(
                    embodiment, width=cam.width, height=cam.height
                )
                if remapped is not None:
                    new_cameras.append(remapped)
            else:
                new_cameras.append(cam)
        return replace(
            self,
            embodiment=embodiment,
            sensors=new_sensors,
            cameras=tuple(new_cameras),
        )

    def episode_actors(
        self, randomization: EpisodeRandomization | None = None
    ) -> tuple[Actor, ...]:
        """Actors spawned for ``randomization``, or nominal ``self.actors``."""
        if randomization is not None and randomization.actors is not None:
            return randomization.actors
        return self.actors

    def scene_spec(
        self, randomization: EpisodeRandomization | None = None
    ) -> SceneSpec:
        """Scene content for ``sim.Scene``; run params (steps/dt) stay with the cli."""
        light = self.light
        if light.texture_file is None:
            light = replace(light, texture_file="base5.exr")
        return SceneSpec(
            embodiment=self.embodiment,
            sensors=self.sensors,
            cameras=self.cameras,
            actors=self.episode_actors(randomization),
            light=light,
            joints=self.joints,
            joint_pos=self.joint_pos,
        )

    def setup(
        self, seed: int, *, logger: TaskLogger | None = None
    ) -> EpisodeRandomization:
        """Return this episode's sampled content, preserving the instruction.

        ``logger`` is runtime-only and never stored on this frozen spec.  The
        randomizer stays pure ``(Task, seed)``; this method logs the seed and the
        returned sampling summary so task authors do not need to inject logging
        into every sampler.
        """
        if logger is not None:
            logger.info("task setup start seed=%d task=%s", seed, self.name)
        if self.randomizer is None:
            randomization = EpisodeRandomization(
                seed=seed, instruction=self.instruction
            )
        else:
            randomization = self.randomizer(self, seed)
        if logger is not None:
            logger.info(
                "task setup sampled instruction=%r metadata=%s "
                "actor_poses=%d expert_params=%d",
                randomization.instruction,
                dict(randomization.metadata),
                len(randomization.actor_poses),
                len(randomization.expert_params),
            )
        return randomization

    def success_iter(self, world: ExpertWorld) -> Iterator[bool]:
        """Bind a fresh per-episode success verdict iterator against ``world``."""
        from .context import context_for

        verdicts = self.success(context_for(world, self))
        if not isinstance(verdicts, Iterator):
            raise TypeError("per-tick success must return an Iterator[bool]")
        return verdicts

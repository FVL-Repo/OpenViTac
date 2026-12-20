"""Single-episode and multi-seed environment wrapper over ``Scene``.

This module stays import-safe before ``openvitac_sim.launch()`` and avoids
importing ``openvitac_tasks`` or ``openvitac_data``: tasks plug in structurally
via :class:`EnvTask`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast

import numpy as np
import numpy.typing as npt

from openvitac_spec import (
    Actor,
    ActorPose,
    CameraSpec,
    EmbodimentSpec,
    SceneSpec,
)
from openvitac_tactile.config import TactileCfg
from openvitac_tactile.observation import TactileObservation

from .authority import require_tactile_worker
from .tactile_plan import tactile_plan_from_scene

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg

    from .scene import Quat, Scene, SceneObservation, Vec3

type ActionInput = (
    CartesianActionLike | Sequence[float] | npt.NDArray[np.floating[Any]]
)

SETTLE_WINDOW = 5
SETTLE_POS_EPS_M = 1e-4
SETTLE_ROT_EPS_RAD = 1e-3
FRACTURE_AFTERMATH_STEPS = 90


class CartesianActionLike(Protocol):
    """Structural contract for Cartesian end-effector + gripper actions."""

    @property
    def ee_pos(self) -> tuple[float, float, float]: ...

    @property
    def ee_quat(self) -> tuple[float, float, float, float]: ...

    @property
    def gripper_qpos(self) -> float: ...


class RandomizationLike(Protocol):
    """Structural contract for sampled per-episode randomization."""

    @property
    def seed(self) -> int: ...

    @property
    def instruction(self) -> str: ...

    @property
    def actors(self) -> tuple[Actor, ...] | None: ...

    @property
    def actor_poses(self) -> Mapping[str, ActorPose]: ...

    @property
    def contact_object(self) -> str | None: ...

    def to_metadata(self) -> dict[str, float | str]: ...

    def expert_context(self) -> dict[str, float | str]: ...


class EnvTask(Protocol):
    """Structural contract satisfied by :class:`openvitac_tasks.Task`."""

    @property
    def name(self) -> str: ...

    @property
    def cameras(self) -> tuple[CameraSpec, ...]: ...

    @property
    def actors(self) -> tuple[Actor, ...]: ...

    @property
    def embodiment(self) -> EmbodimentSpec: ...

    @property
    def settle_steps(self) -> int: ...

    @property
    def timeout_s(self) -> float: ...

    def scene_spec(self, randomization: Any = None) -> SceneSpec: ...

    def setup(
        self, seed: int, *, logger: Any = None
    ) -> RandomizationLike: ...

    def success_iter(self, world: Any) -> Iterator[bool]: ...


@dataclass(frozen=True)
class EnvObservation:
    """Policy-facing observation produced by :meth:`Env.reset` and :meth:`Env.step`."""

    images: dict[str, npt.NDArray[np.uint8]]
    joint_pos: npt.NDArray[np.float32]
    joint_vel: npt.NDArray[np.float32]
    arm_joint_pos: npt.NDArray[np.float32]
    gripper_qpos: float
    state: npt.NDArray[np.float32]
    ee_pos: Vec3
    ee_quat: Quat
    tactile: TactileObservation | None
    instruction: str
    physics_step: int
    timestamp_us: int
    raw: SceneObservation


@dataclass(frozen=True)
class StepResult:
    """Return value of :meth:`Env.step`."""

    obs: EnvObservation
    success: bool
    terminated: bool
    truncated: bool
    step: int
    info: dict[str, Any] = field(default_factory=dict[str, Any])


def prepare_episode_scene(
    scene: Scene,
    randomization: RandomizationLike,
    *,
    settle_steps: int,
    settle_window: int | None,
    pos_eps: float = SETTLE_POS_EPS_M,
    rot_eps: float = SETTLE_ROT_EPS_RAD,
    warmup_steps: int = 5,
) -> dict[str, float | str]:
    """Reset, settle, start tactile, snapshot settled poses, and warm up."""
    scene.reset(actor_poses=randomization.actor_poses)
    result = scene.settle(
        settle_steps,
        window=settle_window,
        pos_eps=pos_eps,
        rot_eps=rot_eps,
    )
    scene.start_tactile(contact_object=randomization.contact_object)
    scene.set_expert_params(randomization.expert_context())
    metadata = randomization.to_metadata()
    metadata["settle.mode"] = "converged" if settle_window is not None else "fixed"
    metadata["settle.steps"] = float(result.executed_steps)
    metadata["settle.steps_requested"] = float(result.requested_steps)
    if result.converged is None:
        metadata["settle.converged"] = "n/a"
    else:
        metadata["settle.converged"] = "true" if result.converged else "false"
        if result.max_pos_delta_m is not None:
            metadata["settle.max_pos_delta_m"] = result.max_pos_delta_m
        if result.max_rot_delta_rad is not None:
            metadata["settle.max_rot_delta_rad"] = result.max_rot_delta_rad
        if not result.converged:
            print(
                "openvitac: warning: settle did not converge within "
                f"{result.executed_steps} steps "
                f"(pos={result.max_pos_delta_m}, rot={result.max_rot_delta_rad})"
            )
    for prim_path in randomization.actor_poses:
        pos, quat = scene.object_pose(prim_path)
        leaf = prim_path.rsplit("/", 1)[-1]
        for axis, value in zip(("x", "y", "z"), pos, strict=True):
            metadata[f"actual.{leaf}.pos_{axis}"] = float(value)
        for axis, value in zip(("x", "y", "z", "w"), quat, strict=True):
            metadata[f"actual.{leaf}.quat_{axis}"] = float(value)
    scene.warmup(warmup_steps)
    return metadata


def _seed_runtime(seed: int) -> int:
    from isaaclab.utils.seed import configure_seed

    return configure_seed(seed, torch_deterministic=True)


def steps_for_timeout(timeout_s: float, dt: float) -> int:
    """Convert a simulated-second timeout into a step budget for ``dt``."""
    if timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    return max(1, math.ceil(timeout_s / float(dt) - 1e-9))


class Env:
    """Multi-episode simulation environment bound to a single ``Task`` and Kit app."""

    def __init__(
        self,
        task: EnvTask,
        sim_cfg: SimulationCfg,
        *,
        max_steps: int | None = None,
        settle_steps: int | None = None,
        settle_converge: bool = False,
        optical_backend: Literal["taxim", "procedural"] = "taxim",
        taxim_device: str = "cuda:0",
        evaluate_success: bool = True,
        logger: logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> None:
        effective_max_steps = (
            steps_for_timeout(task.timeout_s, float(sim_cfg.dt))
            if max_steps is None
            else int(max_steps)
        )
        if effective_max_steps < 1:
            raise ValueError(
                f"max_steps must be at least 1, got {effective_max_steps}"
            )
        effective_settle = task.settle_steps if settle_steps is None else settle_steps
        if effective_settle < 0:
            raise ValueError(
                f"settle_steps must be non-negative, got {effective_settle}"
            )
        scene_spec = task.scene_spec()
        tactile = bool(scene_spec.sensors)
        require_tactile_worker(scene_spec.actors, tactile_worker=tactile)

        self._task = task
        self._sim_cfg = sim_cfg
        self._max_steps = effective_max_steps
        self._settle_steps = int(effective_settle)
        self._settle_window = SETTLE_WINDOW if settle_converge else None
        self._optical_backend = optical_backend
        self._taxim_device = taxim_device
        self._evaluate_success = bool(evaluate_success)
        self._logger = logger
        self._camera_roles = {
            camera.prim_path: camera.role for camera in task.cameras
        }
        self._nominal_scene_spec = scene_spec
        self._scene_spec = scene_spec
        self._tactile_enabled = tactile
        self._tactile_cfg: TactileCfg | None = (
            tactile_plan_from_scene(scene_spec) if tactile else None
        )
        self._sim_dt_us = round(float(sim_cfg.dt) * 1e6)

        self._scene: Scene | None = None
        self._randomization: RandomizationLike | None = None
        self._randomization_meta: dict[str, float | str] = {}
        self._success_iter: Iterator[bool] | None = None
        self._steps = 0
        self._fracture_aftermath: int | None = None
        self._closed = False

    @property
    def task(self) -> EnvTask:
        return self._task

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def sim_dt_us(self) -> int:
        return self._sim_dt_us

    @property
    def scene_spec(self) -> SceneSpec:
        """Active episode's scene specification, or nominal task spec before reset."""
        return self._scene_spec

    @property
    def tactile_cfg(self) -> TactileCfg | None:
        return self._tactile_cfg

    @property
    def scene(self) -> Scene:
        if self._scene is None:
            raise RuntimeError("Env has no active Scene; call reset() first")
        return self._scene

    @property
    def randomization(self) -> RandomizationLike:
        if self._randomization is None:
            raise RuntimeError("Env has no active episode; call reset() first")
        return self._randomization

    @property
    def randomization_metadata(self) -> dict[str, float | str]:
        return dict(self._randomization_meta)

    def reset(
        self,
        seed: int = 0,
        *,
        logger: logging.LoggerAdapter[logging.Logger] | None = None,
    ) -> EnvObservation:
        """Tear down any prior episode Scene and launch a fresh deterministic one."""
        if self._closed:
            raise RuntimeError("Env is closed")
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")

        from .scene import Scene

        self._close_scene()
        active_logger = self._logger if logger is None else logger
        resolved_seed = _seed_runtime(seed)
        randomization = self._task.setup(resolved_seed, logger=active_logger)

        scene_spec = self._task.scene_spec(randomization)
        require_tactile_worker(scene_spec.actors, tactile_worker=self._tactile_enabled)
        episode_tactile_cfg = (
            tactile_plan_from_scene(scene_spec) if self._tactile_enabled else None
        )
        scene = Scene(
            scene_spec,
            self._sim_cfg,
            tactile_enabled=self._tactile_enabled,
            optical_backend=self._optical_backend,
            taxim_device=self._taxim_device,
            seed=resolved_seed,
        )
        try:
            if active_logger is not None:
                scene.set_logger(active_logger)
            metadata = prepare_episode_scene(
                scene,
                randomization,
                settle_steps=self._settle_steps,
                settle_window=self._settle_window,
            )
        except BaseException:
            scene.close()
            raise

        self._scene = scene
        self._scene_spec = scene_spec
        self._tactile_cfg = episode_tactile_cfg
        self._randomization = randomization
        self._randomization_meta = metadata
        self._success_iter = None
        self._steps = 0
        self._fracture_aftermath = None
        return self._build_obs(scene.read())

    def step(self, action: ActionInput) -> StepResult:
        """Apply a Cartesian or joint action, step physics, and check success."""
        from .scene import StepLimitExceeded

        scene = self.scene
        if self._steps >= self._max_steps:
            raise StepLimitExceeded(
                f"env step limit of {self._max_steps} reached"
            )
        if (
            hasattr(action, "ee_pos")
            and hasattr(action, "ee_quat")
            and hasattr(action, "gripper_qpos")
        ):
            cartesian = cast(CartesianActionLike, action)
            scene.arm.set_ee_target(cartesian.ee_pos, cartesian.ee_quat)
            scene.arm.gripper.set_target(cartesian.gripper_qpos)
        else:
            scene.arm.set_joint_target(
                cast(Sequence[float] | npt.NDArray[np.floating[Any]], action)
            )
        scene.step()
        self._steps += 1
        raw = scene.read()
        obs = self._build_obs(raw)
        fracture_reasons = (
            [
                o.fracture_reason or "fracture"
                for o in raw.tactile.objects.values()
                if o.fractured
            ]
            if raw.tactile is not None
            else []
        )
        any_fractured = bool(fracture_reasons)
        if any_fractured:
            done = False
            if self._fracture_aftermath is None:
                self._fracture_aftermath = FRACTURE_AFTERMATH_STEPS
            else:
                self._fracture_aftermath = max(0, self._fracture_aftermath - 1)
            fracture_terminated = self._fracture_aftermath == 0
        else:
            if self._evaluate_success:
                if self._success_iter is None:
                    self._success_iter = self._task.success_iter(scene)
                done = bool(next(self._success_iter, False))
            else:
                done = False
            fracture_terminated = False
        terminated = done or fracture_terminated
        info: dict[str, Any] = {
            "physics_step": obs.physics_step,
            "timestamp_us": obs.timestamp_us,
        }
        if any_fractured:
            info["fractured"] = True
            info["fracture_reason"] = fracture_reasons[0]
        return StepResult(
            obs=obs,
            success=done,
            terminated=terminated,
            truncated=(not terminated) and (self._steps >= self._max_steps),
            step=self._steps,
            info=info,
        )

    def _build_obs(self, raw: SceneObservation) -> EnvObservation:
        scene = self.scene
        arm_joint_pos = scene.arm.arm_joint_pos()
        gripper_qpos = scene.arm.gripper.joint_pos()
        state = np.append(arm_joint_pos, np.float32(gripper_qpos)).astype(
            np.float32
        )
        ee_pos, ee_quat = scene.arm.ee_pose()
        images = {
            self._camera_roles[prim_path]: image
            for prim_path, image in raw.rgb.items()
        }
        instruction = (
            self._randomization.instruction
            if self._randomization is not None
            else ""
        )
        return EnvObservation(
            images=images,
            joint_pos=np.asarray(raw.joint_pos, dtype=np.float32),
            joint_vel=np.asarray(raw.joint_vel, dtype=np.float32),
            arm_joint_pos=arm_joint_pos,
            gripper_qpos=gripper_qpos,
            state=state,
            ee_pos=ee_pos,
            ee_quat=ee_quat,
            tactile=raw.tactile,
            instruction=instruction,
            physics_step=raw.physics_step,
            timestamp_us=raw.physics_step * self._sim_dt_us,
            raw=raw,
        )

    def _close_scene(self) -> None:
        if self._scene is not None:
            try:
                self._scene.close()
            finally:
                self._scene = None
                self._success_iter = None

    def close(self) -> None:
        """Tear down the active episode Scene; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._close_scene()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

"""Shared multi-seed episode runner, HDF5 metadata mapping, and summaries."""

from __future__ import annotations

import itertools
import json
import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

import openvitac_sim as sim
from openvitac_cli.policy import Policy
from openvitac_cli.run_log import run_logger
from openvitac_cli.video import (
    VideoStreamWriter,
    layout_images,
    layout_tactile_markers,
    render_video,
)
from openvitac_data import (
    SCHEMA_VERSION,
    ActionSpec,
    CameraMeta,
    EpisodeExtra,
    EpisodeMeta,
    Frame,
    Hdf5EpisodeWriter,
    PadTactileMeta,
    TactileFrame,
)
from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    FRANKA_PANDA_XENSE,
    FRANKA_ROBOTIQ_XENSE,
    EmbodimentSpec,
    SensorKind,
)
from openvitac_tactile.config import TactileCfg
from openvitac_tasks import TASKS, Task, TaskName

type EmbodimentName = Literal[
    "franka_panda_gsmini", "franka_panda_xense", "franka_robotiq_xense"
]
type Outcome = Literal["success", "fail", "timeout", "unknown", "policy_error"]

_EMBODIMENTS: dict[EmbodimentName, EmbodimentSpec] = {
    "franka_panda_gsmini": FRANKA_PANDA_GSMINI,
    "franka_panda_xense": FRANKA_PANDA_XENSE,
    "franka_robotiq_xense": FRANKA_ROBOTIQ_XENSE,
}


@dataclass(frozen=True)
class EpisodeResult:
    """Result summary recorded for one evaluated or collected episode."""

    seed: int
    outcome: Outcome
    steps: int
    recorded_frames: int
    duration_s: float
    instruction: str = ""
    episode_path: str | None = None
    video_path: str | None = None
    error: str | None = None


def parse_seeds(
    *,
    seed: int = 0,
    seeds: str | None = None,
    episodes: int | None = None,
) -> list[int]:
    """Parse ``--seed`` / ``--seeds`` / ``--episodes`` into unique ordered seeds.

    ``--seeds`` accepts comma-separated integers and inclusive ``start..end``
    or ``start-end`` ranges (e.g. ``"0..9"`` or ``"0,3,5..7"``).
    """
    if seed < 0:
        raise ValueError(f"--seed must be non-negative, got {seed}")
    if seeds is not None and episodes is not None:
        raise ValueError("pass either --seeds or --episodes, not both")
    if episodes is not None:
        if episodes < 1:
            raise ValueError(f"--episodes must be at least 1, got {episodes}")
        return list(range(seed, seed + episodes))
    if seeds is None:
        return [seed]

    text = seeds.strip()
    if not text:
        raise ValueError("--seeds must not be empty")
    parsed: list[int] = []
    seen: set[int] = set()
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"empty token in --seeds {seeds!r}")
        if ".." in part:
            bounds = part.split("..")
            if len(bounds) != 2:
                raise ValueError(f"invalid seed range {part!r} in --seeds {seeds!r}")
            lo = _parse_seed_int(bounds[0], seeds)
            hi = _parse_seed_int(bounds[1], seeds)
            if hi < lo:
                raise ValueError(f"descending seed range {part!r} in --seeds {seeds!r}")
            for val in range(lo, hi + 1):
                if val not in seen:
                    seen.add(val)
                    parsed.append(val)
        elif "-" in part:
            if part.startswith("-"):
                raise ValueError(f"--seeds values must be non-negative, got {part!r}")
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ValueError(f"invalid seed range {part!r} in --seeds {seeds!r}")
            lo = _parse_seed_int(bounds[0], seeds)
            hi = _parse_seed_int(bounds[1], seeds)
            if hi < lo:
                raise ValueError(f"descending seed range {part!r} in --seeds {seeds!r}")
            for val in range(lo, hi + 1):
                if val not in seen:
                    seen.add(val)
                    parsed.append(val)
        else:
            val = _parse_seed_int(part, seeds)
            if val not in seen:
                seen.add(val)
                parsed.append(val)
    return parsed


def _parse_seed_int(token: str, raw_seeds: str) -> int:
    cleaned = token.strip()
    if not cleaned:
        raise ValueError(f"invalid seed range in --seeds {raw_seeds!r}")
    try:
        value = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"invalid seed {cleaned!r} in --seeds {raw_seeds!r}") from exc
    if value < 0:
        raise ValueError(f"--seeds values must be non-negative, got {value}")
    return value


def resolve_task(
    task_name: TaskName,
    *,
    embodiment: EmbodimentName | None = None,
    sensor: SensorKind | None = None,
) -> Task:
    """Resolve a registered task with optional embodiment/sensor overrides."""
    base = TASKS[task_name]
    if embodiment is None and sensor is None:
        return base
    if embodiment is not None:
        emb_spec = _EMBODIMENTS.get(embodiment)
        if emb_spec is None:
            raise ValueError(
                f"unknown embodiment {embodiment!r}; expected one of "
                f"{sorted(_EMBODIMENTS)}"
            )
    else:
        emb_spec = base.embodiment
        if sensor == "xense_ws" and emb_spec.name == "franka_panda_gsmini":
            emb_spec = FRANKA_PANDA_XENSE
        elif sensor in ("gsmini", "neote") and emb_spec.name == "franka_panda_xense":
            emb_spec = FRANKA_PANDA_GSMINI
    return base.with_embodiment(emb_spec, sensor_kind=sensor)


def run_directory(out: Path, task: str) -> Path:
    """Create one directory per run: ``<out>/<task>_<YYYYMMDD_HHMMSS>[_N]/``."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for suffix in itertools.count():
        name = f"{task}_{stamp}" if suffix == 0 else f"{task}_{stamp}_{suffix}"
        candidate = out / name
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise AssertionError("unreachable: itertools.count is infinite")


def tactile_config(task: Task) -> TactileCfg:
    """Build the CLI-side tactile plan matching ``sim.Scene``."""
    from openvitac_sim.tactile_plan import tactile_plan_from_scene

    return tactile_plan_from_scene(task.scene_spec())


def _pose_xyzw_to_wxyz(
    pos: Sequence[float] | npt.NDArray[np.floating[Any]],
    quat_xyzw: Sequence[float] | npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.float32]:
    if quat_xyzw is None:
        arr = np.asarray(pos, dtype=np.float32)
        return np.array(
            [arr[0], arr[1], arr[2], arr[6], arr[3], arr[4], arr[5]],
            dtype=np.float32,
        )
    return np.array(
        [
            pos[0],
            pos[1],
            pos[2],
            quat_xyzw[3],
            quat_xyzw[0],
            quat_xyzw[1],
            quat_xyzw[2],
        ],
        dtype=np.float32,
    )


def _mat44_to_pose_wxyz(T: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.float32]:
    m = np.asarray(T, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * float(np.sqrt(trace + 1.0))
        qw = 0.25 * s
        qx = float(m[2, 1] - m[1, 2]) / s
        qy = float(m[0, 2] - m[2, 0]) / s
        qz = float(m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        qw = float(m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = float(m[0, 1] + m[1, 0]) / s
        qz = float(m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        qw = float(m[0, 2] - m[2, 0]) / s
        qx = float(m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = float(m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * float(np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        qw = float(m[1, 0] - m[0, 1]) / s
        qx = float(m[0, 2] + m[2, 0]) / s
        qy = float(m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return np.array([m[0, 3], m[1, 3], m[2, 3], qw, qx, qy, qz], dtype=np.float32)


def build_episode_meta(
    task: Task,
    env: sim.Env,
    *,
    seed: int,
    episode_id: str,
) -> EpisodeMeta[EpisodeExtra]:
    """Assemble HDF5 v2 :class:`EpisodeMeta` after ``Env.reset()``."""
    from openvitac_tactile.contact_metrics import select_contact_index

    scene = env.scene
    tactile_pads: tuple[PadTactileMeta, ...] = ()
    if env.tactile_cfg is not None:
        episode_cfg = scene.tactile_episode_cfg or env.tactile_cfg
        uipc_objects = [obj for obj in episode_cfg.objects if obj.authority == "uipc"]
        contact_index = select_contact_index(
            [(obj.name, obj.fixed, obj.contact_object) for obj in uipc_objects]
        )
        contact_object = (
            uipc_objects[contact_index].name if contact_index is not None else None
        )
        tactile_pads = tuple(
            PadTactileMeta(
                side=pad.side,
                width=pad.image_width,
                height=pad.image_height,
                image_streams=tuple(pad.render_kinds),
                contact_object=contact_object,
            )
            for pad in episode_cfg.pads
        )
    joint_names = scene.arm.joint_names
    cameras = tuple(
        CameraMeta(
            role=camera.role,
            prim_path=camera.prim_path,
            width=camera.width,
            height=camera.height,
            mount=camera.mount,
        )
        for camera in task.cameras
    )
    return EpisodeMeta(
        schema_version=SCHEMA_VERSION,
        task_id=task.name,
        sim_dt=env.sim_dt_us,
        joint_names=joint_names,
        cameras=cameras,
        action=ActionSpec(representation="abs_joint_pos", joint_names=joint_names),
        extra=EpisodeExtra(
            seed=seed,
            instruction=env.randomization.instruction,
            outcome="unknown",
            randomization=env.randomization_metadata,
        ),
        episode_id=episode_id,
        tactile=tactile_pads,
    )


def frame_from_observation(
    env: sim.Env,
    obs: sim.EnvObservation,
) -> Frame:
    """Convert one :class:`EnvObservation` into an HDF5 v2 :class:`Frame`."""
    tactile_frames: dict[str, TactileFrame] | None = None
    uipc_objects: Mapping[str, Any] = {}
    if env.tactile_cfg is not None:
        if obs.tactile is None:
            raise RuntimeError("tactile observation is unavailable")
        uipc_objects = obs.tactile.objects
        tactile_frames = {}
        for side in obs.tactile.pads:
            cam_T = obs.raw.tactile_cameras.get(side)
            tactile_frames[side] = TactileFrame(
                side=side,
                rgb=obs.tactile.tactile_rgb.get(side),
                marker_rgb=obs.tactile.tactile_marker_rgb.get(side),
                depth=obs.tactile.tactile_depth.get(side),
                gel_particle=obs.tactile.tactile_gel_particle.get(side),
                force_field=obs.tactile.tactile_force_field.get(side),
                force_field_img=obs.tactile.tactile_force_field_img.get(side),
                pose=_mat44_to_pose_wxyz(cam_T) if cam_T is not None else None,
            )

    actors: dict[str, npt.NDArray[np.float32]] = {}
    for actor in env.scene_spec.actors:
        if not actor.dynamic:
            continue
        name = actor.prim_path.rsplit("/", 1)[-1]
        uipc_obj = uipc_objects.get(name)
        if uipc_obj is not None and uipc_obj.valid:
            pose = np.asarray(uipc_obj.pose_xyzw, dtype=np.float32)
            if pose.shape == (7,) and np.all(np.isfinite(pose)):
                actors[name] = _pose_xyzw_to_wxyz(pose)
                continue
        pos, quat = env.scene.object_pose(actor.prim_path)
        actors[name] = _pose_xyzw_to_wxyz(pos, quat)

    return Frame(
        images=dict(obs.images),
        joint_pos=obs.raw.joint_pos,
        joint_vel=obs.raw.joint_vel,
        action=obs.raw.action,
        state=obs.state,
        ee_pose=_pose_xyzw_to_wxyz(obs.ee_pos, obs.ee_quat),
        step=obs.physics_step,
        timestamp_us=obs.timestamp_us,
        tactile=tactile_frames,
        actors=actors or None,
    )


def write_summary(
    path: Path,
    *,
    mode: Literal["collect", "eval"],
    task: Task,
    policy_spec: str,
    results: Sequence[EpisodeResult],
) -> dict[str, Any]:
    """Write ``summary.json`` and return the summary dictionary."""
    counts = Counter(item.outcome for item in results)
    total = len(results)
    success = counts.get("success", 0)
    sensor_names = sorted({b.sensor.kind for b in task.sensors})
    summary: dict[str, Any] = {
        "mode": mode,
        "task": task.name,
        "embodiment": task.embodiment.name,
        "sensors": sensor_names,
        "policy": policy_spec,
        "total": total,
        "success": success,
        "success_rate": (success / total) if total else 0.0,
        "outcomes": {key: int(counts[key]) for key in sorted(counts)},
        "episodes": [asdict(item) for item in results],
    }
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class EpisodeRunner:
    """Execute one or more episodes in a single Kit process via :class:`sim.Env`."""

    def __init__(
        self,
        task: Task,
        sim_cfg: Any,
        *,
        policy: Policy,
        max_steps: int | None = None,
        record_every: int = 2,
        settle_steps: int | None = None,
        settle_converge: bool = False,
        optical_backend: Literal["taxim", "procedural"] = "taxim",
        taxim_device: str = "cuda:0",
        evaluate_success: bool = True,
    ) -> None:
        self._task = task
        self._sim_cfg = sim_cfg
        self._policy = policy
        self._max_steps = max_steps
        self._record_every = record_every
        self._settle_steps = settle_steps
        self._settle_converge = settle_converge
        self._optical_backend = optical_backend
        self._taxim_device = taxim_device
        self._evaluate_success = evaluate_success
        self._roles = [cam.role for cam in task.cameras]

    def run_batch(
        self,
        *,
        seeds: Sequence[int],
        run_dir: Path,
        record_hdf5: bool,
        render_videos: bool,
        video_fps: int | None = None,
        single_layout: bool = False,
    ) -> list[EpisodeResult]:
        """Run ``seeds`` sequentially inside one :class:`sim.Env` instance."""
        results: list[EpisodeResult] = []
        stream_fps = video_fps or max(
            1, round(1.0 / (float(self._sim_cfg.dt) * self._record_every))
        )
        with sim.Env(
            self._task,
            self._sim_cfg,
            max_steps=self._max_steps,
            settle_steps=self._settle_steps,
            settle_converge=self._settle_converge,
            optical_backend=self._optical_backend,
            taxim_device=self._taxim_device,
            evaluate_success=self._evaluate_success,
        ) as env:
            for seed in seeds:
                episode_path, video_path = _episode_paths(
                    run_dir=run_dir,
                    seed=seed,
                    single_layout=single_layout,
                    record_hdf5=record_hdf5,
                    render_videos=render_videos,
                )
                result = self._run_one(
                    env=env,
                    seed=seed,
                    run_id=f"{run_dir.name}:seed_{seed}",
                    episode_path=episode_path,
                    video_path=video_path,
                    stream_fps=stream_fps,
                    video_fps=video_fps,
                )
                results.append(result)
        return results

    def _run_one(
        self,
        *,
        env: sim.Env,
        seed: int,
        run_id: str,
        episode_path: Path | None,
        video_path: Path | None,
        stream_fps: int,
        video_fps: int | None,
    ) -> EpisodeResult:
        started = time.perf_counter()
        with run_logger(task=self._task.name, seed=seed, run_id=run_id) as log:
            obs = env.reset(seed=seed, logger=log.task)
            outcome: Outcome = "unknown"
            steps_taken = 0
            recorded_frames = 0
            error_text: str | None = None

            writer: Hdf5EpisodeWriter | None = None
            stream_video: VideoStreamWriter | None = None
            if episode_path is not None:
                episode_path.parent.mkdir(parents=True, exist_ok=True)
                episode_id = (
                    episode_path.parent.parent.name
                    if episode_path.parent.name.startswith("seed_")
                    else episode_path.parent.name
                )
                meta = build_episode_meta(
                    self._task,
                    env,
                    seed=seed,
                    episode_id=episode_id,
                )
                writer = Hdf5EpisodeWriter(episode_path, meta)
            elif video_path is not None:
                stream_video = VideoStreamWriter(video_path, fps=stream_fps)

            try:
                try:
                    self._policy.reset(self._task, obs, world=env.scene)
                except Exception as exc:
                    log.task.exception("policy error in factory")
                    outcome = "policy_error"
                    error_text = f"{type(exc).__name__}: {exc}"
                else:
                    outcome, steps_taken, recorded_frames, error_text = (
                        self._rollout_loop(
                            env=env,
                            initial_obs=obs,
                            writer=writer,
                            stream_video=stream_video,
                            logger=log.task,
                        )
                    )
                if writer is not None:
                    writer.set_outcome(outcome)
            finally:
                if writer is not None:
                    writer.close()
                if stream_video is not None:
                    written_frames = stream_video.frame_count
                    stream_video.close()
                    if written_frames == 0:
                        video_path = None

            if (
                episode_path is not None
                and video_path is not None
                and recorded_frames >= 2
            ):
                render_video(episode_path, video_path, video_fps)
            elif episode_path is not None and video_path is not None:
                log.run.warning(
                    "skipping video render for seed=%d with only %d recorded frame(s)",
                    seed,
                    recorded_frames,
                )
                video_path = None

            duration_s = time.perf_counter() - started
            log.run.info(
                "episode done seed=%d outcome=%s steps=%d frames=%d duration=%.2fs",
                seed,
                outcome,
                steps_taken,
                recorded_frames,
                duration_s,
            )
            return EpisodeResult(
                seed=seed,
                outcome=outcome,
                steps=steps_taken,
                recorded_frames=recorded_frames,
                duration_s=duration_s,
                instruction=env.randomization.instruction,
                episode_path=str(episode_path) if episode_path is not None else None,
                video_path=str(video_path) if video_path is not None else None,
                error=error_text,
            )

    def _rollout_loop(
        self,
        *,
        env: sim.Env,
        initial_obs: sim.EnvObservation,
        writer: Hdf5EpisodeWriter | None,
        stream_video: VideoStreamWriter | None,
        logger: logging.LoggerAdapter[logging.Logger],
    ) -> tuple[Outcome, int, int, str | None]:
        obs = initial_obs
        recorded_frames = 0
        steps_taken = 0
        while True:
            try:
                action = self._policy.act(obs, world=env.scene)
            except Exception as exc:
                logger.exception("policy error in step")
                logger.warning("outcome=policy_error reason=policy-exception")
                return (
                    "policy_error",
                    steps_taken,
                    recorded_frames,
                    f"{type(exc).__name__}: {exc}",
                )
            if action is None:
                outcome: Outcome = "fail" if self._evaluate_success else "unknown"
                if self._evaluate_success:
                    logger.warning("outcome=fail reason=per-step-success-never-true")
                return outcome, steps_taken, recorded_frames, None
            step_result = env.step(action)
            steps_taken = step_result.step
            obs = step_result.obs
            if obs.physics_step % self._record_every == 0:
                if writer is not None:
                    writer.append(frame_from_observation(env, obs))
                elif stream_video is not None:
                    left_m, right_m = layout_tactile_markers(obs.tactile)
                    panel = layout_images(
                        obs.images,
                        self._roles,
                        marker_left=left_m,
                        marker_right=right_m,
                    )
                    stream_video.append_frame(panel)
                recorded_frames += 1
            if not self._evaluate_success:
                if steps_taken >= env.max_steps:
                    return "unknown", steps_taken, recorded_frames, None
                continue
            if step_result.success:
                logger.info(
                    "outcome=success reason=per-step-success step=%d",
                    steps_taken,
                )
                return "success", steps_taken, recorded_frames, None
            if step_result.terminated:
                reason = step_result.info.get("fracture_reason", "terminated")
                logger.warning(
                    "outcome=fail reason=%s step=%d",
                    reason,
                    steps_taken,
                )
                return "fail", steps_taken, recorded_frames, str(reason)
            if step_result.truncated:
                logger.warning("policy hit step limit steps=%d", env.max_steps)
                logger.warning("outcome=timeout reason=step-limit")
                return "timeout", steps_taken, recorded_frames, None


def _episode_paths(
    *,
    run_dir: Path,
    seed: int,
    single_layout: bool,
    record_hdf5: bool,
    render_videos: bool,
) -> tuple[Path | None, Path | None]:
    if record_hdf5:
        base_dir = run_dir if single_layout else run_dir / f"seed_{seed:04d}"
        episode_path = base_dir / "episode.h5"
        video_path = base_dir / "video.mp4" if render_videos else None
        return episode_path, video_path
    video_path = run_dir / "videos" / f"seed_{seed:04d}.mp4" if render_videos else None
    return None, video_path

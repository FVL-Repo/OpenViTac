from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import openvitac_sim as sim
from openvitac_cli.policy import ExpertPolicyAdapter, IdlePolicy
from openvitac_cli.runner import (
    EmbodimentName,
    EpisodeRunner,
    parse_seeds,
    resolve_task,
    run_directory,
    tactile_config,
    tactile_meta,
    tactile_payload,
    write_summary,
)
from openvitac_cli.tee import tee_output
from openvitac_spec import SensorKind
from openvitac_tactile.config import TactileCfg
from openvitac_tasks import (
    TASKS,
    EpisodeRandomization,
    Task,
    TaskContext,
    TaskName,
    context_for,
)

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg

    from openvitac_tasks import (
        Action,
        SuccessFn,
    )
    from openvitac_tasks.expert import ArmHandle, ExpertWorld


def _scene_implements_expert_world(scene: sim.Scene) -> ExpertWorld:
    """Static conformance assertion: ``sim.Scene`` structurally satisfies the
    tasks-side ``ExpertWorld`` protocol, and ``scene.arm`` satisfies ``ArmHandle``
    (arm motion/sensing plus the capability-gated gripper handle). sim must not
    import tasks, so the check lives here; it is never called at runtime."""
    world: ExpertWorld = scene
    arm: ArmHandle = world.arm
    _ = arm.gripper
    return world


if TYPE_CHECKING:
    _ = _scene_implements_expert_world

type _TaskLogger = logging.LoggerAdapter[logging.Logger]

_DT = 1 / 120
_SIM_DT_US = int(_DT * 1e6)
_DEFAULT_STEPS = 10
# Physics/control run at 120 Hz; recording defaults to every 2nd physics step
# (60 Hz). --record-every 1 records all 120 Hz steps, 4 records 30 Hz.
_DEFAULT_RECORD_EVERY = 2
# Pre-rollout physics settling: real PhysX+UIPC steps after reset and DR, before
# the episode clock starts. 0 skips settling.
_DEFAULT_SETTLE_STEPS = 20
# Opt-in convergence criterion: pose-delta over this many real settle steps.
# Off by default; fixed 20 steps remains the episode default.
_SETTLE_WINDOW = 5
_SETTLE_POS_EPS_M = 1e-4
_SETTLE_ROT_EPS_RAD = 1e-3

_tactile_config = tactile_config
_tactile_meta = tactile_meta
_tactile_payload = tactile_payload


def _effective_settle_steps(task: Task, override: int | None) -> int:
    """CLI override when given, otherwise the task's pre-rollout default."""
    steps = task.settle_steps if override is None else override
    if steps < 0:
        raise ValueError(f"--settle-steps must be non-negative, got {steps}")
    return steps


def _apply_action(scene: sim.Scene, action: Action) -> None:
    """Stage the action's explicit EE and gripper targets; do not step."""
    scene.arm.set_ee_target(action.ee_pos, action.ee_quat)
    scene.arm.gripper.set_target(action.gripper_qpos)


def _tick_success(
    success: SuccessFn, ctx: TaskContext
) -> Callable[[], bool]:
    """Return a lazy per-episode success reader.

    The iterator is created on the first read, after the first physics step,
    and advanced on every later read, so the success generator keeps its local
    verdict state across ticks.  Creation and every read stay inside the
    rollout's try block, so failures are logged and the sink is cleaned up.
    """
    source: Iterator[bool] | None = None

    def read() -> bool:
        nonlocal source
        if source is None:
            result = success(ctx)
            if not isinstance(result, Iterator):
                raise TypeError(
                    "per-tick success must return an Iterator[bool]"
                )
            source = result
        return bool(next(source, False))

    return read


def _run_expert_rollout(
    scene: sim.Scene,
    task: Task,
    *,
    steps: int,
    sink: Callable[[sim.SceneObservation], None],
    record_every: int,
    logger: _TaskLogger | None = None,
) -> Literal["success", "fail", "timeout", "policy_error"]:
    """Drive an explicit per-tick policy: apply action, then step once.

    The collector owns the episode context: it builds one
    :class:`TaskContext` here, hands the task to its ``expert`` factory and the
    context to its ``success`` check, so both sides of a task read the same
    episode.  ``success`` runs after every physics step; the first True latches
    the outcome, records the 1-based success step, and stops the rollout.
    ``steps`` is the safety cap and maps to ``timeout``.  Exceptions from
    building the policy or from its ``step`` are policy errors: the traceback is
    logged and the episode is finalized with ``outcome=policy_error``;
    success-reader failures keep propagating.
    """
    if logger is not None:
        logger.info(
            "expert start steps=%d mode=expert-policy record_every=%d",
            steps,
            record_every,
        )
    ctx = context_for(scene, task)
    read_success = _tick_success(task.success, ctx)
    scene.set_step_sink(sink, every=record_every)
    scene.set_step_limit(steps)
    timed_out = False
    policy_error = False
    success_step: int | None = None
    tick = 0
    try:
        try:
            policy = task.expert(task)
        except Exception:
            if logger is not None:
                logger.exception("policy error in factory")
            policy_error = True
        else:
            while True:
                try:
                    action = policy.step(scene)
                except Exception:
                    if logger is not None:
                        logger.exception("policy error in step")
                    policy_error = True
                    break
                if action is None:
                    break
                _apply_action(scene, action)
                scene.step()
                tick += 1
                try:
                    done = read_success()
                except Exception:
                    if logger is not None:
                        logger.exception("success evaluator failed; re-raising")
                    raise
                if done:
                    success_step = tick
                    break
    except sim.StepLimitExceeded:
        timed_out = True
        if logger is not None:
            logger.warning("expert hit step limit steps=%d", steps)
    except Exception:
        if logger is not None:
            logger.exception("rollout failed; re-raising")
        raise
    finally:
        scene.set_step_sink(None)
    if policy_error:
        if logger is not None:
            logger.warning("outcome=policy_error reason=expert-exception")
        return "policy_error"
    if success_step is not None:
        if logger is not None:
            logger.info(
                "outcome=success reason=per-step-success step=%d", success_step
            )
        return "success"
    if timed_out:
        if logger is not None:
            logger.warning("outcome=timeout reason=step-limit")
        return "timeout"
    if logger is not None:
        logger.warning("outcome=fail reason=per-step-success-never-true")
    return "fail"


def _validate_run_parameters(
    *,
    steps: int | None,
    seed: int,
    no_video: bool,
    expert: bool,
    record_every: int,
    timeout_s: float = 20.0,
) -> int:
    """Validate CLI run parameters before the app launches; return the step budget.

    Rejecting bad input here avoids a Kit startup and ensures no Scene or
    tactile worker is ever created for a run that cannot produce its output.
    """
    if record_every <= 0:
        raise ValueError(f"--record-every must be positive, got {record_every}")
    if seed < 0:
        raise ValueError(f"--seed must be non-negative, got {seed}")
    limit = (
        steps
        if steps is not None
        else (sim.steps_for_timeout(timeout_s, _DT) if expert else _DEFAULT_STEPS)
    )
    if steps is not None and steps < 1:
        raise ValueError(f"--steps must be at least 1, got {steps}")
    if not no_video:
        # render_video needs at least two frame timestamps to infer fps.
        recorded_frames = (limit + record_every - 1) // record_every
        if recorded_frames < 2:
            raise ValueError(
                f"video needs at least two recorded frames, but --steps {limit} "
                f"at --record-every {record_every} records {recorded_frames}; "
                "increase --steps (or use --record-every 1) or pass --no-video"
            )
    return limit


def _seed_run(seed: int) -> int:
    """Seed every RNG the rollout touches once the sim app is up.

    ``isaaclab`` (including ``isaaclab.utils.seed``) must not be imported
    before ``sim.launch``: importing its modules/configs early poisons the Kit
    launch.  The app is already running here, and this still precedes task
    setup and any rollout sampling.
    """
    from isaaclab.utils.seed import configure_seed

    return configure_seed(seed, torch_deterministic=True)


def _open_scene(
    task: TaskName,
    sim_cfg: SimulationCfg,
    *,
    tactile: bool,
    optical_backend: Literal["taxim", "procedural"],
    taxim_device: str,
    seed: int = 0,
    logger: _TaskLogger | None = None,
) -> tuple[sim.Scene, TactileCfg | None]:
    """Build the scene and its cli-side tactile plan copy.

    If post-construction capability validation fails, close the scene before
    re-raising so its tactile worker (spawned in ``Scene.__init__``) cannot
    outlive the failed run.
    """
    spec = TASKS[task]
    tactile_cfg = _tactile_config(spec) if tactile else None
    scene = sim.Scene(
        spec.scene_spec(),
        sim_cfg,
        tactile_enabled=tactile,
        optical_backend=optical_backend,
        taxim_device=taxim_device,
        seed=seed,
    )
    try:
        if logger is not None:
            scene.set_logger(logger)
        missing = spec.required_capabilities - scene.arm.gripper.capabilities
        if missing:
            raise RuntimeError(
                f"task {task!r} requires gripper capabilities {sorted(missing)} "
                f"not provided by {spec.embodiment.name!r}"
            )
    except BaseException:
        scene.close()
        raise
    return scene, tactile_cfg


def collect(
    task: TaskName,
    out: Path = Path("output"),
    steps: int | None = None,
    seed: int = 0,
    seeds: str | None = None,
    episodes: int | None = None,
    no_video: bool = False,
    video_fps: int | None = None,
    expert: bool = True,
    idle: bool = False,
    record_every: int = _DEFAULT_RECORD_EVERY,
    settle_steps: int | None = None,
    settle_converge: bool = False,
    embodiment: EmbodimentName | None = None,
    sensor: SensorKind | None = None,
    optical_backend: Literal["taxim", "procedural"] = "taxim",
    taxim_device: str = "cuda:0",
) -> None:
    """Collect one or more episodes in a single simulation launch.

    Runs the task's scripted expert by default (with ``--steps`` overriding the
    task's simulated-second ``timeout_s`` cap); pass ``--idle`` (or ``--no-expert``)
    for diagnostic zero-motion steps with ``outcome="unknown"``. Single-episode runs
    write ``episode.h5``, ``video.mp4``, ``collect.log``, and ``summary.json`` under
    a timestamped directory; multi-seed batches write per-seed subdirectories
    ``seed_<N>/``.
    """
    if settle_steps is not None and settle_steps < 0:
        raise ValueError(f"--settle-steps must be non-negative, got {settle_steps}")
    if video_fps is not None and video_fps <= 0:
        raise ValueError(f"--video-fps must be positive, got {video_fps}")

    effective_expert = False if idle else expert
    seed_list = parse_seeds(seed=seed, seeds=seeds, episodes=episodes)
    resolved_task = resolve_task(task, embodiment=embodiment, sensor=sensor)
    limit = _validate_run_parameters(
        steps=steps,
        seed=seed_list[0],
        no_video=no_video,
        expert=effective_expert,
        record_every=record_every,
        timeout_s=resolved_task.timeout_s,
    )
    scene_spec = resolved_task.scene_spec()
    tactile = bool(scene_spec.sensors)
    sim.require_tactile_worker(scene_spec.actors, tactile_worker=tactile)

    single_layout = len(seed_list) == 1 and seeds is None and episodes is None
    policy = ExpertPolicyAdapter() if effective_expert else IdlePolicy()
    policy_label = "expert" if effective_expert else "idle"
    run_dir = run_directory(out, resolved_task.name)
    with (
        tee_output(run_dir / "collect.log"),
        sim.launch(dt=_DT) as sim_cfg,
    ):
        try:
            runner = EpisodeRunner(
                resolved_task,
                sim_cfg,
                policy=policy,
                max_steps=(
                    steps
                    if steps is not None
                    else (None if effective_expert else limit)
                ),
                record_every=record_every,
                settle_steps=settle_steps,
                settle_converge=settle_converge,
                optical_backend=optical_backend,
                taxim_device=taxim_device,
                evaluate_success=effective_expert,
            )
            results = runner.run_batch(
                seeds=seed_list,
                run_dir=run_dir,
                record_hdf5=True,
                render_videos=not no_video,
                video_fps=video_fps,
                single_layout=single_layout,
            )
            summary = write_summary(
                run_dir / "summary.json",
                mode="collect",
                task=resolved_task,
                policy_spec=policy_label,
                results=results,
            )
            print(
                f"openvitac collect: task={resolved_task.name} "
                f"episodes={summary['total']} "
                f"success={summary['success']}/{summary['total']} "
                f"-> {run_dir.resolve()}",
                flush=True,
            )
        finally:
            policy.close()


def _prepare_episode(
    scene: sim.Scene,
    randomization: EpisodeRandomization,
    settle_steps: int,
    settle_window: int | None,
) -> dict[str, float | str]:
    """Reset, settle, then snapshot actual poses before rollout."""
    return sim.prepare_episode_scene(
        scene,
        randomization,
        settle_steps=settle_steps,
        settle_window=settle_window,
        pos_eps=_SETTLE_POS_EPS_M,
        rot_eps=_SETTLE_ROT_EPS_RAD,
        warmup_steps=5,
    )


def _record(
    task: TaskName,
    scene: sim.Scene,
    tactile_cfg: TactileCfg | None,
    episode: Path,
    steps: int,
    seed: int,
    expert: bool,
    *,
    record_every: int,
    settle_steps: int | None,
    settle_window: int | None,
    logger: Any = None,
) -> tuple[int, int]:
    """Run one episode with an already built scene; return (frames, cameras)."""
    from openvitac_data import (
        SCHEMA_VERSION,
        ActionSpec,
        CameraMeta,
        EpisodeExtra,
        EpisodeMeta,
        Frame,
        Hdf5EpisodeWriter,
        PinholeIntrinsics,
    )

    spec = TASKS[task]
    tactile = tactile_cfg is not None
    effective_settle_steps = _effective_settle_steps(spec, settle_steps)
    try:
        randomization = spec.setup(seed, logger=logger)
    except Exception:
        if logger is not None:
            logger.exception("task setup failed; re-raising")
        raise
    roles = {camera.prim_path: camera.role for camera in spec.cameras}
    randomization_meta = _prepare_episode(
        scene, randomization, effective_settle_steps, settle_window
    )
    tactile_meta_tuple = ()
    object_meta_tuple = ()
    if tactile_cfg is not None:
        episode_cfg = scene.tactile_episode_cfg or tactile_cfg
        pad_surfaces = scene.tactile_pad_surfaces()
        if not pad_surfaces:
            raise RuntimeError("tactile bridge is unavailable after Scene.reset()")
        tactile_meta_tuple, object_meta_tuple = _tactile_meta(
            episode_cfg,
            pad_world_frames=scene.tactile_pad_world_frames(),
            pad_surfaces=pad_surfaces,
            depth_specs=scene.tactile_depth_specs,
            camera_frames=scene.tactile_camera_frames(),
        )
    joint_names = scene.arm.joint_names
    cameras = tuple(
        CameraMeta(
            role=camera.role,
            prim_path=camera.prim_path,
            width=camera.width,
            height=camera.height,
            pos=camera.pos,
            rot=camera.rot,
            intrinsics=(
                None
                if camera.intrinsics is None
                else PinholeIntrinsics(
                    focal_length=camera.intrinsics.focal_length,
                    focus_distance=camera.intrinsics.focus_distance,
                    horizontal_aperture=camera.intrinsics.horizontal_aperture,
                    clipping_range=camera.intrinsics.clipping_range,
                )
            ),
            mount=camera.mount,
        )
        for camera in spec.cameras
    )
    sim_dt_us = _SIM_DT_US
    meta = EpisodeMeta(
        schema_version=SCHEMA_VERSION,
        task_id=spec.name,
        sim_dt=sim_dt_us,
        joint_names=joint_names,
        cameras=cameras,
        action=ActionSpec(representation="abs_joint_pos", joint_names=joint_names),
        extra=EpisodeExtra(
            seed=seed,
            instruction=randomization.instruction,
            outcome="unknown",
            randomization=randomization_meta,
        ),
        episode_id=episode.parent.name,
        tactile_status="ok" if tactile else "disabled",
        tactile=tactile_meta_tuple,
        objects=object_meta_tuple,
    )

    with Hdf5EpisodeWriter(episode, meta) as writer:

        def sink(obs: sim.SceneObservation) -> None:
            timestamp_us = obs.physics_step * sim_dt_us
            tactile_frames = None
            object_frames = None
            if tactile:
                assert tactile_cfg is not None
                if obs.tactile is None:
                    raise RuntimeError("tactile observation is unavailable")
                tactile_frames, object_frames = _tactile_payload(
                    obs.tactile,
                    timestamp_us=timestamp_us,
                    object_prim_paths={
                        obj.name: obj.prim_path for obj in tactile_cfg.objects
                    },
                    object_authorities={
                        obj.name: obj.authority for obj in tactile_cfg.objects
                    },
                    pose_reader=scene.object_pose,
                    camera_poses=obs.tactile_cameras,
                    render_poses=obs.tactile_objects,
                )
            frame = Frame(
                images={
                    roles[prim_path]: image for prim_path, image in obs.rgb.items()
                },
                joint_pos=obs.joint_pos,
                joint_vel=obs.joint_vel,
                action=obs.action,
                tactile=tactile_frames,
                objects=object_frames,
                timestamp_us=timestamp_us,
            )
            writer.append(frame)

        if not expert:
            scene.collect(sink, steps=steps, every=record_every)
            return writer.frame_count, len(cameras)

        outcome = _run_expert_rollout(
            scene,
            spec,
            steps=steps,
            sink=sink,
            record_every=record_every,
            logger=logger,
        )
        writer.set_outcome(outcome)
        return writer.frame_count, len(cameras)

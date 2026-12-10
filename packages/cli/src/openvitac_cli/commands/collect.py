from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import openvitac_sim as sim
from openvitac_cli.policy import ExpertPolicyAdapter, IdlePolicy
from openvitac_cli.runner import (
    EmbodimentName,
    EpisodeRunner,
    parse_seeds,
    resolve_task,
    run_directory,
    write_summary,
)
from openvitac_cli.tee import tee_output
from openvitac_spec import SensorKind
from openvitac_tasks import TaskName

if TYPE_CHECKING:
    from openvitac_tasks.expert import ArmHandle, ExpertWorld


def _scene_implements_expert_world(scene: sim.Scene) -> ExpertWorld:
    """Static conformance check: ``sim.Scene`` satisfies ``ExpertWorld``."""
    world: ExpertWorld = scene
    arm: ArmHandle = world.arm
    _ = arm.gripper
    return world


if TYPE_CHECKING:
    _ = _scene_implements_expert_world

_DT = 1 / 120
_DEFAULT_STEPS = 10
_DEFAULT_RECORD_EVERY = 2


def _validate_run_parameters(
    *,
    steps: int | None,
    seed: int,
    no_video: bool,
    expert: bool,
    record_every: int,
    timeout_s: float = 20.0,
) -> int:
    """Validate CLI parameters before launching Isaac Kit; return step budget."""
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
        recorded_frames = (limit + record_every - 1) // record_every
        if recorded_frames < 2:
            raise ValueError(
                f"video needs at least two recorded frames, but --steps {limit} "
                f"at --record-every {record_every} records {recorded_frames}; "
                "increase --steps (or use --record-every 1) or pass --no-video"
            )
    return limit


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
    """Collect one or more episodes in a single simulation launch."""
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

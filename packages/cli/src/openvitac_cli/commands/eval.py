"""``openvitac eval``: evaluate scripted, WebSocket, or Python policies."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import openvitac_sim as sim
from openvitac_cli.policy import ControlMode, resolve_policy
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

_DT = 1 / 120
_DEFAULT_RECORD_EVERY = 2


def eval_cmd(
    task: TaskName,
    *,
    policy: str = "expert",
    out: Path = Path("eval_output"),
    steps: int | None = None,
    seed: int = 0,
    seeds: str | None = None,
    episodes: int | None = None,
    no_video: bool = False,
    video_fps: int | None = None,
    record_every: int = _DEFAULT_RECORD_EVERY,
    settle_steps: int | None = None,
    settle_converge: bool = False,
    embodiment: EmbodimentName | None = None,
    sensor: SensorKind | None = None,
    optical_backend: Literal["taxim", "procedural"] = "taxim",
    taxim_device: str = "cuda:0",
    open_loop_horizon: int = 8,
    control_mode: ControlMode = "abs_joint",
    image_size: int = 224,
    send_tactile: bool = True,
    tactile_history_frames: int = 1,
    tactile_history_stride: int = 2,
    action_repeat: int = 1,
) -> None:
    """Evaluate a policy across one or more seeds in a single simulation launch.

    Supported ``--policy`` values:
    - ``expert``: the task's built-in scripted expert.
    - ``ws://host:port`` or ``wss://host:port``: OpenPI WebSocket inference server.
    - ``module.path:callable``: user Python callable, class, or policy object.
    """
    if steps is not None and steps < 1:
        raise ValueError(f"--steps must be at least 1, got {steps}")
    if record_every <= 0:
        raise ValueError(f"--record-every must be positive, got {record_every}")
    if settle_steps is not None and settle_steps < 0:
        raise ValueError(f"--settle-steps must be non-negative, got {settle_steps}")
    if video_fps is not None and video_fps <= 0:
        raise ValueError(f"--video-fps must be positive, got {video_fps}")

    seed_list = parse_seeds(seed=seed, seeds=seeds, episodes=episodes)
    resolved_task = resolve_task(task, embodiment=embodiment, sensor=sensor)
    scene_spec = resolved_task.scene_spec()
    sim.require_tactile_worker(
        scene_spec.actors, tactile_worker=bool(scene_spec.sensors)
    )
    policy_obj = resolve_policy(
        policy,
        open_loop_horizon=open_loop_horizon,
        control_mode=control_mode,
        image_size=image_size,
        send_tactile=send_tactile,
        tactile_history_frames=tactile_history_frames,
        tactile_history_stride=tactile_history_stride,
        record_every=record_every,
        action_repeat=action_repeat,
    )

    run_dir = run_directory(out, f"{resolved_task.name}_eval")
    with (
        tee_output(run_dir / "eval.log"),
        sim.launch(dt=_DT) as sim_cfg,
    ):
        try:
            runner = EpisodeRunner(
                resolved_task,
                sim_cfg,
                policy=policy_obj,
                max_steps=steps,
                record_every=record_every,
                settle_steps=settle_steps,
                settle_converge=settle_converge,
                optical_backend=optical_backend,
                taxim_device=taxim_device,
                evaluate_success=True,
            )
            results = runner.run_batch(
                seeds=seed_list,
                run_dir=run_dir,
                record_hdf5=False,
                render_videos=not no_video,
                video_fps=video_fps,
                single_layout=False,
            )
            summary = write_summary(
                run_dir / "summary.json",
                mode="eval",
                task=resolved_task,
                policy_spec=policy,
                results=results,
            )
            print(
                f"openvitac eval: task={resolved_task.name} policy={policy} "
                f"success={summary['success']}/{summary['total']} "
                f"({summary['success_rate'] * 100:.1f}%) -> {run_dir.resolve()}",
                flush=True,
            )
        finally:
            policy_obj.close()

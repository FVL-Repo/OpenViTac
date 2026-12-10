"""Convert simulation episodes, compute statistics, train, or serve OpenVTLA."""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

from config import (
    ACTION_HORIZON,
    BATCH_SIZE,
    DATA,
    MODELS,
    OUTPUTS,
    ROOT,
    RUNTIME,
    TASK_ALIASES,
    TASKS,
    WEIGHTS,
    normalize_task,
    steps_for,
)

os.environ["HF_LEROBOT_HOME"] = str(DATA / "lerobot")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(RUNTIME / "scripts"))


def parse_args() -> argparse.Namespace:
    choices = (*TASKS, *TASK_ALIASES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("convert", "stats", "train", "serve", "show"))
    parser.add_argument("--task", required=True, choices=choices)
    parser.add_argument("--model", choices=MODELS, default="openvtla")
    parser.add_argument("--exp-name", default="run1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hdf5-dir", type=Path, help="Override input HDF5 dir")
    parser.add_argument(
        "--task-prompt",
        help="Override each episode's instruction during conversion",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--max-frames", type=int, help="Limit statistics for debugging"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint step directory to serve (default: latest under OUTPUTS)",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def validate(args: argparse.Namespace) -> None:
    if args.exp_name in ("", ".", "..") or Path(args.exp_name).name != args.exp_name:
        raise ValueError("Experiment name must be a single directory name")
    if args.num_workers < 0:
        raise ValueError("num-workers must be nonnegative")
    if args.max_frames is not None and args.max_frames < BATCH_SIZE:
        raise ValueError("max-frames must be at least the batch size")
    if args.resume and args.mode != "train":
        raise ValueError("--resume is only valid for training")
    if args.port <= 0:
        raise ValueError("--port must be positive")


def build_config(args: argparse.Namespace):
    from openpi.policies import sim_policy
    from openpi.training import config as cfg

    task = normalize_task(args.task)
    base = cfg.make_anytouch2_config(
        task,
        anytouch_checkpoint_path=str(WEIGHTS / "anytouch2" / "checkpoint-4frames.pth"),
        pytorch_weight_path=str(WEIGHTS / "pi05_base_pytorch"),
    )
    if args.model == "pi05":
        base = dataclasses.replace(
            base,
            model=dataclasses.replace(
                base.model,
                image_keys=sim_policy.VISION_IMAGE_KEYS,
                tactile_encoder_type="siglip",
            ),
            data=cfg.LeRobotSimVisionDataConfig(
                repo_id=task,
                base_config=cfg.DataConfig(prompt_from_task=True),
                state_dim=8,
                output_action_dim=8,
                delta_joint_actions=True,
            ),
        )
    return dataclasses.replace(
        base,
        name=args.model,
        assets_base_dir=str(DATA / "stats"),
        checkpoint_base_dir=str(OUTPUTS),
        exp_name=f"{task}/{args.exp_name}",
        batch_size=BATCH_SIZE,
        num_workers=args.num_workers,
        num_train_steps=steps_for(args.task),
        resume=args.resume,
        wandb_enabled=False,
    )


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def main() -> None:
    args = parse_args()
    validate(args)
    task = normalize_task(args.task)
    hdf5_dir = args.hdf5_dir.resolve() if args.hdf5_dir else (DATA / "hdf5" / task)
    if args.mode == "show":
        print(
            json.dumps(
                {
                    "task": task,
                    "model": args.model,
                    "steps": steps_for(args.task),
                    "batch_size": BATCH_SIZE,
                    "action_horizon": ACTION_HORIZON,
                    "hdf5": str(hdf5_dir),
                    "lerobot": str(DATA / "lerobot" / task),
                },
                indent=2,
            )
        )
        return
    if args.mode == "convert":
        converter = (
            RUNTIME / "examples/anytouch2/convert_univtac_sim_delta_eef_to_lerobot.py"
        )
        command = [
            sys.executable,
            str(converter),
            "--hdf5-dir",
            str(hdf5_dir),
            "--output-dir",
            str(DATA / "lerobot" / task),
            "--repo-id",
            task,
            "--control-mode",
            "abs_joint",
        ]
        if args.task_prompt:
            command.extend(["--task-prompt", args.task_prompt])
        subprocess.run(command, cwd=ROOT, check=True)
        return
    if args.mode == "serve":
        from openpi.policies import policy_config
        from openpi.serving import websocket_policy_server

        config = build_config(args)
        ckpt_dir = args.checkpoint or (
            OUTPUTS
            / args.model
            / task
            / args.exp_name
            / str(config.num_train_steps - 1)
        )
        policy = policy_config.create_trained_policy(config, ckpt_dir)
        server = websocket_policy_server.WebsocketPolicyServer(
            policy,
            host=args.host,
            port=args.port,
            metadata={"model": args.model, "task": task},
        )
        server.serve_forever()
        return

    dataset_dir = DATA / "lerobot" / task
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}; run convert first")
    if args.mode == "train":
        require_file(DATA / "stats" / args.model / task / "norm_stats.json")
        if args.model == "openvtla":
            require_file(WEIGHTS / "anytouch2" / "checkpoint-4frames.pth")
        if not args.resume:
            require_file(WEIGHTS / "pi05_base_pytorch" / "model.safetensors")
    config = build_config(args)
    if args.mode == "stats":
        from compute_norm_stats import compute

        compute(config, args.max_frames)
    else:
        from train_pytorch import train_loop

        train_loop(config)


if __name__ == "__main__":
    main()

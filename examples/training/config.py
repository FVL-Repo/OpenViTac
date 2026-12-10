"""Shared task names and paths for OpenViTac simulation training."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = Path(__file__).resolve().parent
RUNTIME = TRAINING_DIR / "openpi_runtime"
DATA = ROOT / "data" / "training"
WEIGHTS = ROOT / "weights"
OUTPUTS = ROOT / "outputs" / "training"

TASKS = {
    "empty_can_selection": "Empty-Can Selection",
    "gear_assembly": "Gear Assembly",
    "hardness_classification": "Hardness Classification",
    "insert_block": "Insert Block",
    "insert_USB": "Insert USB",
    "pull_drawer": "Pull Drawer",
    "roughness_classification": "Roughness Classification",
    "roughness_guided_regrasp": "Roughness-Guided Regrasp",
    "weight_classification": "Weight Classification",
}

TASK_ALIASES = {
    "ecs": "empty_can_selection",
    "ga": "gear_assembly",
    "hc": "hardness_classification",
    "in_b_v1": "insert_block",
    "in_b_v2": "insert_block",
    "in_usb": "insert_USB",
    "pd": "pull_drawer",
    "rc": "roughness_classification",
    "rr": "roughness_guided_regrasp",
    "wc": "weight_classification",
}

MODELS = ("pi05", "openvtla")
BATCH_SIZE = 64
ACTION_HORIZON = 50


def normalize_task(task: str) -> str:
    """Resolve a canonical task name or legacy short alias to a task id."""
    if task in TASKS:
        return task
    if task in TASK_ALIASES:
        return TASK_ALIASES[task]
    raise ValueError(f"Unknown task: {task}")


def steps_for(task: str) -> int:
    canonical = normalize_task(task)
    if task == "in_b_v2" or canonical == "insert_block":
        return 20_000 if task == "in_b_v2" else 10_000
    return 10_000

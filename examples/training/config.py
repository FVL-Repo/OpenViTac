"""Shared task names and paths for OpenViTac simulation training."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = Path(__file__).resolve().parent
RUNTIME = TRAINING_DIR / "openpi_runtime"
DATA = ROOT / "data" / "training"
WEIGHTS = ROOT / "weights"
OUTPUTS = ROOT / "outputs" / "training"

TASKS = {
    "wc": "Weight Classification",
    "hc": "Hardness Classification",
    "rc": "Roughness Classification",
    "rr": "Roughness-Guided Regrasp",
    "ecs": "Empty-Can Selection",
    "gc": "Grasp Chip",
    "ga": "Gear Assembly",
    "pd": "Pull Drawer",
    "in_usb": "Insert USB",
    "in_b_v1": "Insert Block v1",
    "in_b_v2": "Insert Block v2",
}

TASK_ALIASES = {
    "weight_classification": "wc",
    "hardness_classification": "hc",
    "roughness_classification": "rc",
    "roughness_guided_regrasp": "rr",
    "empty_can_selection": "ecs",
    "grasp_chip": "gc",
    "gear_assembly": "ga",
    "pull_drawer": "pd",
    "insert_USB": "in_usb",
    "insert_block": "in_b_v1",
    "insert_block_v1": "in_b_v1",
    "insert_block_v2": "in_b_v2",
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
    return 20_000 if normalize_task(task) == "in_b_v2" else 10_000

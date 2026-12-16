from typing import Literal

from .base import Task
from .tasks import (
    EmptyCanSelection,
    GearAssembly,
    GraspChip,
    HardnessClassification,
    InsertBlock,
    InsertUsb,
    PullDrawer,
    RoughnessClassification,
    RoughnessGuidedRegrasp,
    WeightClassification,
)

TaskName = Literal[
    "empty_can_selection",
    "gear_assembly",
    "grasp_chip",
    "hardness_classification",
    "insert_block",
    "insert_USB",
    "pull_drawer",
    "roughness_classification",
    "roughness_guided_regrasp",
    "weight_classification",
]

TASKS: dict[TaskName, Task] = {
    "empty_can_selection": EmptyCanSelection,
    "gear_assembly": GearAssembly,
    "grasp_chip": GraspChip,
    "hardness_classification": HardnessClassification,
    "insert_block": InsertBlock,
    "insert_USB": InsertUsb,
    "pull_drawer": PullDrawer,
    "roughness_classification": RoughnessClassification,
    "roughness_guided_regrasp": RoughnessGuidedRegrasp,
    "weight_classification": WeightClassification,
}

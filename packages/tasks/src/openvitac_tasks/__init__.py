"""openvitac_tasks: prefabricated task specs and the task registry.

Pure data only: no isaaclab, pxr, pyuipc, or sim imports.  Registry names align
with the paper abbreviations.
"""

from .base import (
    EpisodeRandomization,
    Task,
)
from .context import (
    SETTLE_TICKS,
    TaskContext,
    context_for,
)
from .expert import (
    Action,
    ExpertPolicy,
    ExpertWorld,
    GripperHandle,
    Quat,
    SuccessFn,
    TaskLogger,
    Vec3,
)
from .prefabricated import TASKS, TaskName
from .tasks import (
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

__all__ = [
    "SETTLE_TICKS",
    "TASKS",
    "Action",
    "EpisodeRandomization",
    "ExpertPolicy",
    "ExpertWorld",
    "GearAssembly",
    "GraspChip",
    "GripperHandle",
    "HardnessClassification",
    "InsertBlock",
    "InsertUsb",
    "PullDrawer",
    "Quat",
    "RoughnessClassification",
    "RoughnessGuidedRegrasp",
    "SuccessFn",
    "Task",
    "TaskContext",
    "TaskLogger",
    "TaskName",
    "Vec3",
    "WeightClassification",
    "context_for",
]

"""Prefabricated task spec instances, one module per task (paper-abbr-aligned)."""

from .empty_can_selection import EmptyCanSelection
from .gear_assembly import GearAssembly
from .grasp_chip import GraspChip
from .hardness_classification import HardnessClassification
from .insert_block import InsertBlock
from .insert_USB import InsertUsb
from .pull_drawer import PullDrawer
from .roughness_classification import RoughnessClassification
from .roughness_guided_regrasp import RoughnessGuidedRegrasp
from .weight_classification import WeightClassification

__all__ = [
    "EmptyCanSelection",
    "GearAssembly",
    "GraspChip",
    "HardnessClassification",
    "InsertBlock",
    "InsertUsb",
    "PullDrawer",
    "RoughnessClassification",
    "RoughnessGuidedRegrasp",
    "WeightClassification",
]

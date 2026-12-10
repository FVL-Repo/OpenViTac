"""Example custom Python policy compatible with ``openvitac eval --policy``.

Run:
    PYTHONPATH=. uv run openvitac eval insert_USB \\
        --policy examples.policies.custom_policy:HoldPosePolicy --steps 20 --no-video
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from openvitac_sim import EnvObservation
from openvitac_tasks import Task


class HoldPosePolicy:
    """Minimal stateful policy holding the reset arm/gripper configuration."""

    def __init__(self) -> None:
        self._target: npt.NDArray[np.float32] | None = None

    def reset(self, task: Task, obs: EnvObservation, *, world: Any = None) -> None:
        del task, world
        self._target = np.array(obs.state, dtype=np.float32, copy=True)

    def act(self, obs: EnvObservation) -> npt.NDArray[np.float32]:
        del obs
        if self._target is None:
            raise RuntimeError("HoldPosePolicy.act() called before reset()")
        return self._target

    def close(self) -> None:
        self._target = None

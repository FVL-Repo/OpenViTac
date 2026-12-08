"""The per-episode policy: it owns the context, the command and the planned steps.

A policy is built from its :class:`~openvitac_tasks.base.Task`, builds a
:class:`~openvitac_tasks.context.TaskContext` on its first tick and plans a
:class:`~openvitac_tasks.steps.Sequence` of :class:`~openvitac_tasks.steps.Step`
objects from it; each step then drives the arm until it reports itself finished,
so a task needs no phase enum, no phase transition table and no per-tick
``(state, action)`` tuples.

The step vocabulary itself lives in ``steps``, which knows the context only for
typing: that is what lets a context be built and handed to a plan without the
two modules importing each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .context import TaskContext, context_for
from .expert import Action, ExpertWorld
from .steps import Command, Sequence

if TYPE_CHECKING:
    from .base import Task


class Policy:
    """A per-tick policy: owns the context, the command and the planned steps.

    The first tick builds the episode :class:`~openvitac_tasks.context.TaskContext`
    and the plan from it, and seeds the command from the live arm, which is the
    only time the measured pose enters it; every later tick forwards the command
    to the active step and takes that step's action as the next command.
    """

    def __init__(self, task: Task) -> None:
        self.task = task
        self.ctx: TaskContext | None = None
        self.steps: Sequence | None = None
        self.command: Command | None = None

    def plan(self, ctx: TaskContext) -> Sequence:
        """The steps of one episode, sampled when the policy first runs."""
        raise NotImplementedError

    def step(self, world: ExpertWorld) -> Action | None:
        if self.ctx is None:
            self.ctx = context_for(world, self.task)
            self.steps = self.plan(self.ctx)
            pos, quat = world.arm.ee_pose()
            self.command = Command(pos, quat, world.arm.gripper.joint_pos())
        ctx, steps, command = self.ctx, self.steps, self.command
        if steps is None or command is None:
            raise AssertionError("policy ticked without a plan or a command")
        action = steps.step(ctx, command)
        if action is None:
            return None
        self.command = Command(action.ee_pos, action.ee_quat, action.gripper_qpos)
        return action

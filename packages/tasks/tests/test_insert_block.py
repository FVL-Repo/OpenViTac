"""insert_block selection/success/expert tests without Isaac."""

from __future__ import annotations

import itertools
import logging
import math
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from _tool import gsmini_tool

from openvitac_spec import GripperCapability
from openvitac_tasks import Action, TaskContext, context_for
from openvitac_tasks.motion import (
    hand_for_pad_midpoint,
    pad_close_q,
    pad_midpoint,
)
from openvitac_tasks.tasks.insert_block import (
    _BLOCK_XY_NOISE,
    _BOX,
    _CUBE,
    _GRASP_HEIGHT,
    _HALF_CYLINDER,
    _HEXAGON,
    _RELEASE_RETRACT,
    _SETTLE_DISP_M,
    _SETTLE_STEPS,
    _TOP_PLATE_LOWER_Z,
    _TOP_PLATE_UPPER_Z,
    InsertBlock,
    _BlockPolicy,
)

_TOOL = gsmini_tool()
_CLOSE_Q_BY_BLOCK = {
    actor: pad_close_q(_TOOL, cast(float, actor.span_m))
    for actor in (_CUBE, _HALF_CYLINDER, _HEXAGON)
}

_BOX_POS = (0.48, -0.12, 0.0026)
_ACTOR = {
    "cube": _CUBE,
    "half_cylinder": _HALF_CYLINDER,
    "hexagon": _HEXAGON,
}
_POSES = {
    actor.prim_path: (actor.pos, actor.rot)
    for actor in (_CUBE, _HALF_CYLINDER, _HEXAGON)
}
_POSES[_BOX.prim_path] = (_BOX_POS, (0.0, 0.0, 0.0, 1.0))
_HOLES = {
    "cube": (-0.035, 0.03),
    "half_cylinder": (0.034, -0.018117),
    "hexagon": (-0.026, -0.036),
}
_DESCRIPTIONS = {
    "cube": "blue cube",
    "half_cylinder": "blue half cylinder",
    "hexagon": "red hexagonal prism",
}


class _Gripper:
    open_qpos = 0.04
    close_qpos = 0.0

    @property
    def capabilities(self) -> frozenset[GripperCapability]:
        return frozenset({"binary_close"})

    def __init__(self, world: _World) -> None:
        self._world = world
        self._qpos = 0.02

    def set_target(self, qpos: float) -> None:
        world = self._world
        # The task commands the shape's width-derived close q, not the limit.
        if qpos == self.open_qpos:
            if self._qpos != self.open_qpos:
                world.events.append(("open", 1))
                # The real block falls through the top plate to the box floor.
                if world.holding is not None:
                    x, y, _ = world.poses[world.holding][0]
                    world.poses[world.holding] = (
                        (x, y, _BOX_POS[2] + 0.006),
                        (0.0, 0.0, 0.0, 1.0),
                    )
                world.holding = None
        elif qpos in _CLOSE_Q_BY_BLOCK.values() and qpos != self._qpos:
            world.events.append(("close", qpos))
            world.holding = world.block.prim_path
        self._qpos = qpos

    def joint_pos(self) -> float:
        return self._qpos


class _Arm:

    def joint_pos(self) -> Any:
        return None

    def gripper_contact(self, *, force_threshold: float = 1.0) -> tuple[bool, bool]:
        return (False, False)

    def __init__(self, world: _World) -> None:
        self._world = world

    @property
    def gripper(self) -> _Gripper:
        return self._world._gripper

    @property
    def tool(self) -> Any:
        return _TOOL

    def ee_pose(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        return self._world.ee, self._world.quat

    def set_ee_target(
        self,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
    ) -> None:
        world = self._world
        if world.holding is not None:
            bx, by, bz = world.poses[world.holding][0]
            world.poses[world.holding] = (
                (
                    bx + pos[0] - world.ee[0],
                    by + pos[1] - world.ee[1],
                    bz + pos[2] - world.ee[2],
                ),
                world.poses[world.holding][1],
            )
        world.ee = pos
        world.quat = quat
        world.events.append(("move", pos))


class _World:

    @property
    def logger(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(logging.getLogger(__name__))

    def __init__(self, target: str) -> None:
        self.target = target
        self.block = _ACTOR.get(target, _CUBE)
        self.poses = {prim_path: pose for prim_path, pose in _POSES.items()}
        self.ee = (0.30, 0.0, 0.30)
        self.quat = (0.0, 0.0, 0.0, 1.0)
        self.holding: str | None = None
        self.steps = 0
        self.events: list[tuple[Any, ...]] = []
        self._gripper = _Gripper(self)
        self._arm = _Arm(self)

    def apply(self, action: Action) -> None:
        self.arm.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)
        self.steps += 1

    @property
    def arm(self) -> _Arm:
        return self._arm

    def expert_param(self, name: str) -> str:
        if name == "target_block":
            return self.target
        raise KeyError(name)

    def object_pose(
        self, prim_name: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        try:
            return self.poses[prim_name]
        except KeyError:
            raise KeyError(prim_name) from None


def _policy() -> _BlockPolicy:
    """The task's registered expert, as its concrete policy type."""
    policy = InsertBlock.expert(InsertBlock)
    assert isinstance(policy, _BlockPolicy)
    return policy


def _ctx(world: _World) -> TaskContext:
    """The per-episode context the collector builds for this fake world."""
    return context_for(cast(Any, world), InsertBlock)


def _run(world: _World) -> tuple[_BlockPolicy, list[str]]:
    """Drive the registered policy and record the step that commanded each tick."""
    policy = _policy()
    steps: list[str] = []
    while True:
        action = policy.step(world)
        if action is None:
            return policy, steps
        assert policy.steps is not None
        current = policy.steps.current
        assert current is not None
        steps.append(type(current).__name__)
        world.apply(action)


def _run_until_success(world: _World) -> tuple[_BlockPolicy, bool]:
    """Drive the policy like the collector; return it at the first-true tick."""
    policy = _policy()
    verdicts = InsertBlock.success(_ctx(world))
    while True:
        action = policy.step(world)
        if action is None:
            raise AssertionError("policy ended before the success gate")
        world.apply(action)
        if next(verdicts):
            return policy, world.holding is None


def _fires(verdicts: Iterator[bool], ticks: int = _SETTLE_STEPS) -> bool:
    """Advance at most ``ticks`` verdicts; whether the settle gate fires."""
    return any(itertools.islice(verdicts, ticks))


class InsertBlockTests(unittest.TestCase):
    def test_randomizer_samples_all_targets_and_keeps_blocks_on_table(self) -> None:
        seen: set[str] = set()
        for seed in range(10):
            randomization = InsertBlock.setup(seed)
            target = randomization.metadata["target_block"]
            assert isinstance(target, str)
            seen.add(target)
            self.assertEqual(
                randomization.instruction,
                f"Insert the {_DESCRIPTIONS[target]} into the matching hole in "
                "the yellow box.",
            )
            self.assertNotIn(
                "/World/actors/box_with_holes_yellow", randomization.actor_poses
            )
            for block in _ACTOR.values():
                pose = randomization.actor_poses[block.prim_path]
                self.assertAlmostEqual(pose.position[2], block.pos[2])
                self.assertLessEqual(
                    abs(pose.position[0] - block.pos[0]), _BLOCK_XY_NOISE
                )
                self.assertLessEqual(
                    abs(pose.position[1] - block.pos[1]), _BLOCK_XY_NOISE
                )
        self.assertEqual(seen, set(_ACTOR))

    def test_close_position_per_shape(self) -> None:
        # 1 mm gel overtravel per side; measured pad-face gap 7.1276 mm at q=0.
        self.assertAlmostEqual(
            _CLOSE_Q_BY_BLOCK[_CUBE], 0.0154362, places=7
        )
        self.assertAlmostEqual(
            _CLOSE_Q_BY_BLOCK[_HALF_CYLINDER], 0.0079362, places=7
        )
        self.assertAlmostEqual(
            _CLOSE_Q_BY_BLOCK[_HEXAGON], 0.0110242, places=7
        )
        for target, actor in _ACTOR.items():
            world = _World(target)
            _run(world)
            close_q = next(
                event[1] for event in world.events if event[0] == "close"
            )
            self.assertAlmostEqual(
                float(close_q), _CLOSE_Q_BY_BLOCK[actor], places=12
            )

    def test_success_requires_target_hole_passage_and_rest(self) -> None:
        def set_local(
            world: _World, actor: Any, xyz: tuple[float, float, float]
        ) -> None:
            world.poses[actor.prim_path] = (
                (_BOX_POS[0] + xyz[0], _BOX_POS[1] + xyz[1], _BOX_POS[2] + xyz[2]),
                (0.0, 0.0, 0.0, 1.0),
            )

        for target, actor in _ACTOR.items():
            hx, hy = _HOLES[target]

            # Valid path: above target hole -> below lid -> settled on floor.
            # Hand stays arbitrary and gripper stays closed: world state only.
            world = _World(target)
            verdicts = InsertBlock.success(_ctx(world))
            set_local(world, actor, (hx, hy, _TOP_PLATE_UPPER_Z + 0.002))
            self.assertFalse(next(verdicts))
            set_local(world, actor, (hx, hy, _TOP_PLATE_LOWER_Z - 0.002))
            self.assertFalse(next(verdicts))
            set_local(world, actor, (hx + 0.015, hy, 0.006))
            for _ in range(_SETTLE_STEPS - 1):
                self.assertFalse(next(verdicts))
            self.assertTrue(next(verdicts))

            # Sitting directly on the box floor without passing through the hole.
            world = _World(target)
            set_local(world, actor, (hx, hy, 0.006))
            self.assertFalse(_fires(InsertBlock.success(_ctx(world))))

            # Resting on top of the lid above the target hole.
            world = _World(target)
            set_local(world, actor, (hx, hy, _TOP_PLATE_UPPER_Z))
            self.assertFalse(_fires(InsertBlock.success(_ctx(world))))

            # Jammed partway in the target hole (above cavity ceiling).
            world = _World(target)
            verdicts = InsertBlock.success(_ctx(world))
            set_local(world, actor, (hx, hy, _TOP_PLATE_UPPER_Z + 0.005))
            next(verdicts)
            set_local(world, actor, (hx, hy, 0.120))
            self.assertFalse(_fires(verdicts))

            # Entered through a different hole.
            other_hx, other_hy = next(
                xy for name, xy in _HOLES.items() if name != target
            )
            world = _World(target)
            verdicts = InsertBlock.success(_ctx(world))
            set_local(world, actor, (hx, hy, _TOP_PLATE_UPPER_Z + 0.010))
            next(verdicts)
            set_local(world, actor, (other_hx, other_hy, _TOP_PLATE_UPPER_Z + 0.010))
            next(verdicts)
            set_local(world, actor, (other_hx, other_hy, _TOP_PLATE_LOWER_Z - 0.002))
            next(verdicts)
            set_local(world, actor, (other_hx, other_hy, 0.006))
            self.assertFalse(_fires(verdicts))

            # Still bouncing in the cavity: exceeds settle displacement each tick.
            world = _World(target)
            verdicts = InsertBlock.success(_ctx(world))
            set_local(world, actor, (hx, hy, _TOP_PLATE_UPPER_Z + 0.002))
            next(verdicts)
            set_local(world, actor, (hx, hy, _TOP_PLATE_LOWER_Z - 0.002))
            next(verdicts)
            for i in range(_SETTLE_STEPS * 2 + 1):
                bounce = 0.005 if i % 2 == 0 else 0.0
                set_local(world, actor, (hx, hy, 0.006 + bounce))
                self.assertFalse(next(verdicts))
            # Once settled with sub-threshold micro-jitter, succeeds after window.
            for i in range(_SETTLE_STEPS - 1):
                jitter = (_SETTLE_DISP_M * 0.1) * (i % 2)
                set_local(world, actor, (hx + jitter, hy, 0.006))
                self.assertFalse(next(verdicts))
            set_local(world, actor, (hx, hy, 0.006))
            self.assertTrue(next(verdicts))

    def test_success_uses_rotated_box_frame(self) -> None:
        world = _World("cube")
        # 90 deg about z: box-local (x, y) maps to world (-y, x).
        world.poses[_BOX.prim_path] = (
            _BOX_POS,
            (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
        )
        verdicts = InsertBlock.success(_ctx(world))
        hx, hy = _HOLES["cube"]
        for local in (
            (hx, hy, _TOP_PLATE_UPPER_Z + 0.005),
            (hx, hy, _TOP_PLATE_LOWER_Z - 0.002),
            (0.02, 0.01, 0.006),
        ):
            world.poses[_CUBE.prim_path] = (
                (
                    _BOX_POS[0] - local[1],
                    _BOX_POS[1] + local[0],
                    _BOX_POS[2] + local[2],
                ),
                (0.0, 0.0, 0.0, 1.0),
            )
            self.assertFalse(next(verdicts))
        self.assertTrue(_fires(verdicts, ticks=_SETTLE_STEPS - 1))

    def test_expert_inserts_each_target_into_its_hole(self) -> None:
        for target, actor in _ACTOR.items():
            world = _World(target)
            policy, phases = _run(world)

            close = next(
                i for i, event in enumerate(world.events) if event[0] == "close"
            )
            open_ = next(
                i for i, event in enumerate(world.events) if event[0] == "open"
            )
            self.assertLess(close, open_)
            self.assertLess(phases.index("CloseTo"), phases.index("OpenGripper"))
            assert policy.steps is not None
            self.assertEqual(policy.steps.index, len(policy.steps))
            bx, by, bz = world.poses[actor.prim_path][0]
            self.assertAlmostEqual(bx, _BOX_POS[0] + _HOLES[target][0], places=6)
            self.assertAlmostEqual(by, _BOX_POS[1] + _HOLES[target][1], places=6)
            self.assertAlmostEqual(bz, _BOX_POS[2] + 0.006, places=6)

            # RETRACT moves strictly vertically after OPEN.
            moves_after_open = [
                event[1] for event in world.events[open_ + 1 :] if event[0] == "move"
            ]
            start_xy = moves_after_open[0][:2]
            for pos in moves_after_open:
                self.assertAlmostEqual(pos[0], start_xy[0], places=9)
                self.assertAlmostEqual(pos[1], start_xy[1], places=9)
            self.assertAlmostEqual(
                moves_after_open[-1][2] - moves_after_open[0][2],
                _RELEASE_RETRACT,
                places=6,
            )

    def test_unknown_target_fails_loud(self) -> None:
        world = _World("banana")
        with self.assertRaises(ValueError):
            _run(world)
        with self.assertRaises(ValueError):
            next(InsertBlock.success(_ctx(world)))

    def test_expert_triggers_success_for_all_targets(self) -> None:
        for target in _ACTOR:
            world = _World(target)
            _policy_out, released = _run_until_success(world)
            self.assertTrue(released)

    def test_expert_respects_step_budget(self) -> None:
        world = _World("half_cylinder")
        _run(world)
        self.assertLess(world.steps, 2000)


if __name__ == "__main__":
    unittest.main()


def _cross_section(points: Any, faces: Any, z: float) -> Any:
    """Intersection points of a triangle mesh with the plane z=const."""
    import numpy as np

    out = []
    for tri in faces:
        v = points[tri]
        d = v[:, 2] - z
        if (d > 0).all() or (d < 0).all():
            continue
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (d[a] > 0) != (d[b] > 0):
                t = d[a] / (d[a] - d[b])
                out.append(v[a][:2] + t * (v[b][:2] - v[a][:2]))
    return np.array(out)


class InsertBlockWidthTests(unittest.TestCase):
    """The close law must use the cross-section at the pad plane, not the bbox.

    The three shipped blocks are z-extruded prisms, so their width across the
    closing axis (local y) is constant over the pad's face; this test samples
    the usd at three planes inside that face and pins the constants.  A shape
    whose width varies with height would fail here, because a bbox width would
    then over- or under-close.
    """

    def test_close_width_is_the_cross_section_at_the_pad_plane(self) -> None:
        import numpy as np
        from pxr import Usd, UsdGeom

        assets = Path(__file__).resolve().parents[3] / "assets"
        for shape, actor in _ACTOR.items():
            with self.subTest(shape=shape):
                stage = Usd.Stage.Open(str(assets / actor.usd))
                mesh = next(
                    p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
                )
                m = UsdGeom.Mesh(mesh)
                P = np.array(
                    [[q[0], q[1], q[2]] for q in m.GetPointsAttr().Get()]
                )
                idx = np.array(
                    m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64
                )
                counts = np.array(
                    m.GetFaceVertexCountsAttr().Get(), dtype=np.int64
                )
                tris: list[tuple[int, int, int]] = []
                k = 0
                for c in counts:
                    f = idx[k : k + c]
                    k += c
                    for i in range(1, c - 1):
                        tris.append((int(f[0]), int(f[i]), int(f[i + 1])))
                F = np.array(tris, dtype=np.int64)
                # 15..30 mm spans the pad face; the pad centre sits in it.
                for z in (0.015, 0.020, 0.030):
                    section = _cross_section(P, F, z)
                    self.assertGreater(len(section), 0)
                    width = float(np.ptp(section[:, 1]))
                    self.assertAlmostEqual(
                        width,
                        cast(float, actor.span_m),
                        delta=1e-5,
                        msg=f"{shape}: width at z={z} differs from the "
                        "pinned value",
                    )
                self.assertAlmostEqual(
                    _CLOSE_Q_BY_BLOCK[actor],
                    pad_close_q(_TOOL, cast(float, actor.span_m)),
                    places=12,
                )


class InsertBlockGraspPlaneTests(unittest.TestCase):
    """The pad pair's mid-plane must sit on the block's grasp mid-plane.

    The pad plane is aligned to the block's +-y face, so the hand's finger axis
    is tilted; placing the hand by a world-z sum left the pads ~17.5 mm off in x
    and ~9.6 mm above the mid-plane, one pad seated and the other pressing air.
    ``hand_for_pad_midpoint`` rotates the pad offset with the hand instead.
    """

    def test_pad_midplane_matches_the_block_midplane(self) -> None:
        # Representative grasp tilt: the hand is inverted (fingers down), its
        # +z axis = (0.150, 0, -0.989) - an 8.6 deg lean off straight down, the
        # measured tilt (17.5 mm of the 116.67 mm hand-to-pad arm).
        half = math.radians(171.4) / 2.0
        quat = (0.0, math.sin(half), 0.0, math.cos(half))
        for shape, actor in _ACTOR.items():
            bx, by, bz = actor.pos
            pad_mid = (bx, by, bz + _GRASP_HEIGHT)
            hand = hand_for_pad_midpoint(pad_mid, quat, _TOOL)
            got = pad_midpoint(hand, quat, _TOOL)
            for g, w in zip(got, pad_mid, strict=True):
                self.assertAlmostEqual(
                    g,
                    w,
                    delta=1e-9,
                    msg=f"{shape}: pad mid-plane is off the block mid-plane",
                )
            # The pre-fix target added the pad offset to world z only.
            old_mid = pad_midpoint(
                (bx, by, bz + _GRASP_HEIGHT + _TOOL.center_in_ee[2]), quat, _TOOL
            )
            err = math.dist(old_mid, pad_mid)
            self.assertAlmostEqual(
                err,
                0.0177,
                delta=5e-4,
                msg=f"{shape}: the old z-sum formula's offset changed",
            )
            self.assertGreater(err, 0.010)

    def test_pre_grasp_keeps_the_pads_above_the_block(self) -> None:
        half = math.radians(171.4) / 2.0
        quat = (0.0, math.sin(half), 0.0, math.cos(half))
        pad_mid = (0.40, -0.10, 0.004 + _GRASP_HEIGHT)
        hand = hand_for_pad_midpoint(pad_mid, quat, _TOOL, clearance=0.09)
        self.assertGreater(
            pad_midpoint(hand, quat, _TOOL)[2], 0.004 + _GRASP_HEIGHT + 0.08
        )

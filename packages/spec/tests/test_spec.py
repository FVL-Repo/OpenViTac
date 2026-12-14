"""Pure-spec tests: no isaaclab, pxr, pyuipc, or sim runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, cast

from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    FRANKA_PANDA_XENSE,
    FRANKA_ROBOTIQ_XENSE,
    Actor,
    CameraSpec,
    EmbodimentSpec,
    GsMiniSensor,
    Joint,
    LightSpec,
    MountSpec,
    Quat,
    RobotAssetRef,
    SceneSpec,
    SensorBinding,
    Vec3,
    XenseWSSensor,
    default_sensors_for,
    default_streams_for_sensor,
    panda_gsmini_pair,
    panda_neote_pair,
    panda_xense_pair,
    robotiq_xense_pair,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SPEC_SRC = _REPO_ROOT / "packages" / "spec" / "src"

_BOUNDARY_PROBE = """
import json
import sys

import openvitac_spec  # noqa: F401

banned = (
    "isaaclab",
    "pxr",
    "pyuipc",
    "openvitac_sim",
    "openvitac_tactile",
)
print(json.dumps([name for name in sys.modules if name.startswith(banned)]))
"""


def _camera(role: str = "head", prim_path: str = "/World/Camera") -> CameraSpec:
    return CameraSpec(prim_path, role, 32, 24)


def _scene(
    *,
    sensors: tuple[SensorBinding, ...] = (),
    cameras: tuple[CameraSpec, ...] | None = None,
    actors: tuple[Actor, ...] = (),
    joints: tuple[Joint, ...] = (),
    joint_pos: dict[str, float] | None = None,
) -> SceneSpec:
    return SceneSpec(
        embodiment=FRANKA_PANDA_GSMINI,
        sensors=sensors,
        cameras=(_camera(),) if cameras is None else cameras,
        actors=actors,
        light=LightSpec(),
        joints=joints,
        joint_pos=joint_pos,
    )


def _front_binding(
    streams: tuple[str, ...] | None = None,
) -> SensorBinding:
    extra = {} if streams is None else {"streams": cast(Any, streams)}
    return SensorBinding(
        pad_key="front",
        sensor=GsMiniSensor(),
        body_name="case_front",
        body_prim_path="/World/Robot/case_front",
        case_prim_path="/World/Robot/case_front",
        gelpad_prim_path="/World/Robot/gelpad_front",
        mount=MountSpec(mount_id="front"),
        **extra,
    )


class SpecConstructionTests(unittest.TestCase):
    def test_embodiment_presets_are_monolithic(self) -> None:
        for embodiment in (
            FRANKA_PANDA_GSMINI,
            FRANKA_PANDA_XENSE,
            FRANKA_ROBOTIQ_XENSE,
        ):
            self.assertEqual(embodiment.asset.assembly, "monolithic")
            self.assertEqual(len(embodiment.gripper.contact_bodies), 2)
            self.assertTrue(embodiment.arm.arm_joints)
            self.assertEqual(embodiment.arm.ee_link, "panda_hand")

    def test_arm_plus_tool_fails_loud_but_preserves_fields(self) -> None:
        ref = RobotAssetRef(
            usd="embodiment/arm.usda",
            assembly="arm_plus_tool",
            tool_usd="embodiment/tool.usda",
            attach_prim="/World/Robot/Tool",
        )
        embodiment = EmbodimentSpec(
            name="split",
            arm=FRANKA_PANDA_GSMINI.arm,
            gripper=FRANKA_PANDA_GSMINI.gripper,
            asset=ref,
        )
        with self.assertRaises(NotImplementedError):
            embodiment.validate_supported()
        with self.assertRaises(ValueError):
            RobotAssetRef(usd="embodiment/arm.usda", assembly="arm_plus_tool")

    def test_sensor_binding_has_no_robot_selector(self) -> None:
        pairs = panda_gsmini_pair()
        self.assertEqual([binding.pad_key for binding in pairs], ["left", "right"])
        self.assertFalse(hasattr(pairs[0].sensor, "gripper_kind"))
        self.assertTrue(
            all(isinstance(binding.sensor, GsMiniSensor) for binding in pairs)
        )

    def test_gsmini_marker_lattice_is_seven_rows_by_nine_columns(self) -> None:
        sensor = GsMiniSensor()
        self.assertEqual(sensor.marker_rows, 7)
        self.assertEqual(sensor.marker_cols, 9)
        xense = XenseWSSensor()
        self.assertEqual(xense.marker_rows, 20)
        self.assertEqual(xense.marker_cols, 11)

    def test_scene_rejects_duplicate_bindings(self) -> None:
        binding = panda_gsmini_pair()[0]
        with self.assertRaises(ValueError):
            SceneSpec(
                embodiment=FRANKA_PANDA_GSMINI,
                sensors=(binding, binding),
                cameras=(
                    CameraSpec("/World/Camera", "head", 32, 24),
                ),
                actors=(),
                light=LightSpec(),
            )

    def test_pad_key_round_trip_through_custom_binding(self) -> None:
        binding = _front_binding()
        self.assertEqual(binding.pad_key, "front")
        self.assertEqual(binding.mount.joint_offsets, {})
        self.assertEqual(
            [b.pad_key for b in panda_xense_pair()], ["left", "right"]
        )
        self.assertEqual(
            [b.pad_key for b in robotiq_xense_pair()], ["left", "right"]
        )
        for pair in (panda_xense_pair(), robotiq_xense_pair()):
            self.assertEqual(pair[0].mount.joint_offsets, {})
            self.assertIsNotNone(pair[0].mount.camera_prim)
            self.assertIsNotNone(pair[1].mount.camera_prim)

    def test_sensor_binding_and_helpers_default_to_all_streams(self) -> None:
        expected = ("rgb", "depth", "marker_rgb")
        neote_expected = (
            "rgb",
            "depth",
            "gel_particle",
            "force_field",
            "force_field_img",
        )
        self.assertEqual(_front_binding().streams, expected)
        self.assertEqual(default_streams_for_sensor("gsmini"), expected)
        self.assertEqual(default_streams_for_sensor("xense_ws"), expected)
        self.assertEqual(default_streams_for_sensor("neote"), neote_expected)
        for pairs in (
            panda_gsmini_pair(),
            panda_xense_pair(),
            robotiq_xense_pair(),
        ):
            self.assertEqual(pairs[0].streams, expected)
            self.assertEqual(pairs[1].streams, expected)
        for binding in panda_neote_pair():
            self.assertEqual(binding.streams, neote_expected)

    def test_default_sensors_for_resolves_all_supported_embodiments(self) -> None:
        self.assertEqual(
            default_sensors_for(FRANKA_PANDA_GSMINI),
            panda_gsmini_pair(),
        )
        self.assertEqual(
            default_sensors_for(FRANKA_PANDA_GSMINI, sensor_kind="neote"),
            panda_neote_pair(),
        )
        self.assertEqual(
            default_sensors_for(FRANKA_PANDA_XENSE),
            panda_xense_pair(),
        )
        self.assertEqual(
            default_sensors_for(FRANKA_ROBOTIQ_XENSE),
            robotiq_xense_pair(),
        )
        with self.assertRaises(ValueError):
            default_sensors_for(FRANKA_PANDA_XENSE, sensor_kind="gsmini")
        with self.assertRaises(ValueError):
            default_sensors_for(FRANKA_ROBOTIQ_XENSE, sensor_kind="gsmini")

    def test_sensor_binding_rejects_unknown_stream_kind(self) -> None:
        with self.assertRaisesRegex(ValueError, "streams"):
            _front_binding(streams=("rgba",))

    def test_pair_helpers_reject_unknown_stream_kind(self) -> None:
        for helper in (
            panda_gsmini_pair,
            panda_neote_pair,
            panda_xense_pair,
            robotiq_xense_pair,
        ):
            with self.assertRaisesRegex(ValueError, "streams"):
                helper(streams=cast(Any, ("rgba",)))

    def test_sensor_binding_still_rejects_empty_streams(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one stream"):
            _front_binding(streams=())

    def test_actor_validation_still_holds(self) -> None:
        with self.assertRaises(ValueError):
            Actor(
                "bad.usd",
                "/World/bad",
                dynamic=False,
                authority="uipc",
                contact_object=True,
            )

    def test_static_actor_rejects_uipc_authority(self) -> None:
        with self.assertRaisesRegex(ValueError, "authority"):
            Actor("fixture.usd", "/World/fixture", dynamic=False, authority="uipc")

    def test_dynamic_actor_rejects_uipc_fixed_bodies(self) -> None:
        with self.assertRaisesRegex(ValueError, "uipc_fixed_boxes"):
            Actor(
                "fixture.usd",
                "/World/fixture",
                uipc_fixed_boxes=(((0.0, 0.0, 0.0), (0.1, 0.1, 0.1)),),
                authority="physx",
            )
        with self.assertRaisesRegex(ValueError, "uipc_fixed_mesh"):
            Actor(
                "fixture.usd",
                "/World/fixture",
                uipc_fixed_mesh="slot_tet.npz",
                authority="physx",
            )

    def test_static_fixture_may_carry_uipc_fixed_bodies(self) -> None:
        boxes = Actor(
            "fixture.usd",
            "/World/fixture",
            dynamic=False,
            uipc_fixed_boxes=(((0.0, 0.0, 0.0), (0.1, 0.1, 0.1)),),
            authority="physx",
        )
        self.assertEqual(len(boxes.uipc_fixed_boxes), 1)
        mesh = Actor(
            "fixture.usd",
            "/World/fixture",
            dynamic=False,
            uipc_fixed_mesh="slot_tet.npz",
            authority="physx",
        )
        self.assertEqual(mesh.uipc_fixed_mesh, "slot_tet.npz")

    def test_actor_density_is_optional_and_positive(self) -> None:
        self.assertIsNone(Actor("block.usd", "/World/block", authority="physx").density)
        actor = Actor("block.usd", "/World/block", density=1.0e2, authority="physx")
        self.assertEqual(actor.density, 1.0e2)
        with self.assertRaises(ValueError):
            Actor("block.usd", "/World/block", density=0.0, authority="physx")
        with self.assertRaises(ValueError):
            Actor("block.usd", "/World/block", density=-1.0, authority="physx")

    def test_dynamic_uipc_actor_accepts_fem_material(self) -> None:
        actor = Actor(
            "soft.usd",
            "/World/actors/soft",
            authority="uipc",
            tactile_mesh="soft_tet.npz",
            constitution="fem",
            youngs_mpa=50.0,
            poisson=0.45,
        )
        self.assertEqual(actor.constitution, "fem")
        self.assertEqual(actor.youngs_mpa, 50.0)
        self.assertEqual(actor.poisson, 0.45)

    def test_fem_requires_youngs_and_poisson(self) -> None:
        kwargs: dict[str, Any] = {
            "authority": "uipc",
            "tactile_mesh": "soft_tet.npz",
            "constitution": "fem",
        }
        with self.assertRaisesRegex(ValueError, "youngs_mpa"):
            Actor(
                "soft.usd",
                "/World/actors/soft",
                poisson=0.45,
                **kwargs,
            )
        with self.assertRaisesRegex(ValueError, "poisson"):
            Actor(
                "soft.usd",
                "/World/actors/soft",
                youngs_mpa=10.0,
                **kwargs,
            )

    def test_fem_material_ranges_match_object_cfg(self) -> None:
        kwargs: dict[str, Any] = {
            "authority": "uipc",
            "tactile_mesh": "soft_tet.npz",
            "constitution": "fem",
            "poisson": 0.45,
        }
        with self.assertRaisesRegex(ValueError, "youngs_mpa"):
            Actor(
                "soft.usd",
                "/World/actors/soft",
                youngs_mpa=0.0,
                **kwargs,
            )
        with self.assertRaisesRegex(ValueError, "youngs_mpa"):
            Actor(
                "soft.usd",
                "/World/actors/soft",
                youngs_mpa=-1.0,
                **kwargs,
            )
        kwargs["youngs_mpa"] = 10.0
        for poisson in (-0.1, 0.5):
            with self.assertRaisesRegex(ValueError, r"poisson.*\[0, 0.5\)"):
                Actor(
                    "soft.usd",
                    "/World/actors/soft",
                    poisson=poisson,
                    **{k: v for k, v in kwargs.items() if k != "poisson"},
                )

    def test_abd_rejects_fem_only_material(self) -> None:
        for kwargs in ({"youngs_mpa": 10.0}, {"poisson": 0.45}):
            kwargs: dict[str, Any] = cast(dict[str, Any], kwargs)
            with self.assertRaisesRegex(ValueError, "constitution='fem'"):
                Actor(
                    "block.usd",
                    "/World/block",
                    authority="uipc",
                    tactile_mesh="block_tet.npz",
                    **kwargs,
                )

    def test_fem_requires_dynamic_uipc_actor(self) -> None:
        kwargs: dict[str, Any] = {
            "constitution": "fem",
            "youngs_mpa": 10.0,
            "poisson": 0.45,
        }
        with self.assertRaisesRegex(ValueError, "dynamic UIPC"):
            Actor(
                "block.usd",
                "/World/block",
                authority="physx",
                **kwargs,
            )
        with self.assertRaisesRegex(ValueError, "dynamic UIPC"):
            Actor(
                "fixture.usd",
                "/World/fixture",
                dynamic=False,
                authority="physx",
                **kwargs,
            )

    def test_unknown_actor_constitution_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "constitution"):
            Actor(
                "block.usd",
                "/World/block",
                constitution=cast(Any, "snh"),
                authority="physx",
            )


class SceneSpecIdentityTests(unittest.TestCase):
    def test_duplicate_actor_prim_paths_are_rejected(self) -> None:
        actor = Actor("block.usd", "/World/block", authority="physx")
        with self.assertRaisesRegex(ValueError, "actors prim_path"):
            _scene(actors=(actor, actor))

    def test_duplicate_camera_prim_paths_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "cameras prim_path"):
            _scene(
                cameras=(
                    _camera("head", "/World/Camera"),
                    _camera("wrist", "/World/Camera"),
                )
            )

    def test_joint_parent_must_be_an_actor(self) -> None:
        with self.assertRaisesRegex(ValueError, "joints parent"):
            _scene(
                actors=(Actor("gear.usd", "/World/actors/gear", authority="physx"),),
                joints=(
                    Joint(
                        "/World/joints/gear",
                        "/World/actors/missing",
                        "/World/actors/gear",
                    ),
                ),
            )

    def test_joint_child_must_be_an_actor(self) -> None:
        with self.assertRaisesRegex(ValueError, "joints child"):
            _scene(
                actors=(
                    Actor(
                        "base.usd",
                        "/World/actors/base",
                        dynamic=False,
                        authority="physx",
                    ),
                ),
                joints=(
                    Joint(
                        "/World/joints/gear",
                        "/World/actors/base",
                        "/World/actors/missing",
                    ),
                ),
            )

    def test_joint_without_parent_is_accepted(self) -> None:
        scene = _scene(
            actors=(Actor("gear.usd", "/World/actors/gear", authority="physx"),),
            joints=(
                Joint("/World/joints/gear", None, "/World/actors/gear"),
            ),
        )
        self.assertEqual(len(scene.joints), 1)

    def test_joint_between_actors_is_accepted(self) -> None:
        scene = _scene(
            actors=(
                Actor(
                    "base.usd",
                    "/World/actors/base",
                    dynamic=False,
                    authority="physx",
                ),
                Actor("gear.usd", "/World/actors/gear", authority="physx"),
            ),
            joints=(
                Joint(
                    "/World/joints/gear",
                    "/World/actors/base",
                    "/World/actors/gear",
                ),
            ),
        )
        self.assertEqual(len(scene.joints), 1)

    def test_joint_pos_keys_must_match_a_declared_joint(self) -> None:
        with self.assertRaisesRegex(ValueError, "joint_pos key"):
            _scene(joint_pos={"panda_jiont1": 0.0})

    def test_joint_pos_accepts_joint_regex_patterns(self) -> None:
        joint_pos = {"panda_joint[1-7]": 0.0, "panda_finger.*": 0.02}
        self.assertEqual(_scene(joint_pos=joint_pos).joint_pos, joint_pos)

    def test_joint_pos_invalid_regex_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a valid regex"):
            _scene(joint_pos={"panda_joint[": 0.0})


class ImportBoundaryTests(unittest.TestCase):
    def test_importing_spec_does_not_load_runtime_packages(self) -> None:
        # Probe a fresh interpreter so the result cannot depend on modules
        # imported earlier by other tests in the same pytest process.
        env = dict(os.environ)
        pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(_SPEC_SRC)
            if not pythonpath
            else os.pathsep.join((str(_SPEC_SRC), pythonpath))
        )
        result = subprocess.run(
            [sys.executable, "-c", _BOUNDARY_PROBE],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        loaded = json.loads(result.stdout)
        self.assertEqual(loaded, [])


class _PoseWorld:
    """Records the path every read arrives on; answers with a fixed pose."""

    def __init__(self, pos: Vec3) -> None:
        self.pos = pos
        self.reads: list[str] = []

    def object_pose(self, prim_path: str) -> tuple[Vec3, Quat]:
        self.reads.append(prim_path)
        return self.pos, (0.0, 0.0, 0.0, 1.0)


class ActorHandleTests(unittest.TestCase):
    """``Actor`` is the task-side handle, not only a spawn description."""

    def test_id_is_the_name_or_the_prim_path_leaf(self) -> None:
        implicit = Actor("block.usd", "/World/actors/block", authority="uipc")
        self.assertEqual(implicit.id, "block")
        named = Actor("block.usd", "/World/actors/block", authority="uipc", name="cube")
        self.assertEqual(named.id, "cube")

    def test_pose_reads_the_full_prim_path(self) -> None:
        actor = Actor("block.usd", "/World/actors/block", authority="uipc")
        world = _PoseWorld((0.4, 0.1, 0.03))
        pos, quat = actor.pose(world)
        self.assertEqual(pos, (0.4, 0.1, 0.03))
        self.assertEqual(quat, (0.0, 0.0, 0.0, 1.0))
        # Not the leaf: the world is asked for the actor's whole path.
        self.assertEqual(world.reads, ["/World/actors/block"])

    def test_track_re_reads_the_pose_on_every_call(self) -> None:
        actor = Actor("block.usd", "/World/actors/block", authority="uipc")
        world = _PoseWorld((0.4, 0.1, 0.03))
        track = actor.track(world, dz=0.035)
        self.assertEqual(track(), (0.4, 0.1, 0.065))
        world.pos = (0.5, 0.2, 0.03)
        self.assertEqual(track(), (0.5, 0.2, 0.065))
        self.assertEqual(world.reads, ["/World/actors/block"] * 2)

    def test_track_shifts_by_the_offset_and_dz(self) -> None:
        actor = Actor("block.usd", "/World/actors/block", authority="uipc")
        world = _PoseWorld((0.4, 0.1, 0.03))
        got = actor.track(world, dz=-0.01, offset=(0.0, 0.0, 0.02))()
        for a, b in zip(got, (0.4, 0.1, 0.04), strict=True):
            self.assertAlmostEqual(a, b, places=12)

    def test_span_m_is_optional_and_positive(self) -> None:
        plain = Actor("block.usd", "/World/actors/block", authority="uipc")
        self.assertIsNone(plain.span_m)
        grasped = Actor(
            "block.usd", "/World/actors/block", authority="uipc", span_m=0.015
        )
        self.assertEqual(grasped.span_m, 0.015)
        for bad in (0.0, -0.001):
            with self.assertRaisesRegex(ValueError, "span_m"):
                Actor(
                    "block.usd",
                    "/World/actors/block",
                    authority="uipc",
                    span_m=bad,
                )
        with self.assertRaisesRegex(ValueError, "one path segment"):
            Actor("block.usd", "/World/actors/block", authority="uipc", name="a/b")

    def test_kappa_mpa_and_fracture_spec_validation(self) -> None:
        from openvitac_spec import FractureSpec

        shard = Actor("shard.usd", "/World/actors/shard_0", authority="uipc")
        chip = Actor(
            "chip.usd",
            "/World/actors/chip",
            authority="uipc",
            kappa_mpa=150.0,
            fracture=FractureSpec(
                shard_prims=("/World/actors/shard_0",),
                fracture_strain=0.0008,
                critical_impact_speed_mps=0.09,
            ),
        )
        scene = _scene(actors=(chip, shard))
        self.assertEqual(scene.actors[0].kappa_mpa, 150.0)
        with self.assertRaisesRegex(ValueError, "kappa_mpa"):
            Actor("x.usd", "/World/actors/x", authority="uipc", kappa_mpa=0.0)
        with self.assertRaisesRegex(ValueError, "kappa_mpa"):
            Actor(
                "x.usd",
                "/World/actors/x",
                authority="uipc",
                constitution="fem",
                youngs_mpa=0.1,
                poisson=0.45,
                kappa_mpa=100.0,
            )
        with self.assertRaisesRegex(ValueError, "matches no SceneSpec.actors"):
            _scene(actors=(chip,))
        with self.assertRaisesRegex(ValueError, "cannot declare itself"):
            bad_self = Actor(
                "chip.usd",
                "/World/actors/chip",
                authority="uipc",
                fracture=FractureSpec(
                    shard_prims=("/World/actors/chip",),
                    fracture_strain=0.0008,
                    critical_impact_speed_mps=0.09,
                ),
            )
            _scene(actors=(bad_self,))


if __name__ == "__main__":
    unittest.main()

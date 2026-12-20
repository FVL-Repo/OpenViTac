"""Tactile bridge unit tests; the real UIPC worker is an opt-in integration test."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest import mock

import numpy as np

from openvitac_sim.scene import SceneObservation
from openvitac_sim.tactile_bridge import (
    TactileBridge,
    body_pose_to_T,
    finger_sample_from_body_poses,
    objects_from_actors,
)
from openvitac_sim.tactile_plan import tactile_plan_from_scene
from openvitac_spec import (
    FRANKA_PANDA_GSMINI,
    FRANKA_PANDA_XENSE,
    Actor,
    EmbodimentSpec,
    FractureSpec,
    LightSpec,
    SceneSpec,
    default_sensors_for,
)
from openvitac_tactile.client import TactileRuntime, TactileUnavailable
from openvitac_tactile.config import ObjectCfg, PadFrameCfg, TactileCfg, WorkerCfg
from openvitac_tactile.protocol import (
    FRACTURE_SQUEEZE,
    MAX_FEM_OBJECTS,
    MAX_FEM_VERTS,
    MAX_OBJECTS,
    MAX_PAD_VERTS,
    MAX_PADS,
    FingerSample,
    TactileState,
)
from openvitac_tactile.softworld import ObjectHandle, PadHandle

RUN_UIPC_INTEGRATION = os.environ.get("OPENVITAC_RUN_UIPC_INTEGRATION") == "1"
UIPC_INTEGRATION_SKIP = (
    "UIPC integration test: requires the Isaac/Kit runtime plus pyuipc; "
    "set OPENVITAC_RUN_UIPC_INTEGRATION=1 to run it there"
)


def _plan(
    embodiment: EmbodimentSpec = FRANKA_PANDA_GSMINI,
    *,
    objects: tuple[ObjectCfg, ...] | None = None,
) -> TactileCfg:
    spec = SceneSpec(
        embodiment=embodiment,
        sensors=default_sensors_for(embodiment),
        cameras=(),
        actors=(),
        light=LightSpec(),
    )
    return tactile_plan_from_scene(spec, objects=objects)


def _blank_state(
    *,
    seq: int = 2,
    finger_seq: int = 0,
    physx_step: int = 0,
    timestamp_us: int = 0,
    n_objects: int = 0,
) -> TactileState:
    return TactileState(
        seq=seq,
        finger_seq=finger_seq,
        physx_step=physx_step,
        timestamp_us=timestamp_us,
        object_T=np.zeros((MAX_OBJECTS, 4, 4), dtype=np.float64),
        object_pose=np.zeros((MAX_OBJECTS, 7), dtype=np.float64),
        object_valid=np.zeros((MAX_OBJECTS,), dtype=np.bool_),
        n_objects=n_objects,
        pad_vertices=np.zeros((MAX_PADS, MAX_PAD_VERTS, 3), dtype=np.float32),
        pad_n_vertices=np.zeros((MAX_PADS,), dtype=np.int32),
        pad_contact_gradient=np.zeros((MAX_PADS, 4), dtype=np.float64),
        pad_force=np.zeros((MAX_PADS, 3), dtype=np.float64),
        pad_force_kind=np.zeros((MAX_PADS,), dtype=np.uint8),
        pad_tracking_error_mm=np.zeros((MAX_PADS,), dtype=np.float64),
        pad_stale=np.zeros((MAX_PADS,), dtype=np.bool_),
        pad_valid=np.zeros((MAX_PADS,), dtype=np.bool_),
    )


class PlanAndActorMappingTests(unittest.TestCase):
    def test_plan_maps_gsmini_and_xense_pads(self) -> None:
        gs_cfg = _plan(FRANKA_PANDA_GSMINI)
        self.assertEqual([pad.side for pad in gs_cfg.pads], ["left", "right"])
        self.assertEqual(gs_cfg.pads[0].material.youngs_mpa, 0.1)
        self.assertEqual(gs_cfg.pads[0].material.constraint_strength, 1e4)
        self.assertEqual(
            (gs_cfg.pads[0].image_width, gs_cfg.pads[0].image_height), (320, 240)
        )

        xs_cfg = _plan(FRANKA_PANDA_XENSE)
        self.assertEqual([pad.side for pad in xs_cfg.pads], ["left", "right"])
        self.assertEqual(xs_cfg.pads[0].material.youngs_mpa, 15.0)
        self.assertEqual(xs_cfg.pads[1].material.constraint_strength, 2e5)
        self.assertEqual(xs_cfg.reset.settle_max_steps, 180)

    def test_actor_mapping(self) -> None:
        objs = objects_from_actors(
            (
                Actor("usb.usd", "/World/actors/usb", dynamic=True, authority="physx"),
                Actor("plate.usda", "/World/plate", dynamic=False, authority="physx"),
                Actor(
                    "soft.usd",
                    "/World/actors/soft",
                    dynamic=True,
                    authority="uipc",
                    tactile_mesh="soft_tet.npz",
                ),
            )
        )
        self.assertEqual([o.name for o in objs], ["usb", "soft"])
        self.assertEqual(objs[0].authority, "physx")
        self.assertIsNone(objs[0].mesh_path)
        self.assertEqual(objs[0].usd_path, "usb.usd")
        self.assertEqual(objs[1].authority, "uipc")
        self.assertTrue(str(objs[1].mesh_path).endswith("soft_tet.npz"))
        self.assertEqual(objs[1].usd_path, "soft.usd")
        self.assertNotEqual(objs[1].mesh_path, objs[1].usd_path)

    def test_uipc_actor_requires_tactile_mesh_and_preserves_npz_or_fixed_usd(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            objects_from_actors(
                (
                    Actor(
                        "soft.usd", "/World/actors/soft", dynamic=True, authority="uipc"
                    ),
                )
            )
        (npz_obj,) = objects_from_actors(
            (Actor("soft_tet.npz", "/World/actors/soft", authority="uipc"),)
        )
        self.assertTrue(str(npz_obj.mesh_path).endswith("soft_tet.npz"))
        self.assertEqual(npz_obj.usd_path, "soft_tet.npz")

        (fixed_obj,) = objects_from_actors(
            (
                Actor(
                    "slot.usd",
                    "/World/actors/slot",
                    dynamic=False,
                    uipc_fixed_mesh="slot_tet.npz",
                    authority="physx",
                ),
            )
        )
        self.assertEqual(fixed_obj.usd_path, "slot.usd")
        self.assertTrue(str(fixed_obj.mesh_path).endswith("slot_tet.npz"))

        (no_usd,) = objects_from_actors(
            (
                Actor(
                    "",
                    "/World/actors/soft",
                    authority="uipc",
                    tactile_mesh="soft_tet.npz",
                ),
            )
        )
        self.assertIsNone(no_usd.usd_path)

    def test_fem_abd_and_density_forwarding(self) -> None:
        fem, physx, default_uipc = objects_from_actors(
            (
                Actor(
                    "soft.usd",
                    "/World/actors/soft",
                    authority="uipc",
                    tactile_mesh="soft_tet.npz",
                    constitution="fem",
                    youngs_mpa=50.0,
                    poisson=0.45,
                ),
                Actor("usb.usd", "/World/actors/usb", authority="physx"),
                Actor(
                    "block.usd",
                    "/World/actors/block",
                    authority="uipc",
                    tactile_mesh="block_tet.npz",
                ),
            )
        )
        self.assertEqual(
            (fem.constitution, fem.youngs_mpa, fem.poisson), ("fem", 50.0, 0.45)
        )
        self.assertEqual((physx.constitution, physx.youngs_mpa), ("abd", None))
        self.assertEqual(default_uipc.density_kg_m3, 1.0e3)

        from openvitac_tasks.tasks.weight_classification import WeightClassification

        densities_seen: set[float] = set()
        for seed in range(8):
            ep_spec = WeightClassification.scene_spec(WeightClassification.setup(seed))
            wc = {
                obj.name: obj
                for obj in objects_from_actors(ep_spec.actors)
                if not obj.fixed
            }
            self.assertEqual(list(wc), ["block"])
            densities_seen.add(wc["block"].density_kg_m3)
        self.assertEqual(densities_seen, {100.0, 30000.0})

    def test_body_pose_to_T_sets_translation_and_unit_rotation(self) -> None:
        T = body_pose_to_T(np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 2.0]))
        expected = np.eye(4, dtype=np.float64)
        expected[:3, 3] = (0.1, -0.2, 0.3)
        np.testing.assert_allclose(T, expected)

    def test_fracture_and_kappa_forwarding_plus_sync_timeout(self) -> None:
        chip = Actor(
            "grasp_chip/chip_curved_medium_visual.usda",
            "/World/actors/chip",
            authority="uipc",
            tactile_mesh="grasp_chip/chip_curved_medium_tet.npz",
            kappa_mpa=150.0,
            fracture=FractureSpec(
                shard_prims=("/World/actors/chip_shard_0",),
                fracture_strain=0.0008,
                critical_impact_speed_mps=0.09,
            ),
        )
        shard = Actor(
            "grasp_chip/chip_curved_shard_0_visual.usda",
            "/World/actors/chip_shard_0",
            authority="uipc",
            tactile_mesh="grasp_chip/chip_curved_shard_0_tet.npz",
            kappa_mpa=150.0,
        )
        mapped = {obj.name: obj for obj in objects_from_actors([chip, shard])}
        self.assertEqual(mapped["chip"].kappa_mpa, 150.0)
        self.assertFalse(mapped["chip"].dormant)
        self.assertIsNotNone(mapped["chip"].fracture)
        assert mapped["chip"].fracture is not None
        self.assertEqual(mapped["chip"].fracture.shards, ("chip_shard_0",))
        self.assertTrue(mapped["chip_shard_0"].dormant)

        cfg_fracture = _plan(objects=tuple(mapped.values()))
        self.assertEqual(cfg_fracture.sync.state_timeout_ms, 5000.0)
        cfg_plain = _plan()
        self.assertEqual(cfg_plain.sync.state_timeout_ms, 20.0)

    def test_read_object_and_observation_forward_strain_and_fracture(self) -> None:
        state = _blank_state(seq=3, finger_seq=1, physx_step=4, n_objects=1)
        state.object_T[0] = np.eye(4, dtype=np.float64)
        state.object_valid[0] = True
        state.object_strain[0] = np.float32(0.0003)
        state.object_fractured[0] = np.uint8(FRACTURE_SQUEEZE)

        capture = _CaptureRuntime(state=state, initial_state=state)
        bridge = TactileBridge(
            _plan(
                objects=(
                    ObjectCfg(
                        "chip",
                        "/World/actors/chip",
                        mesh_path="grasp_chip/chip_curved_medium_tet.npz",
                    ),
                )
            ),
            run_id="fracture_fwd",
            runtime=cast(TactileRuntime, capture),
        )
        bridge.start()
        left = np.eye(4, dtype=np.float64)
        right = np.eye(4, dtype=np.float64)
        bridge.reset(
            pad_frames={"left": left, "right": right},
            object_poses={"chip": np.eye(4, dtype=np.float64)},
        )
        h_chip = bridge.object_handle("chip")
        obj_state = bridge.read_object(h_chip)
        self.assertAlmostEqual(obj_state.strain, 0.0003, places=6)
        self.assertEqual(obj_state.fracture_code, FRACTURE_SQUEEZE)

        obs = bridge.exchange(
            finger_sample_from_body_poses(
                np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
                np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
                seq=2,
                physx_step=5,
            ),
            wait=True,
        )
        self.assertIsNotNone(obs)
        assert obs is not None
        chip_obs = obs.objects["chip"]
        self.assertAlmostEqual(chip_obs.strain, 0.0003, places=6)
        self.assertTrue(chip_obs.fractured)
        self.assertEqual(chip_obs.fracture_reason, "squeeze")


class _CaptureRuntime:
    def __init__(
        self,
        ack: dict[str, Any] | None = None,
        state: TactileState | None = None,
        initial_state: TactileState | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.ack = ack if ack is not None else {"status": "ready"}
        self.state = state
        self.initial_state = initial_state

    def reset(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        return self.ack

    def latest(self) -> TactileState | None:
        return self.initial_state

    def exchange(
        self, sample: FingerSample, *, wait: bool = False
    ) -> TactileState | None:
        del sample, wait
        return self.state


class BridgeTests(unittest.TestCase):
    def test_observation_default_is_none(self) -> None:
        obs = SceneObservation(
            rgb={},
            joint_pos=np.zeros(1),
            joint_vel=np.zeros(1),
            action=np.zeros(1),
        )
        self.assertIsNone(obs.tactile)

    def test_fake_worker_lifecycle_and_idempotent_close(self) -> None:
        cfg = _plan()
        bridge = TactileBridge(cfg, run_id="sim_bridge_test", check_uipc=False)
        bridge.start()
        frames = {pad.name: np.eye(4) for pad in cfg.pads}
        try:
            ack = bridge.reset(pad_frames=frames)
            self.assertEqual(ack["status"], "ready")
            sample = finger_sample_from_body_poses(
                np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
                np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
                seq=1,
                physx_step=1,
            )
            self.assertIsNone(bridge.exchange(sample))
        finally:
            bridge.close()
            bridge.close()
        self.assertIsNone(bridge.runtime)

    def test_failed_start_leaves_bridge_retryable(self) -> None:
        cfg = _plan()
        bridge = TactileBridge(cfg, run_id="sim_retry_test", check_uipc=False)
        with (
            mock.patch.object(
                TactileRuntime, "start", side_effect=TactileUnavailable("boom")
            ),
            self.assertRaises(TactileUnavailable),
        ):
            bridge.start()
        self.assertIsNone(bridge._runtime)
        bridge.start()
        try:
            self.assertIsNotNone(bridge._runtime)
            self.assertTrue(cast(Any, bridge.runtime).health.alive)
        finally:
            bridge.close()

    @unittest.skipUnless(RUN_UIPC_INTEGRATION, UIPC_INTEGRATION_SKIP)
    def test_real_worker_startup(self) -> None:
        cfg = _plan()
        bridge = TactileBridge(cfg, run_id="sim_real_worker", check_uipc=True)
        bridge.start()
        left = np.eye(4, dtype=np.float64)
        left[:3, 3] = (0.4, -0.06, 0.20)
        right = np.eye(4, dtype=np.float64)
        right[:3, 3] = (0.4, 0.06, 0.20)
        frames = {cfg.pads[0].name: left, cfg.pads[1].name: right}
        try:
            self.assertEqual(bridge.reset(pad_frames=frames)["status"], "ready")
        finally:
            bridge.close()

    def test_reset_carries_attachment_and_object_frames(self) -> None:
        capture = _CaptureRuntime()
        bridge = TactileBridge(
            _plan(objects=(ObjectCfg("usb", "/World/actors/usb"),)),
            run_id="capture",
            runtime=cast(TactileRuntime, capture),
        )
        bridge.start()
        left = np.eye(4, dtype=np.float64)
        left[:3, 3] = (0.10, -0.02, 0.30)
        right = np.eye(4, dtype=np.float64)
        right[:3, 3] = (0.10, 0.02, 0.30)
        obj = np.eye(4, dtype=np.float64)
        obj[:3, 3] = (0.12, 0.0, 0.035)
        left_pad = np.eye(4, dtype=np.float64)
        left_pad[:3, 3] = (0.093132, -0.005240, 0.807600)
        right_pad = np.eye(4, dtype=np.float64)
        right_pad[:3, 3] = (0.093132, 0.005240, 0.807600)
        ack = bridge.reset(
            pad_frames={"left": left, "right": right},
            pad_body_frames={"left": left_pad, "right": right_pad},
            object_poses={"usb": obj},
            seed=17,
        )
        self.assertEqual(ack["status"], "ready")
        request = capture.requests[0]
        self.assertEqual(request["seed"], 17)
        pads = cast(list[dict[str, Any]], request["pads"])
        self.assertEqual([p["side"] for p in pads], ["left", "right"])
        np.testing.assert_allclose(
            np.asarray(pads[0]["T_world_body0"]).reshape(4, 4), left
        )
        np.testing.assert_allclose(
            np.asarray(pads[1]["T_world_body0"]).reshape(4, 4), right
        )
        np.testing.assert_allclose(bridge.pad_world_frames["left"], left @ left_pad)
        np.testing.assert_allclose(bridge.pad_world_frames["right"], right @ right_pad)
        objects = cast(list[dict[str, Any]], request["objects"])
        self.assertEqual(objects[0]["name"], "usb")
        np.testing.assert_allclose(
            np.asarray(objects[0]["T_world0"]).reshape(4, 4), obj
        )

    def test_reset_overrides_exactly_one_contact_object(self) -> None:
        capture = _CaptureRuntime()
        bridge = TactileBridge(
            _plan(
                objects=(
                    ObjectCfg("usb", "/World/actors/usb"),
                    ObjectCfg("slot", "/World/actors/slot"),
                )
            ),
            run_id="contact_object",
            runtime=cast(TactileRuntime, capture),
        )
        bridge.start()
        frames = {pad.name: np.eye(4) for pad in bridge.cfg.pads}
        poses = {"usb": np.eye(4), "slot": np.eye(4)}
        bridge.reset(
            pad_frames=frames, object_poses=poses, contact_object="/World/actors/slot"
        )
        objects = cast(list[dict[str, Any]], capture.requests[0]["config"]["objects"])
        self.assertEqual(
            {o["name"]: o["contact_object"] for o in objects},
            {"usb": False, "slot": True},
        )
        self.assertEqual([o.contact_object for o in bridge.cfg.objects], [False, False])
        self.assertEqual(
            [o.contact_object for o in bridge.episode_cfg.objects], [False, True]
        )
        with self.assertRaises(ValueError):
            bridge.reset(
                pad_frames=frames,
                object_poses=poses,
                contact_object="/World/actors/missing",
            )
        self.assertEqual(len(capture.requests), 1)

    def test_reset_rejects_negative_seed_and_parses_pad_surfaces(self) -> None:
        capture = _CaptureRuntime()
        cfg = _plan()
        bridge = TactileBridge(
            cfg, run_id="negative_seed", runtime=cast(TactileRuntime, capture)
        )
        frames = {pad.name: np.eye(4) for pad in cfg.pads}
        with self.assertRaises(ValueError):
            bridge.reset(pad_frames=frames, seed=-1)
        self.assertEqual(capture.requests, [])

        vertices = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
        triangles = np.array([[0, 1, 2]], dtype=np.int32)
        surf_capture = _CaptureRuntime(
            {
                "status": "ready",
                "pads": [
                    {
                        "name": "left",
                        "side": "left",
                        "rest_vertices": vertices.tolist(),
                        "triangles": triangles.tolist(),
                    }
                ],
            }
        )
        surf_bridge = TactileBridge(
            cfg, run_id="capture_pads", runtime=cast(TactileRuntime, surf_capture)
        )
        surf_bridge.reset(pad_frames=frames)
        handle = surf_bridge.pad_handle("left")
        np.testing.assert_allclose(
            surf_bridge.pad_surfaces[handle].rest_vertices, vertices
        )
        np.testing.assert_array_equal(
            surf_bridge.pad_surfaces[handle].triangles, triangles
        )
        self.assertEqual(surf_bridge.pad_surfaces_by_name["left"].name, "left")

    def test_handle_reads_and_valid_flags(self) -> None:
        object_T = np.eye(4, dtype=np.float64)
        object_T[:3, 3] = (0.40, 0.0, 0.035)
        state = _blank_state(
            seq=7, finger_seq=3, physx_step=14, timestamp_us=123456, n_objects=1
        )
        state.pad_n_vertices[:2] = [3, 2]
        state.pad_valid[:] = True
        state.pad_vertices[0, :3] = [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, 0.01, 0.0],
        ]
        state.pad_vertices[1, :2] = [[0.1, 0.0, 0.0], [0.11, 0.0, 0.0]]
        state.object_T[0] = object_T
        state.object_pose[0] = [0.40, 0.0, 0.035, 0.0, 0.0, 0.0, 1.0]
        state.object_valid[0] = True
        cfg = _plan(objects=(ObjectCfg("usb", "/World/actors/usb"),))
        bridge = TactileBridge(
            cfg,
            run_id="capture_handles",
            runtime=cast(TactileRuntime, _CaptureRuntime(state=state)),
        )
        bridge.reset(
            pad_frames={p.name: np.eye(4) for p in cfg.pads},
            object_poses={"usb": object_T},
        )
        sample = FingerSample(
            seq=3,
            physx_step=14,
            left_T=np.eye(4),
            right_T=np.eye(4),
            timestamp_ns=123456000,
        )
        bridge.exchange(sample)
        left = bridge.read_pad(bridge.pad_handle("left"))
        right = bridge.read_pad(bridge.pad_handle("right"))
        np.testing.assert_allclose(left.vertices, state.pad_vertices[0, :3])
        np.testing.assert_allclose(right.vertices, state.pad_vertices[1, :2])
        usb = bridge.read_object(bridge.object_handle("usb"))
        np.testing.assert_allclose(usb.T, object_T)
        with self.assertRaises(ValueError):
            bridge.read_pad(PadHandle(uid=99, name="missing", side="left", index=0))
        with self.assertRaises(ValueError):
            bridge.read_object(ObjectHandle(uid=99, name="missing", index=0))

        # Stale right pad remains valid while empty left pad is invalid.
        stale_state = _blank_state(
            seq=7, finger_seq=3, physx_step=14, timestamp_us=123456
        )
        stale_state.pad_n_vertices[:2] = [0, 2]
        stale_state.pad_stale[:2] = [False, True]
        stale_state.pad_valid[:2] = [False, True]
        stale_state.pad_vertices[1, :2] = [[0.1, 0.0, 0.0], [0.11, 0.0, 0.0]]
        stale_bridge = TactileBridge(
            _plan(),
            run_id="capture_valid",
            runtime=cast(TactileRuntime, _CaptureRuntime(state=stale_state)),
        )
        obs = stale_bridge.exchange(sample)
        assert obs is not None
        self.assertFalse(obs.pads["left"].valid)
        self.assertIsNone(obs.pads["left"].vertices)
        self.assertTrue(obs.pads["right"].valid)
        self.assertTrue(obs.pads["right"].stale)

    def test_fake_worker_captures_calibrated_reset(self) -> None:
        tests_dir = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "reset.json"
            base_cfg = _plan(objects=(ObjectCfg("usb", "/World/actors/usb"),))
            local = PadFrameCfg(
                body_name="panda_leftfinger",
                body_prim_path="/World/Robot/panda_leftfinger",
                pos=(0.01, 0.0, 0.02),
                rot_xyzw=(0.0, 0.0, 0.0, 1.0),
            )
            cfg = replace(
                base_cfg,
                pads=tuple(replace(pad, frame=local) for pad in base_cfg.pads),
                worker=WorkerCfg(
                    python=sys.executable,
                    workspace=directory,
                    env={
                        "PYTHONPATH": str(tests_dir),
                        "FAKE_RESET_CAPTURE": str(capture),
                    },
                ),
            )
            runtime = TactileRuntime(
                cfg,
                run_id="fake_capture",
                check_uipc=False,
                worker_module="fake_worker",
            )
            bridge = TactileBridge(cfg, run_id="fake_capture", runtime=runtime)
            runtime.start()
            bridge.start()
            left = np.eye(4, dtype=np.float64)
            left[:3, 3] = (0.10, -0.02, 0.30)
            right = np.eye(4, dtype=np.float64)
            right[:3, 3] = (0.10, 0.02, 0.30)
            obj = np.eye(4, dtype=np.float64)
            obj[:3, 3] = (0.12, 0.0, 0.035)
            try:
                bridge.reset(
                    pad_frames={"left": left, "right": right}, object_poses={"usb": obj}
                )
            finally:
                bridge.close()
            local_T = body_pose_to_T(np.asarray([*local.pos, *local.rot_xyzw]))
            assert bridge.pad_world_frames
            np.testing.assert_allclose(bridge.pad_world_frames["left"], left @ local_T)
            np.testing.assert_allclose(
                bridge.pad_world_frames["right"], right @ local_T
            )
            request = json.loads(capture.read_text(encoding="utf-8"))
            pads = cast(list[dict[str, Any]], request["pads"])
            self.assertEqual([p["side"] for p in pads], ["left", "right"])
            np.testing.assert_allclose(
                np.asarray(pads[0]["T_world_body0"]).reshape(4, 4), left
            )
            np.testing.assert_allclose(
                np.asarray(pads[1]["T_world_body0"]).reshape(4, 4), right
            )

    def test_disabled_bridge_refuses_start_and_reset(self) -> None:
        cfg = replace(_plan(), enabled=False)
        capture = _CaptureRuntime()
        bridge = TactileBridge(
            cfg, run_id="disabled_reset", runtime=cast(TactileRuntime, capture)
        )
        with self.assertRaises(RuntimeError):
            bridge.reset()
        self.assertEqual(capture.requests, [])
        with self.assertRaises(RuntimeError):
            TactileBridge(cfg, run_id="disabled", check_uipc=False).start()

    def test_reset_parses_object_surfaces_and_attaches_live_vertices(self) -> None:
        obj_verts = np.array(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=np.float64
        )
        obj_tris = np.array([[0, 1, 2]], dtype=np.int32)
        live_verts = np.zeros((MAX_FEM_OBJECTS, MAX_FEM_VERTS, 3), dtype=np.float32)
        live_verts[0, :3] = obj_verts.astype(np.float32) + np.float32(0.001)
        n_verts = np.zeros((MAX_FEM_OBJECTS,), dtype=np.int32)
        n_verts[0] = 3
        slots = np.full((MAX_OBJECTS,), -1, dtype=np.int32)
        slots[0] = 0
        state = replace(
            _blank_state(
                seq=2, finger_seq=1, physx_step=1, timestamp_us=1, n_objects=1
            ),
            object_T=np.broadcast_to(np.eye(4), (MAX_OBJECTS, 4, 4)).copy(),
            object_valid=np.ones((MAX_OBJECTS,), dtype=bool),
            pad_force_kind=np.ones((MAX_PADS,), dtype=np.uint8),
            object_surface_vertices=live_verts,
            object_surface_n_vertices=n_verts,
            object_surface_slot=slots,
        )

        class _FemCaptureRuntime(_CaptureRuntime):
            def reset(self, request: dict[str, Any]) -> dict[str, Any]:
                ack = super().reset(request)
                ack["object_surfaces"] = [
                    {
                        "name": "soft_red_block",
                        "slot": 0,
                        "rest_vertices": obj_verts.tolist(),
                        "triangles": obj_tris.tolist(),
                    }
                ]
                return ack

        cfg = _plan(
            objects=(
                ObjectCfg(
                    "soft_red_block",
                    "/World/actors/soft_red_block",
                    constitution="fem",
                    youngs_mpa=0.1,
                    poisson=0.45,
                ),
            )
        )
        bridge = TactileBridge(
            cfg,
            run_id="fem_surface",
            runtime=cast(TactileRuntime, _FemCaptureRuntime(initial_state=state)),
        )
        bridge.start()
        bridge.reset(
            pad_frames={p.name: np.eye(4) for p in cfg.pads},
            object_poses={"soft_red_block": np.eye(4)},
        )
        self.assertIn("soft_red_block", bridge.object_surfaces_by_name)
        surf = bridge.object_surfaces_by_name["soft_red_block"]
        self.assertEqual(surf.slot, 0)
        np.testing.assert_allclose(surf.rest_vertices, obj_verts)
        obs = bridge.latest_observation
        assert obs is not None
        got_verts = obs.objects["soft_red_block"].vertices
        assert got_verts is not None
        np.testing.assert_allclose(got_verts, live_verts[0, :3])


if __name__ == "__main__":
    unittest.main()

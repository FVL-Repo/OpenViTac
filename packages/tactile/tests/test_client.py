from __future__ import annotations

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from openvitac_tactile.client import TactileRuntime, TactileUnavailable
from openvitac_tactile.config import (
    DEFAULT_UIPC_WORKSPACE,
    PadCfg,
    PadFrameCfg,
    PadGeometryCfg,
    PadMaterialCfg,
    TactileCfg,
    WorkerCfg,
)


def _pad() -> PadCfg:
    return PadCfg(
        side="left",
        name="left",
        gelpad_prim_path="/World/Robot/gelpad_left",
        frame=PadFrameCfg(
            body_name="panda_leftfinger",
            body_prim_path="/World/Robot/panda_leftfinger",
            pos=(0.0, 0.0, 0.0),
            rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        ),
        geometry=PadGeometryCfg(max_surface_vertices=1024),
        material=PadMaterialCfg(),
    )


class ClientTests(unittest.TestCase):
    def test_import_does_not_import_pyuipc(self) -> None:
        import openvitac_tactile as tactile

        self.assertIsNotNone(tactile)
        self.assertNotIn("uipc", sys.modules)

    def test_skeleton_worker_lifecycle(self) -> None:
        cfg = TactileCfg(pads=(_pad(),), dt_s=1.0 / 120.0)
        rt = TactileRuntime(cfg, run_id="test_lifecycle", check_uipc=False)
        rt.start()
        try:
            self.assertTrue(rt.health.alive)
            ack = rt.reset({"dt_s": cfg.dt_s})
            self.assertEqual(ack["status"], "ready")
            self.assertEqual(rt.health.last_seq, 0)
            self.assertIsNone(rt.latest())
        finally:
            rt.close()
        self.assertFalse(rt.health.alive)
        rt.close()

    def test_invalid_serialized_config_fails_loud(self) -> None:
        cfg = TactileCfg(pads=(_pad(),), dt_s=1.0 / 120.0)
        rt = TactileRuntime(cfg, run_id="test_bad_config", check_uipc=False)
        rt.start()
        try:
            with self.assertRaises(TactileUnavailable):
                rt.reset({"config": {"enabled": True, "pads": [{"name": "bad"}]}})
        finally:
            rt.close()

    def test_missing_pyuipc_fails_loud(self) -> None:
        cfg = TactileCfg(pads=(_pad(),))
        rt = TactileRuntime(cfg, run_id="test_missing_uipc", check_uipc=True)
        with (
            mock.patch(
                "openvitac_tactile.client.importlib.util.find_spec", return_value=None
            ),
            self.assertRaises(TactileUnavailable),
        ):
            rt.start()

    def test_failed_start_cleans_up_and_allows_retry(self) -> None:
        cfg = TactileCfg(pads=(_pad(),), dt_s=1.0 / 120.0)
        rt = TactileRuntime(
            cfg,
            run_id="test_start_retry",
            check_uipc=False,
            worker_module="openvitac_tactile.missing_worker",
        )
        with self.assertRaises(TactileUnavailable):
            rt.start()
        self.assertIsNone(rt._proc)
        self.assertIsNone(rt._state_shm)
        self.assertIsNone(rt._finger_shm)
        # The same names must be creatable again; otherwise the failed start
        # leaked a named SHM segment.
        rt._worker_module = "openvitac_tactile.worker"
        rt.start()
        try:
            self.assertTrue(rt.health.alive)
        finally:
            rt.close()

    def test_reset_requires_start(self) -> None:
        cfg = TactileCfg(pads=(_pad(),))
        rt = TactileRuntime(cfg, run_id="test_not_started", check_uipc=False)
        with self.assertRaises(TactileUnavailable):
            rt.reset({})

    def test_default_workspace_isolated_and_cleaned_up(self) -> None:
        cfg = TactileCfg(pads=(_pad(),), dt_s=1.0 / 120.0)
        rt_a = TactileRuntime(cfg, run_id="iso_a", check_uipc=False)
        rt_b = TactileRuntime(cfg, run_id="iso_b", check_uipc=False)
        self.assertNotEqual(rt_a.workspace, rt_b.workspace)
        self.assertTrue(rt_a.workspace.startswith(f"{DEFAULT_UIPC_WORKSPACE}/"))
        self.assertIn(f"_{os.getpid()}", rt_a.workspace)

        rt_a.start()
        rt_b.start()
        try:
            ack_a = rt_a.reset({"dt_s": cfg.dt_s})
            ack_b = rt_b.reset({"dt_s": cfg.dt_s})
            self.assertEqual(ack_a["status"], "ready")
            self.assertEqual(ack_b["status"], "ready")
            Path(rt_a.workspace).mkdir(parents=True, exist_ok=True)
            marker = Path(rt_a.workspace) / "uipc_state"
            marker.write_text("active", encoding="utf-8")
        finally:
            rt_a.close()
            rt_b.close()
        self.assertFalse(Path(rt_a.workspace).exists())

    def test_custom_workspace_preserved_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            custom_dir = Path(directory) / "custom_uipc"
            custom_dir.mkdir()
            marker = custom_dir / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            cfg = TactileCfg(
                pads=(_pad(),),
                dt_s=1.0 / 120.0,
                worker=WorkerCfg(workspace=str(custom_dir)),
            )
            rt = TactileRuntime(cfg, run_id="custom_ws", check_uipc=False)
            self.assertEqual(rt.workspace, str(custom_dir))
            rt.start()
            try:
                self.assertEqual(rt.reset({"dt_s": cfg.dt_s})["status"], "ready")
            finally:
                rt.close()
            self.assertTrue(marker.exists())

    def test_worker_reset_forwards_workspace_arg(self) -> None:
        from dataclasses import asdict

        from openvitac_tactile import worker as worker_module

        with tempfile.TemporaryDirectory() as directory:
            cfg = TactileCfg(pads=(_pad(),), dt_s=1.0 / 120.0)
            rt = TactileRuntime(cfg, run_id="ws_fwd", check_uipc=False)
            rt.start()
            try:
                assert rt._state_shm is not None and rt._finger_shm is not None
                args = argparse.Namespace(
                    state_shm=rt._state_name,
                    finger_shm=rt._finger_name,
                    workspace=directory,
                    require_uipc=True,
                )
                w = worker_module.Worker(args)
                fake_state = worker_module.protocol.TactileState(
                    seq=1,
                    finger_seq=0,
                    physx_step=0,
                    timestamp_us=0,
                    object_T=np.zeros(
                        (worker_module.protocol.MAX_OBJECTS, 4, 4), dtype=np.float64
                    ),
                    object_pose=np.zeros(
                        (worker_module.protocol.MAX_OBJECTS, 7), dtype=np.float64
                    ),
                    object_valid=np.zeros(
                        (worker_module.protocol.MAX_OBJECTS,), dtype=np.bool_
                    ),
                    n_objects=0,
                    pad_vertices=np.zeros(
                        (
                            worker_module.protocol.MAX_PADS,
                            worker_module.protocol.MAX_PAD_VERTS,
                            3,
                        ),
                        dtype=np.float32,
                    ),
                    pad_n_vertices=np.zeros(
                        (worker_module.protocol.MAX_PADS,), dtype=np.int32
                    ),
                    pad_contact_gradient=np.zeros(
                        (worker_module.protocol.MAX_PADS, 4), dtype=np.float64
                    ),
                    pad_force=np.zeros(
                        (worker_module.protocol.MAX_PADS, 3), dtype=np.float64
                    ),
                    pad_force_kind=np.zeros(
                        (worker_module.protocol.MAX_PADS,), dtype=np.uint8
                    ),
                    pad_tracking_error_mm=np.zeros(
                        (worker_module.protocol.MAX_PADS,), dtype=np.float64
                    ),
                    pad_stale=np.zeros(
                        (worker_module.protocol.MAX_PADS,), dtype=np.bool_
                    ),
                    pad_valid=np.zeros(
                        (worker_module.protocol.MAX_PADS,), dtype=np.bool_
                    ),
                )
                fake_scene = SimpleNamespace(
                    pad_handles={"left": object()},
                    object_handles=[],
                    initial_state=lambda: fake_state,
                    pad_surface_data=lambda: [],
                    object_surface_data=lambda: [],
                    close=lambda: None,
                )
                sent: list[dict[str, object]] = []
                with (
                    mock.patch.object(worker_module, "_import_uipc", return_value=None),
                    mock.patch(
                        "openvitac_tactile.uipc_scene.build_scene",
                        return_value=fake_scene,
                    ) as build_mock,
                    mock.patch.object(worker_module, "_send", side_effect=sent.append),
                ):
                    w._reset({"request": {"config": asdict(cfg)}})
                w.finger_shm.close()
                w.state_shm.close()
                build_mock.assert_called_once()
                self.assertEqual(build_mock.call_args.kwargs["workspace"], directory)
                self.assertEqual(sent[-1]["ack"]["status"], "ready")  # type: ignore[index]
            finally:
                rt.close()


if __name__ == "__main__":
    unittest.main()

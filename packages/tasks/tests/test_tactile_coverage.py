"""Dynamic tactile-asset and actor invariants across all registered tasks."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from openvitac_tasks import TASKS

ASSETS = Path(__file__).resolve().parents[3] / "assets"


class TaskAssetInvariantsTests(unittest.TestCase):
    def test_every_task_has_valid_scene_uipc_meshes_and_contact_object(self) -> None:
        self.assertGreaterEqual(len(TASKS), 10)
        for name, task in TASKS.items():
            with self.subTest(task=name):
                specs = [
                    task.scene_spec(),
                    *(task.scene_spec(task.setup(s)) for s in range(8)),
                ]
                for spec in specs:
                    self.assertEqual(spec.embodiment, task.embodiment)
                    self.assertTrue(spec.cameras, f"{name}: missing cameras")
                    self.assertTrue(spec.sensors, f"{name}: missing tactile sensors")
                    dynamic_uipc = [
                        actor
                        for actor in spec.actors
                        if actor.dynamic and actor.authority == "uipc"
                    ]
                    self.assertTrue(dynamic_uipc, f"{name}: no dynamic UIPC actors")
                    for actor in spec.actors:
                        if actor.usd:
                            self.assertTrue(
                                (ASSETS / actor.usd).exists(),
                                f"{name}: missing asset {actor.usd}",
                            )
                        if actor.dynamic and actor.authority == "uipc":
                            mesh_rel = actor.tactile_mesh or (
                                actor.usd if actor.usd.endswith(".npz") else None
                            )
                            self.assertIsNotNone(
                                mesh_rel, f"{name}:{actor.id} lacks tactile_mesh"
                            )
                            assert mesh_rel is not None
                            mesh_path = ASSETS / mesh_rel
                            self.assertTrue(mesh_path.is_file(), f"missing {mesh_path}")
                            with np.load(mesh_path) as data:
                                self.assertIn("verts", data)
                                self.assertIn("tets", data)

                for seed in range(8):
                    rand = task.setup(seed)
                    ep_dynamic = {
                        a.prim_path
                        for a in task.scene_spec(rand).actors
                        if a.dynamic and a.authority == "uipc"
                    }
                    if rand.contact_object is not None:
                        self.assertIn(
                            rand.contact_object,
                            ep_dynamic,
                            f"{name}: {rand.contact_object!r} not in episode "
                            "dynamic UIPC actors",
                        )


if __name__ == "__main__":
    unittest.main()

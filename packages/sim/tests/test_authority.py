"""A ``uipc`` actor without a tactile worker is refused, not silently downgraded."""

from __future__ import annotations

import unittest

from openvitac_sim import Actor, require_tactile_worker


def _actor(prim: str, authority: str, *, dynamic: bool = True) -> Actor:
    return Actor(usd="x.usd", prim_path=prim, authority=authority, dynamic=dynamic)


class TactileAuthorityTests(unittest.TestCase):
    def test_uipc_actor_without_a_worker_is_refused(self) -> None:
        actors = [
            _actor("/World/Table", "physx", dynamic=False),
            _actor("/World/BlockA", "uipc"),
            _actor("/World/BlockB", "uipc"),
        ]
        with self.assertRaises(RuntimeError) as ctx:
            require_tactile_worker(actors, tactile_worker=False)
        message = str(ctx.exception)
        self.assertIn("/World/BlockA", message)
        self.assertIn("/World/BlockB", message)
        self.assertNotIn("/World/Table", message)

    def test_physx_only_scene_passes_without_a_worker(self) -> None:
        require_tactile_worker([_actor("/World/Block", "physx")], tactile_worker=False)

    def test_uipc_actor_is_fine_when_the_worker_runs(self) -> None:
        require_tactile_worker([_actor("/World/Block", "uipc")], tactile_worker=True)

    def test_empty_scene_passes_without_a_worker(self) -> None:
        require_tactile_worker((), tactile_worker=False)


if __name__ == "__main__":
    unittest.main()

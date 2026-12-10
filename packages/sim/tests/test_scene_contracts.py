"""Scene build contracts: render streams and UIPC pad proxies."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, cast

from openvitac_sim.scene import (
    _require_supported_render_streams,
    _requires_pad_proxy_disabling,
    _unsupported_render_requests,
)


def _spec(sensor_kind: str, *, dynamic_authority: str | None = None):
    sensors = (
        SimpleNamespace(pad_key="left", sensor=SimpleNamespace(kind=sensor_kind)),
    )
    actors = (
        ()
        if dynamic_authority is None
        else (SimpleNamespace(dynamic=True, authority=dynamic_authority),)
    )
    return SimpleNamespace(sensors=sensors, actors=actors)


def _tactile(render_kinds: tuple[str, ...]):
    pad = SimpleNamespace(name="left", render_kinds=render_kinds)
    return SimpleNamespace(pads=(pad,))


class RenderStreamContractTests(unittest.TestCase):
    def test_gsmini_rendering_and_unsupported_stream(self) -> None:
        spec = _spec("gsmini")
        tactile = _tactile(("rgb", "depth", "marker_rgb"))
        self.assertEqual(_unsupported_render_requests(spec, tactile), [])
        _require_supported_render_streams(spec, tactile)

        bad = _tactile(("gel_particle",))
        self.assertEqual(
            _unsupported_render_requests(spec, bad),
            ["left (gsmini): ['gel_particle']"],
        )
        with self.assertRaises(NotImplementedError):
            _require_supported_render_streams(spec, bad)

    def test_xense_rendering_and_unsupported_stream(self) -> None:
        spec = _spec("xense_ws")
        tactile = _tactile(("rgb", "depth", "marker_rgb"))
        self.assertEqual(_unsupported_render_requests(spec, tactile), [])
        _require_supported_render_streams(spec, tactile)

        bad = _tactile(("gel_particle", "force_field"))
        self.assertEqual(
            _unsupported_render_requests(spec, bad),
            ["left (xense_ws): ['gel_particle', 'force_field']"],
        )
        with self.assertRaises(NotImplementedError):
            _require_supported_render_streams(spec, bad)

    def test_neote_all_six_streams_are_supported(self) -> None:
        spec = _spec("neote")
        tactile = _tactile(
            (
                "rgb",
                "depth",
                "marker_rgb",
                "gel_particle",
                "force_field",
                "force_field_img",
            )
        )
        self.assertEqual(_unsupported_render_requests(spec, tactile), [])
        _require_supported_render_streams(spec, tactile)


class PadProxyContractTests(unittest.TestCase):
    def test_uipc_scenes_with_pad_proxies_require_disabling(self) -> None:
        for kind in ("gsmini", "neote", "xense_ws"):
            self.assertTrue(
                _requires_pad_proxy_disabling(
                    _spec(kind, dynamic_authority="uipc"),
                    cast(Any, object()),
                ),
                msg=kind,
            )

    def test_physx_and_missing_bridge_do_not_require_pad_proxies(self) -> None:
        self.assertFalse(
            _requires_pad_proxy_disabling(
                _spec("gsmini", dynamic_authority="physx"),
                cast(Any, object()),
            )
        )
        self.assertFalse(
            _requires_pad_proxy_disabling(
                _spec("xense_ws", dynamic_authority="uipc"),
                None,
            )
        )


class UipcJointPlanTests(unittest.TestCase):
    def test_gear_assembly_routes_revolute_joint_to_uipc_worker(self) -> None:
        from openvitac_sim.scene import _is_uipc_joint
        from openvitac_sim.tactile_plan import tactile_plan_from_scene
        from openvitac_tasks import TASKS

        spec = TASKS["gear_assembly"].scene_spec()
        tactile = tactile_plan_from_scene(spec)
        self.assertEqual(len(tactile.joints), 1)
        joint = tactile.joints[0]
        self.assertEqual(joint.name, "blue_gear")
        self.assertEqual(joint.parent, "base_static")
        self.assertEqual(joint.child, "blue_gear")
        self.assertEqual(joint.kind, "revolute")
        self.assertEqual(joint.axis, "Z")
        self.assertIsNone(joint.limits)
        self.assertTrue(_is_uipc_joint(spec, spec.joints[0]))


if __name__ == "__main__":
    unittest.main()

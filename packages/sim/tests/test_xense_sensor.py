"""Pure-CPU unit tests for the XenseWS tactile sensor and visual pass."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from openvitac_sim.imaging.objects import ObjectSurface
from openvitac_sim.sensor.base import (
    ContactObject,
    PadCameraRequest,
    Pose,
    ProxyHandle,
)
from openvitac_sim.sensor.ids import BodyId, CameraId
from openvitac_sim.sensor.snapshot import DeformableState, RigidState, TickSnapshot
from openvitac_sim.sensor.xense import (
    XENSE_OPTICS,
    BoundXenseSensor,
    XenseOptics,
    XenseSensor,
    XenseVisual,
)
from openvitac_spec.sensor import panda_xense_pair

# Matches the authored Xense Camera inside gelpad (z_pad = -0.026, looking +z_pad).
CAMERA_FROM_PAD = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.026],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
PAD_TO_WORLD = np.linalg.inv(CAMERA_FROM_PAD)
INTRINSICS = np.array(
    [
        [20.0 / 11.4 * 400.0, 0.0, 200.0],
        [0.0, 20.0 / 19.9 * 700.0, 350.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
IMAGE_SIZE = (400, 700)


def _pad_surface(
    z: float = 0.002, half_x: float = 0.014065, half_y: float = 0.0081335, n: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-half_x, half_x, n)
    ys = np.linspace(-half_y, half_y, n)
    vertices = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float64)
    triangles: list[tuple[int, int, int]] = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            triangles.extend(((a, a + n, a + 1), (a + 1, a + n, a + n + 1)))
    return vertices, np.asarray(triangles, dtype=np.int32)


def _box(half_xy: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = half_xy, half_xy
    vertices = np.array(
        [
            [-x, -y, z0],
            [x, -y, z0],
            [x, y, z0],
            [-x, y, z0],
            [-x, -y, z1],
            [x, -y, z1],
            [x, y, z1],
            [-x, y, z1],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return vertices, triangles


def _surface(name: str = "block") -> ObjectSurface:
    vertices, triangles = _box(0.004, 0.0, 0.016)
    return ObjectSurface.from_mesh(
        body=name, prim_path=f"/World/{name}", vertices=vertices, triangles=triangles
    )


def _pose(plane_z: float) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = plane_z
    return pose


class _FakeSoftBody:
    def __init__(self, body_id: BodyId) -> None:
        self._id = body_id
        self.staged: list[Pose] = []

    @property
    def id(self) -> BodyId:
        return self._id

    def stage(self, pose: Pose) -> None:
        self.staged.append(pose)


class _RecordingProxy:
    def __init__(self) -> None:
        self.updates: list[tuple[np.ndarray, np.ndarray]] = []

    def update(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        self.updates.append(
            (np.array(vertices, copy=True), np.array(triangles, copy=True))
        )


class _FakeBuilder:
    def __init__(self, body_name: str, objects: tuple[ContactObject, ...]) -> None:
        self._body_name = body_name
        self._objects = objects
        self.removed_proxies: list[BodyId] = []
        self.visual_proxies: list[str] = []
        self.proxies: list[_RecordingProxy] = []

    def body(self, name: str) -> BodyId | None:
        return BodyId(name) if name == self._body_name else None

    def add_soft_body(self, pad_key: str) -> _FakeSoftBody:
        return _FakeSoftBody(BodyId(pad_key))

    def add_pad_camera(self, prim_path: str, spec: PadCameraRequest) -> CameraId:
        return CameraId(spec.side)

    def add_visual_proxy(self, prim_path: str) -> ProxyHandle:
        self.visual_proxies.append(prim_path)
        proxy = _RecordingProxy()
        self.proxies.append(proxy)
        return proxy

    def remove_pad_proxy(self, body: BodyId) -> None:
        self.removed_proxies.append(body)

    def contact_objects(self) -> tuple[ContactObject, ...]:
        return self._objects

    def frames(self) -> Mapping[str, Pose]:
        return {}


class _FakeWorld:
    def __init__(
        self,
        *,
        rest_vertices: np.ndarray,
        rest_triangles: np.ndarray,
        camera_from_pad: np.ndarray = CAMERA_FROM_PAD,
    ) -> None:
        self._rest_vertices = rest_vertices
        self._rest_triangles = rest_triangles
        self._pad_frame = np.eye(4, dtype=np.float64)
        self._camera_pose = np.linalg.inv(camera_from_pad)

    def pad_surface(self, body: BodyId) -> tuple[np.ndarray, np.ndarray]:
        return self._rest_vertices, self._rest_triangles

    def pad_frame(self, body: BodyId) -> np.ndarray:
        return self._pad_frame

    def rest_camera_pose(self, body: BodyId) -> np.ndarray:
        return self._camera_pose

    def object_surface(self, body: BodyId) -> tuple[np.ndarray, np.ndarray]:
        raise KeyError(body)

    def camera_intrinsics(self, body: BodyId) -> np.ndarray:
        return INTRINSICS


class XenseVisualTests(unittest.TestCase):
    def test_bind_calibrates_400x700_aperture_and_11x20_markers(self) -> None:
        vertices, _ = _pad_surface()
        visual = XenseVisual.bind(
            side="left",
            rest_vertices=vertices,
            camera_from_pad=CAMERA_FROM_PAD,
            camera_intrinsics=INTRINSICS,
            image_size=IMAGE_SIZE,
            optics=XenseOptics(use_real_background=False),
        )
        self.assertEqual(visual.image_size, (400, 700))
        self.assertEqual(visual.aperture.shape, (700, 400))
        self.assertTrue(bool(visual.aperture.all()))
        self.assertEqual(visual.marker_pixels.shape, (220, 2))
        self.assertAlmostEqual(float(np.median(visual.rest_plane_depth)), 0.028, 6)
        np.testing.assert_allclose(visual.camera_offset, np.eye(4), atol=1e-12)

    def test_bind_accepts_coarse_worker_box_surface(self) -> None:
        xs = np.linspace(-0.015, 0.015, 9)
        ys = np.linspace(-0.002, 0.002, 2)
        zs = np.linspace(-0.010, 0.010, 6)
        coarse_verts = np.array(
            [[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64
        )
        visual = XenseVisual.bind(
            side="right",
            rest_vertices=coarse_verts,
            camera_from_pad=CAMERA_FROM_PAD,
            camera_intrinsics=INTRINSICS,
            image_size=IMAGE_SIZE,
            optics=XenseOptics(use_real_background=False),
        )
        self.assertTrue(bool(visual.aperture.all()))
        self.assertEqual(visual.marker_pixels.shape, (220, 2))
        self.assertAlmostEqual(float(np.median(visual.rest_plane_depth)), 0.028, 6)

    def test_bind_recenters_off_center_camera(self) -> None:
        vertices, _ = _pad_surface()
        off_center = CAMERA_FROM_PAD.copy()
        off_center[0, 3] = 0.006
        off_center[1, 3] = -0.008
        visual = XenseVisual.bind(
            side="left",
            rest_vertices=vertices,
            camera_from_pad=off_center,
            camera_intrinsics=INTRINSICS,
            image_size=IMAGE_SIZE,
            optics=XenseOptics(use_real_background=False),
        )
        self.assertTrue(bool(visual.aperture.all()))
        self.assertEqual(visual.marker_pixels.shape, (220, 2))
        np.testing.assert_allclose(visual.camera_from_pad, CAMERA_FROM_PAD, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.inv(off_center) @ visual.camera_offset,
            PAD_TO_WORLD,
            atol=1e-12,
        )

    def test_contact_depth_and_height_map(self) -> None:
        vertices, _ = _pad_surface()
        optics = XenseOptics(use_real_background=False)
        visual = XenseVisual.bind(
            side="left",
            rest_vertices=vertices,
            camera_from_pad=CAMERA_FROM_PAD,
            camera_intrinsics=INTRINSICS,
            image_size=IMAGE_SIZE,
            objects=(_surface(),),
            optics=optics,
        )
        rest_depth = visual.object_depth({"block": _pose(0.010)}, PAD_TO_WORLD)
        self.assertEqual(float(visual.height_map_mm(rest_depth).max()), 0.0)

        penetration_mm = 1.2
        depth = visual.object_depth(
            {"block": _pose(optics.plane_height() - penetration_mm * 1e-3)},
            PAD_TO_WORLD,
        )
        height = visual.height_map_mm(depth)
        self.assertAlmostEqual(float(height.max()), penetration_mm, places=4)
        self.assertGreater(int((height > 0.5).sum()), 0)

    def test_markers_deflect_under_contact(self) -> None:
        vertices, _ = _pad_surface()
        visual = XenseVisual.bind(
            side="left",
            rest_vertices=vertices,
            camera_from_pad=CAMERA_FROM_PAD,
            camera_intrinsics=INTRINSICS,
            image_size=IMAGE_SIZE,
            optics=XenseOptics(use_real_background=False),
        )
        rest_pos = visual.marker_positions(np.zeros((700, 400)))
        ys, xs = np.mgrid[0:700, 0:400]
        target = visual.marker_pixels[10 * 11 + 2]
        dist_sq = (xs - target[0]) ** 2 + (ys - target[1]) ** 2
        bump = 1.5 * np.exp(-(dist_sq / (2 * 25.0**2)))
        moved_pos = visual.marker_positions(bump)
        delta = np.linalg.norm(moved_pos[10 * 11 + 2] - rest_pos[10 * 11 + 2])
        self.assertGreater(float(delta), 1.0)
        rest_mask = visual.marker_mask(np.zeros((700, 400)))
        moved_mask = visual.marker_mask(bump)
        self.assertEqual(rest_mask.shape, (700, 400))
        self.assertFalse(np.array_equal(rest_mask, moved_mask))

    def test_real_blur_background_loading_and_fallback(self) -> None:
        bg_left = XENSE_OPTICS.load_background(IMAGE_SIZE, "left")
        bg_right = XENSE_OPTICS.load_background(IMAGE_SIZE, "right")
        self.assertEqual(bg_left.shape, (700, 400, 3))
        self.assertEqual(bg_right.shape, (700, 400, 3))
        self.assertFalse(np.array_equal(bg_left, bg_right))

        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp)
            sample = np.full((70, 40, 3), 123, dtype=np.uint8)
            Image.fromarray(sample).save(custom_dir / "real_left_blur_bg.png")
            loaded = XenseOptics(background_dir=custom_dir).load_background(
                IMAGE_SIZE, "left"
            )
            self.assertEqual(loaded.shape, (700, 400, 3))
            self.assertTrue(np.all(loaded == 123))

            fallback = XenseOptics(background_dir=custom_dir).load_background(
                IMAGE_SIZE, "right"
            )
            expected = XenseOptics(background_dir=custom_dir).background(
                IMAGE_SIZE, "right"
            )
            np.testing.assert_array_equal(fallback, expected)


class XenseSensorTests(unittest.TestCase):
    def test_attach_bind_and_observe_with_procedural_backend(self) -> None:
        binding = panda_xense_pair()[0]
        self.assertTrue(XenseSensor.pad_proxy)
        self.assertEqual(
            XenseSensor.supported_streams, frozenset({"rgb", "depth", "marker_rgb"})
        )
        sensor = XenseSensor(
            binding=binding,
            pad_key="left",
            optical_backend="procedural",
            taxim_device="cpu",
            optics=XenseOptics(use_real_background=False),
        )
        builder = _FakeBuilder(
            binding.body_name,
            (ContactObject(BodyId("block"), "/World/block", "/tmp/block.usd"),),
        )
        handles = sensor.attach(builder)
        self.assertEqual(builder.removed_proxies, [BodyId(binding.body_name)])
        self.assertEqual(builder.visual_proxies, [binding.gelpad_prim_path])

        pad_verts, pad_tris = _pad_surface()
        off_center = CAMERA_FROM_PAD.copy()
        off_center[0, 3] = 0.004
        off_center[1, 3] = -0.005
        world = _FakeWorld(
            rest_vertices=pad_verts,
            rest_triangles=pad_tris,
            camera_from_pad=off_center,
        )
        obj_verts, obj_tris = _box(0.004, 0.0, 0.016)
        with mock.patch(
            "openvitac_sim.sensor.optical_pad.load_usd_surface",
            return_value=(obj_verts, obj_tris),
        ):
            bound = sensor.bind(world)
        self.assertIsInstance(bound, BoundXenseSensor)
        self.assertEqual(bound.aperture_mask().shape, (700, 400))
        self.assertEqual(len(builder.proxies[0].updates), 1)

        deformed_verts = pad_verts + np.array([0.0, 0.0, -0.0004])
        snap = TickSnapshot(
            step_index=1,
            timestamp_us=1000,
            bodies={
                BodyId("block"): RigidState(Pose(_pose(0.001))),
                BodyId(binding.body_name): RigidState(Pose.identity()),
            },
            deformables={
                handles.soft_body.id: DeformableState(
                    frame=Pose.identity(),
                    vertices=deformed_verts,
                    triangles=pad_tris,
                )
            },
            cameras={handles.camera: Pose(np.linalg.inv(off_center))},  # type: ignore[dict-item]
        )
        bound.sync(snap)
        bound.publish(snap)
        self.assertEqual(len(builder.proxies[0].updates), 2)
        np.testing.assert_allclose(builder.proxies[0].updates[1][0], deformed_verts)
        obs = bound.observe(snap)
        streams = obs.streams()
        self.assertEqual(set(streams), {"rgb", "depth", "marker_rgb"})
        self.assertEqual(streams["rgb"].shape, (700, 400, 3))
        self.assertEqual(streams["marker_rgb"].shape, (700, 400, 3))
        self.assertEqual(streams["depth"].shape, (700, 400))
        self.assertEqual(streams["depth"].dtype, np.float32)
        height_mm = obs.extras()["height_mm"]
        self.assertAlmostEqual(float(height_mm.max()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()

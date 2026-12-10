"""Pure-CPU unit tests for the Neote tactile sensor streams."""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import numpy as np
from numpy.typing import NDArray

from openvitac_sim.sensor.base import (
    ContactObject,
    PadCameraRequest,
    ProxyHandle,
    SoftBodyHandle,
)
from openvitac_sim.sensor.ids import BodyId, CameraId, Pose
from openvitac_sim.sensor.neote import (
    BoundNeoteSensor,
    NeoteOptics,
    NeoteSensor,
)
from openvitac_sim.sensor.snapshot import DeformableState, RigidState, TickSnapshot
from openvitac_spec.sensor import MountSpec, SensorBinding, StreamKind
from openvitac_spec.sensor import NeoteSensor as NeoteSensorCfg

CAMERA_FROM_PAD = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.024254],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
PAD_TO_WORLD = np.linalg.inv(CAMERA_FROM_PAD)
INTRINSICS = np.array(
    [[320.0, 0.0, 160.0], [0.0, 20.0 / 18.0 * 240.0, 120.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _pad_mesh_two_layer(
    *,
    z_front: float = 0.004,
    z_back: float = 0.0,
    half_x: float = 0.0126,
    half_y: float = 0.0104,
    n: int = 9,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Two-layer synthetic gelpad mesh (front contact face + rigid back base)."""
    xs = np.linspace(-half_x, half_x, n)
    ys = np.linspace(-half_y, half_y, n)
    front = np.array([[x, y, z_front] for y in ys for x in xs], dtype=np.float64)
    back = np.array([[x, y, z_back] for y in ys for x in xs], dtype=np.float64)
    vertices = np.vstack((front, back))
    triangles: list[tuple[int, int, int]] = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            triangles.extend(((a, a + n, a + 1), (a + 1, a + n, a + n + 1)))
    return vertices, np.asarray(triangles, dtype=np.int32)


def _box_mesh(
    half_xy: float = 0.004, z0: float = 0.0, z1: float = 0.016
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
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


class _FakeProxy:
    def __init__(self) -> None:
        self.updates: list[tuple[NDArray[Any], NDArray[Any]]] = []

    def update(self, vertices: NDArray[Any], triangles: NDArray[Any]) -> None:
        self.updates.append(
            (np.array(vertices, copy=True), np.array(triangles, copy=True))
        )


class _FakeSoftBody:
    def __init__(self, body_id: BodyId) -> None:
        self._id = body_id
        self.staged: list[Pose] = []

    @property
    def id(self) -> BodyId:
        return self._id

    def stage(self, pose: Pose) -> None:
        self.staged.append(pose)


@dataclass
class _FakeWorldBuilder:
    case_body: str = "gelsight_mini_case_left"
    objects_list: tuple[ContactObject, ...] = (
        ContactObject(
            id=BodyId("block"),
            prim_path="/World/block",
            usd_path="/tmp/fake_block.usd",
        ),
    )
    removed_proxies: list[BodyId] = field(default_factory=list)
    soft_bodies: dict[str, _FakeSoftBody] = field(default_factory=dict)
    proxies: dict[str, _FakeProxy] = field(default_factory=dict)

    def body(self, name: str) -> BodyId | None:
        if name == self.case_body:
            return BodyId(name)
        return None

    def add_soft_body(self, pad_key: str) -> SoftBodyHandle:
        handle = _FakeSoftBody(BodyId(f"soft_{pad_key}"))
        self.soft_bodies[pad_key] = handle
        return handle

    def add_pad_camera(self, prim_path: str, spec: PadCameraRequest) -> CameraId:
        return CameraId(prim_path)

    def add_visual_proxy(self, prim_path: str) -> ProxyHandle:
        proxy = _FakeProxy()
        self.proxies[prim_path] = proxy
        return proxy

    def remove_pad_proxy(self, body: BodyId) -> None:
        self.removed_proxies.append(body)

    def contact_objects(self) -> tuple[ContactObject, ...]:
        return self.objects_list

    def frames(self) -> Mapping[str, Pose]:
        return {}


@dataclass
class _FakeWorld:
    rest_vertices: NDArray[np.float64]
    triangles: NDArray[np.int32]
    pad_frame_mat: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(4, dtype=np.float64)
    )
    camera_pose_mat: NDArray[np.float64] = field(
        default_factory=lambda: PAD_TO_WORLD.copy()
    )
    intrinsics_mat: NDArray[np.float64] = field(
        default_factory=lambda: INTRINSICS.copy()
    )

    def pad_surface(
        self, body: BodyId
    ) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
        return self.rest_vertices, self.triangles

    def pad_frame(self, body: BodyId) -> NDArray[np.float64]:
        return self.pad_frame_mat

    def rest_camera_pose(self, body: BodyId) -> NDArray[np.float64]:
        return self.camera_pose_mat

    def object_surface(
        self, body: BodyId
    ) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
        raise KeyError(body)

    def camera_intrinsics(self, body: BodyId) -> NDArray[np.float64]:
        return self.intrinsics_mat


def _make_binding(
    *,
    pad_key: str = "left",
    streams: tuple[StreamKind, ...] = (
        "rgb",
        "depth",
        "marker_rgb",
        "gel_particle",
        "force_field",
        "force_field_img",
    ),
) -> SensorBinding:
    return SensorBinding(
        pad_key=pad_key,
        sensor=NeoteSensorCfg(),
        body_name=f"gelsight_mini_case_{pad_key}",
        body_prim_path=f"/World/Robot/gelsight_mini_case_{pad_key}",
        case_prim_path=f"/World/Robot/gelsight_mini_case_{pad_key}",
        gelpad_prim_path=f"/World/Robot/gelpad_{pad_key}",
        mount=MountSpec(
            mount_id=f"neote_{pad_key}",
            camera_prim=f"/World/Robot/gelsight_mini_case_{pad_key}/Camera",
        ),
        streams=streams,
    )


def _bind_neote(
    *,
    pad_key: str = "left",
    streams: tuple[StreamKind, ...] = (
        "rgb",
        "depth",
        "marker_rgb",
        "gel_particle",
        "force_field",
        "force_field_img",
    ),
    rest_vertices: NDArray[np.float64] | None = None,
    triangles: NDArray[np.int32] | None = None,
    optics: NeoteOptics | None = None,
    objects: tuple[ContactObject, ...] | None = None,
) -> tuple[BoundNeoteSensor, _FakeWorldBuilder, _FakeWorld]:
    verts, tris = _pad_mesh_two_layer()
    if rest_vertices is not None:
        verts = rest_vertices
    if triangles is not None:
        tris = triangles
    builder = _FakeWorldBuilder(
        case_body=f"gelsight_mini_case_{pad_key}",
        objects_list=(
            objects
            if objects is not None
            else (
                ContactObject(
                    id=BodyId("block"),
                    prim_path="/World/block",
                    usd_path="/tmp/fake_block.usd",
                ),
            )
        ),
    )
    sensor = NeoteSensor(
        binding=_make_binding(pad_key=pad_key, streams=streams),
        pad_key=pad_key,
        optical_backend="procedural",
        taxim_device="cpu",
        optics=optics or NeoteOptics(),
        finger_body=f"panda_{pad_key}finger",
    )
    sensor.attach(builder)
    world = _FakeWorld(rest_vertices=verts, triangles=tris)
    box_verts, box_tris = _box_mesh()
    with mock.patch(
        "openvitac_sim.sensor.neote.load_usd_surface",
        return_value=(box_verts, box_tris),
    ):
        bound = sensor.bind(world)
    return bound, builder, world


def _make_snapshot(
    bound: BoundNeoteSensor,
    *,
    pad_vertices: NDArray[np.float64],
    pad_triangles: NDArray[np.int32],
    object_z: float,
    camera_pose: NDArray[np.float64] = PAD_TO_WORLD,
    object_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> TickSnapshot:
    obj_pose = np.eye(4, dtype=np.float64)
    obj_pose[0, 3] = object_offset_xy[0]
    obj_pose[1, 3] = object_offset_xy[1]
    obj_pose[2, 3] = object_z
    assert bound.camera is not None
    return TickSnapshot(
        step_index=1,
        timestamp_us=1000,
        bodies={
            bound.finger_body: RigidState(pose=Pose.identity()),
            BodyId("block"): RigidState(pose=Pose(obj_pose)),
        },
        deformables={
            bound.soft_body.id: DeformableState(
                frame=Pose.identity(),
                vertices=pad_vertices,
                triangles=pad_triangles,
            )
        },
        cameras={bound.camera: Pose(camera_pose)},
    )


class NeoteSensorTests(unittest.TestCase):
    def test_supported_streams_and_lifecycle(self) -> None:
        self.assertTrue(NeoteSensor.pad_proxy)
        self.assertEqual(
            NeoteSensor.supported_streams,
            frozenset(
                {
                    "rgb",
                    "depth",
                    "marker_rgb",
                    "gel_particle",
                    "force_field",
                    "force_field_img",
                }
            ),
        )
        bound, builder, world = _bind_neote()
        self.assertEqual(
            builder.removed_proxies, [BodyId("gelsight_mini_case_left")]
        )
        self.assertEqual(bound.camera_from_pad.shape, (4, 4))
        self.assertEqual(bound.aperture_mask().shape, (240, 320))
        snap = _make_snapshot(
            bound,
            pad_vertices=world.rest_vertices,
            pad_triangles=world.triangles,
            object_z=0.010,
        )
        bound.sync(snap)
        self.assertEqual(len(builder.soft_bodies["left"].staged), 1)
        bound.publish(snap)
        self.assertEqual(
            len(builder.proxies["/World/Robot/gelpad_left"].updates), 2
        )

    def test_zero_contact_outputs_and_seed_determinism(self) -> None:
        bound_left, _, world_left = _bind_neote(pad_key="left")
        bound_right, _, world_right = _bind_neote(pad_key="right")

        snap_left = _make_snapshot(
            bound_left,
            pad_vertices=world_left.rest_vertices,
            pad_triangles=world_left.triangles,
            object_z=0.010,
        )
        obs_left = bound_left.observe(snap_left)
        streams_left = obs_left.streams()
        self.assertEqual(
            set(streams_left.keys()),
            {
                "rgb",
                "depth",
                "marker_rgb",
                "gel_particle",
                "force_field",
                "force_field_img",
            },
        )

        ff = streams_left["force_field"]
        self.assertEqual(ff.shape, (48, 64, 3))
        self.assertEqual(ff.dtype, np.float32)
        self.assertTrue(np.array_equal(ff, np.zeros_like(ff)))

        gp_left = streams_left["gel_particle"]
        self.assertEqual(gp_left.shape, (240, 320, 3))
        self.assertEqual(gp_left.dtype, np.uint8)
        self.assertGreater(float(gp_left.std()), 5.0)

        ff_img = streams_left["force_field_img"]
        self.assertEqual(ff_img.shape, (240, 320, 3))
        self.assertEqual(ff_img.dtype, np.uint8)
        self.assertTrue(np.array_equal(ff_img, np.zeros_like(ff_img)))

        snap_right = _make_snapshot(
            bound_right,
            pad_vertices=world_right.rest_vertices,
            pad_triangles=world_right.triangles,
            object_z=0.010,
        )
        gp_right = bound_right.observe(snap_right).streams()["gel_particle"]
        self.assertFalse(np.array_equal(gp_left, gp_right))
        # Re-observing the same rest frame is bit-exact deterministic.
        gp_left_again = bound_left.observe(snap_left).streams()["gel_particle"]
        self.assertTrue(np.array_equal(gp_left, gp_left_again))

    def test_normal_indentation_forces_heatmap_and_particle_bulge(self) -> None:
        bound, _, world = _bind_neote()
        rest_snap = _make_snapshot(
            bound,
            pad_vertices=world.rest_vertices,
            pad_triangles=world.triangles,
            object_z=0.010,
        )
        rest_gp = bound.observe(rest_snap).streams()["gel_particle"]

        # Block z0 = 0.0, z1 = 0.016 at z = 0.0025 => penetrates z <= 0.004 by 1.5 mm.
        indent_snap = _make_snapshot(
            bound,
            pad_vertices=world.rest_vertices,
            pad_triangles=world.triangles,
            object_z=0.0025,
        )
        obs = bound.observe(indent_snap)
        streams = obs.streams()
        ff = streams["force_field"]
        ff_img = streams["force_field_img"]
        indent_gp = streams["gel_particle"]

        self.assertGreater(float(ff[..., 2].max()), 0.0)
        self.assertEqual(float(ff[..., 2].min()), 0.0)
        self.assertAlmostEqual(float(np.abs(ff[..., :2]).max()), 0.0, places=7)

        # Heatmap has warm red/green normal signal and zero blue channel (no arrows).
        self.assertGreater(int(ff_img[..., 0].max()), 0)
        self.assertGreater(int(ff_img[..., 1].max()), 0)
        self.assertEqual(int(ff_img[..., 2].max()), 0)

        # Particle coating shifts locally around the contact bulge.
        diff = np.abs(indent_gp.astype(np.int16) - rest_gp.astype(np.int16))
        self.assertGreater(float(diff.mean()), 0.2)
        self.assertGreater(int(diff.max()), 10)

    def test_tangential_shear_sign_and_arrows(self) -> None:
        bound, _, world = _bind_neote()
        # Shift contact-face vertices (+x_pad = +du, +y_pad = +dv in camera frame).
        sheared_verts = world.rest_vertices.copy()
        sheared_verts[bound.front_mask, 0] += 0.0006
        sheared_verts[bound.front_mask, 1] += 0.0004
        snap_pos = _make_snapshot(
            bound,
            pad_vertices=sheared_verts,
            pad_triangles=world.triangles,
            object_z=0.0025,
        )
        streams_pos = bound.observe(snap_pos).streams()
        ff_pos = streams_pos["force_field"]
        ff_img_pos = streams_pos["force_field_img"]

        self.assertGreater(float(ff_pos[..., 0].sum()), 0.0)
        self.assertGreater(float(ff_pos[..., 1].sum()), 0.0)
        self.assertGreater(float(ff_pos[..., 2].max()), 0.0)

        # White shear arrows appear in force_field_img (B == 255 on arrow pixels).
        white_pixels = np.all(ff_img_pos == 255, axis=-1)
        self.assertTrue(bool(white_pixels.any()))

        # Reversing tangential displacement flips (fx, fy) signs.
        sheared_neg = world.rest_vertices.copy()
        sheared_neg[bound.front_mask, 0] -= 0.0006
        sheared_neg[bound.front_mask, 1] -= 0.0004
        snap_neg = _make_snapshot(
            bound,
            pad_vertices=sheared_neg,
            pad_triangles=world.triangles,
            object_z=0.0025,
        )
        ff_neg = bound.observe(snap_neg).streams()["force_field"]
        self.assertLess(float(ff_neg[..., 0].sum()), 0.0)
        self.assertLess(float(ff_neg[..., 1].sum()), 0.0)

    def test_rigid_translation_and_baseline_drift_cancel_shear(self) -> None:
        bound, _, world = _bind_neote()
        shift = np.array([0.12, -0.07, 0.25], dtype=np.float64)
        moved_verts = world.rest_vertices + shift
        moved_cam = PAD_TO_WORLD.copy()
        moved_cam[:3, 3] += shift
        # Translate block with the pad so there is indentation but zero elastic shear.
        obj_pose = np.eye(4, dtype=np.float64)
        obj_pose[:3, 3] = shift + np.array([0.0, 0.0, 0.0025])
        assert bound.camera is not None
        snap = TickSnapshot(
            step_index=1,
            timestamp_us=1000,
            bodies={
                bound.finger_body: RigidState(pose=Pose.identity()),
                BodyId("block"): RigidState(pose=Pose(obj_pose)),
            },
            deformables={
                bound.soft_body.id: DeformableState(
                    frame=Pose.identity(),
                    vertices=moved_verts,
                    triangles=world.triangles,
                )
            },
            cameras={bound.camera: Pose(moved_cam)},
        )
        ff = bound.observe(snap).streams()["force_field"]
        self.assertGreater(float(ff[..., 2].max()), 0.0)
        self.assertAlmostEqual(float(np.abs(ff[..., :2]).max()), 0.0, places=6)

        # Rigid spring-lag drift of all pad vertices relative to camera cancels out.
        lagged_verts = world.rest_vertices + np.array(
            [0.0004, -0.0003, 0.0], dtype=np.float64
        )
        lag_snap = _make_snapshot(
            bound,
            pad_vertices=lagged_verts,
            pad_triangles=world.triangles,
            object_z=0.0025,
        )
        ff_lag = bound.observe(lag_snap).streams()["force_field"]
        self.assertAlmostEqual(
            float(np.abs(ff_lag[..., :2]).max()), 0.0, places=6
        )

    def test_stream_subset_filtering(self) -> None:
        bound_ff, _, world_ff = _bind_neote(streams=("force_field",))
        snap_ff = _make_snapshot(
            bound_ff,
            pad_vertices=world_ff.rest_vertices,
            pad_triangles=world_ff.triangles,
            object_z=0.0025,
        )
        with mock.patch.object(
            bound_ff.backend, "render", wraps=bound_ff.backend.render
        ) as render_spy:
            streams_ff = bound_ff.observe(snap_ff).streams()
            self.assertEqual(set(streams_ff.keys()), {"force_field"})
            render_spy.assert_not_called()

        bound_depth, _, world_depth = _bind_neote(streams=("depth",))
        snap_depth = _make_snapshot(
            bound_depth,
            pad_vertices=world_depth.rest_vertices,
            pad_triangles=world_depth.triangles,
            object_z=0.0025,
        )
        with mock.patch.object(
            bound_depth.backend, "render", wraps=bound_depth.backend.render
        ) as render_spy:
            streams_depth = bound_depth.observe(snap_depth).streams()
            self.assertEqual(set(streams_depth.keys()), {"depth"})
            render_spy.assert_not_called()

        bound_gp, _, world_gp = _bind_neote(
            streams=("gel_particle", "force_field_img")
        )
        snap_gp = _make_snapshot(
            bound_gp,
            pad_vertices=world_gp.rest_vertices,
            pad_triangles=world_gp.triangles,
            object_z=0.0025,
        )
        streams_gp = bound_gp.observe(snap_gp).streams()
        self.assertEqual(set(streams_gp.keys()), {"gel_particle", "force_field_img"})

    def test_zero_triangle_fallback_nearest_front_vertex(self) -> None:
        verts, _ = _pad_mesh_two_layer()
        empty_tris = np.empty((0, 3), dtype=np.int32)
        bound, _, world = _bind_neote(rest_vertices=verts, triangles=empty_tris)
        self.assertTrue(np.array_equal(bound.grid_valid, bound.aperture_grid))
        sheared = world.rest_vertices.copy()
        sheared[bound.front_mask, 0] += 0.0005
        snap = _make_snapshot(
            bound,
            pad_vertices=sheared,
            pad_triangles=empty_tris,
            object_z=0.0025,
        )
        ff = bound.observe(snap).streams()["force_field"]
        self.assertGreater(float(ff[..., 0].sum()), 0.0)
        self.assertGreater(float(ff[..., 2].max()), 0.0)


if __name__ == "__main__":
    unittest.main()

"""Neote tactile sensor: optical streams, particle advection and 3D force field."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from openvitac_spec.sensor import SensorBinding, StreamKind

from ..imaging.objects import ObjectSurface
from ..imaging.surface import BoolArray, FloatArray, _project
from ..mesh_io import load_usd_surface
from ..optical import OpticalBackend, build_optical_backend
from .base import (
    ContactObject,
    Handles,
    PadCameraRequest,
    ProxyHandle,
    SensorObservation,
    SoftBodyHandle,
    World,
    WorldBuilder,
)
from .gsmini import GSMINI_OPTICS, GsMiniOptics, TactileSensorVisual
from .ids import BodyId, CameraId
from .snapshot import Requires, TickSnapshot


@dataclass(frozen=True)
class NeoteOptics:
    """Neote-specific particle coating and force-field configuration."""

    force_grid: tuple[int, int] = (64, 48)
    pad_thickness_m: float = 0.004
    poisson: float = 0.45
    normal_force_ref_n: float = 0.015
    shear_force_ref_n: float = 0.004
    arrow_stride: int = 4
    particle_density: float = 0.09
    bulge_gain_px_per_mm: float = 3.5
    shear_gain_px: float = 1.6
    left_seed: int = 0
    right_seed: int = 1

    def __post_init__(self) -> None:
        w_ff, h_ff = self.force_grid
        if w_ff <= 0 or h_ff <= 0:
            raise ValueError(
                f"NeoteOptics.force_grid must be positive, got {self.force_grid!r}"
            )
        if self.pad_thickness_m <= 0.0:
            raise ValueError("NeoteOptics.pad_thickness_m must be positive")
        if self.poisson <= -1.0 or self.poisson >= 0.5:
            raise ValueError("NeoteOptics.poisson must lie in (-1.0, 0.5)")
        if self.normal_force_ref_n <= 0.0 or self.shear_force_ref_n <= 0.0:
            raise ValueError("NeoteOptics force reference values must be positive")
        if self.arrow_stride <= 0:
            raise ValueError("NeoteOptics.arrow_stride must be positive")
        if self.particle_density <= 0.0:
            raise ValueError("NeoteOptics.particle_density must be positive")

    def seed(self, side: str) -> int:
        return self.left_seed if side == "left" else self.right_seed


NEOTE_OPTICS = NeoteOptics()


@dataclass(frozen=True)
class NeoteObservation:
    """One Neote frame: only the streams this pad actually produced."""

    rgb: NDArray[np.uint8] | None = None
    marker_rgb: NDArray[np.uint8] | None = None
    depth: NDArray[np.float32] | None = None
    gel_particle: NDArray[np.uint8] | None = None
    force_field: NDArray[np.float32] | None = None
    force_field_img: NDArray[np.uint8] | None = None
    height_mm: NDArray[np.float64] | None = None

    def streams(self) -> Mapping[StreamKind, NDArray[Any]]:
        streams: dict[StreamKind, NDArray[Any]] = {}
        if self.rgb is not None:
            streams["rgb"] = self.rgb
        if self.marker_rgb is not None:
            streams["marker_rgb"] = self.marker_rgb
        if self.depth is not None:
            streams["depth"] = self.depth
        if self.gel_particle is not None:
            streams["gel_particle"] = self.gel_particle
        if self.force_field is not None:
            streams["force_field"] = self.force_field
        if self.force_field_img is not None:
            streams["force_field_img"] = self.force_field_img
        return streams

    def extras(self) -> Mapping[str, Any]:
        if self.height_mm is None:
            return {}
        return {"height_mm": self.height_mm}


def _hsv_to_rgb(
    h: NDArray[np.float64],
    s: NDArray[np.float64],
    v: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized HSV-to-RGB conversion with inputs and outputs in [0, 1]."""
    h6 = (h % 1.0) * 6.0
    sector = np.floor(h6).astype(np.int64) % 6
    frac = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * frac)
    t = v * (1.0 - s * (1.0 - frac))
    r = np.choose(sector, [v, q, p, p, t, v])
    g = np.choose(sector, [t, v, v, q, p, p])
    b = np.choose(sector, [p, p, t, v, v, q])
    return np.stack((r, g, b), axis=-1)


def _gaussian_blur_2d(
    arr: NDArray[np.float32], sigma: float
) -> NDArray[np.float32]:
    """Separable 2D Gaussian blur in pure NumPy with edge-clamp padding."""
    data = np.asarray(arr, dtype=np.float32)
    if sigma <= 0.0:
        return data.copy()
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / np.float32(sigma)) ** 2)
    kernel /= kernel.sum()
    height, width = data.shape
    padded_x = np.pad(data, ((0, 0), (radius, radius)), mode="edge")
    out_x = np.zeros_like(data, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out_x += weight * padded_x[:, idx : idx + width]
    padded_y = np.pad(out_x, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(data, dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += weight * padded_y[idx : idx + height, :]
    return out


def _reflect_coords(
    coord: NDArray[np.float32], size: int
) -> NDArray[np.float32]:
    """Reflect continuous pixel coordinates into ``[0, size - 1]``."""
    if size <= 1:
        return np.zeros_like(coord, dtype=np.float32)
    period = np.float32(2.0 * (size - 1))
    wrapped = np.mod(np.abs(coord), period)
    return np.where(wrapped > np.float32(size - 1), period - wrapped, wrapped)


def _bilinear_remap_reflect(
    arr: NDArray[np.float32],
    src_x: NDArray[np.float32],
    src_y: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Vectorized bilinear sampling of a 2D or 3D image with reflect border."""
    height, width = arr.shape[:2]
    x = _reflect_coords(src_x, width)
    y = _reflect_coords(src_y, height)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    if arr.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    top = arr[y0, x0] * (1.0 - fx) + arr[y0, x1] * fx
    bottom = arr[y1, x0] * (1.0 - fx) + arr[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


def _resize_float(
    arr: NDArray[np.floating[Any]], target_size: tuple[int, int]
) -> NDArray[np.float32]:
    """Bilinearly resize a 2D float image to ``(width, height)``."""
    target_w, target_h = target_size
    image = Image.fromarray(np.asarray(arr, dtype=np.float32), mode="F").resize(
        (target_w, target_h), Image.Resampling.BILINEAR
    )
    return np.asarray(image, dtype=np.float32)


def _build_speckle_coating(
    image_size: tuple[int, int],
    aperture_alpha: NDArray[np.floating[Any]],
    optics: NeoteOptics,
    side: str,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Synthesize deterministic red/orange + cyan-green pigment speckle coating."""
    width, height = image_size
    rng = np.random.default_rng(optics.seed(side))
    n_particles = max(1, round(width * height * optics.particle_density))
    xs = rng.uniform(0.0, float(width), size=n_particles)
    ys = rng.uniform(0.0, float(height), size=n_particles)
    scale = max(0.5, min(width, height) / 240.0)
    radii = rng.uniform(0.85, 1.85, size=n_particles) * scale
    is_warm = rng.random(n_particles) < 0.65

    warm_h = rng.uniform(0.0, 0.09, size=n_particles)
    warm_s = rng.uniform(0.68, 0.95, size=n_particles)
    warm_v = rng.uniform(0.68, 0.98, size=n_particles)
    cool_h = rng.uniform(0.38, 0.54, size=n_particles)
    cool_s = rng.uniform(0.55, 0.90, size=n_particles)
    cool_v = rng.uniform(0.55, 0.92, size=n_particles)

    hues = np.where(is_warm, warm_h, cool_h)
    sats = np.where(is_warm, warm_s, cool_s)
    vals = np.where(is_warm, warm_v, cool_v)
    colors = np.rint(_hsv_to_rgb(hues, sats, vals) * 255.0).clip(0, 255).astype(
        np.uint8
    )

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for x, y, r, color in zip(xs, ys, radii, colors, strict=True):
        draw.ellipse(
            (float(x - r), float(y - r), float(x + r), float(y + r)),
            fill=(int(color[0]), int(color[1]), int(color[2]), 255),
        )
    blurred = canvas.filter(ImageFilter.GaussianBlur(0.65))
    rgba = np.asarray(blurred, dtype=np.float32)
    raw_alpha = rgba[..., 3] / np.float32(255.0)
    safe_alpha = np.maximum(raw_alpha[..., None], np.float32(1e-4))
    coat = np.where(
        raw_alpha[..., None] > np.float32(1e-4),
        np.clip(rgba[..., :3] / safe_alpha, 0.0, 255.0),
        np.float32(0.0),
    ).astype(np.float32)
    alpha = (
        raw_alpha
        * np.float32(0.85)
        * np.asarray(aperture_alpha, dtype=np.float32)
    ).astype(np.float32)
    grain = rng.normal(0.0, 2.5, size=(height, width)).astype(np.float32)
    return coat, alpha, grain


def _precompute_grid_weights(
    rest_cam: FloatArray,
    uv_rest: FloatArray,
    triangles: NDArray[np.integer[Any]],
    aperture: BoolArray,
    image_size: tuple[int, int],
    force_grid: tuple[int, int],
) -> tuple[
    BoolArray,
    BoolArray,
    NDArray[np.int32],
    FloatArray,
    BoolArray,
]:
    """Precompute barycentric weights mapping contact-face vertices to grid."""
    width, height = image_size
    w_ff, h_ff = force_grid
    rest_depth = -rest_cam[:, 2]
    if len(rest_depth) == 0:
        raise ValueError("gelpad rest surface has no vertices")
    max_depth = float(rest_depth.max())
    front_mask = (max_depth - rest_depth) <= 5e-4
    front_indices = np.flatnonzero(front_mask)

    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    if len(tris) > 0:
        face_tris = tris[front_mask[tris].all(axis=1)]
    else:
        face_tris = np.empty((0, 3), dtype=np.int32)

    du = width / float(w_ff)
    dv = height / float(h_ff)
    u_grid = (np.arange(w_ff, dtype=np.float64) + 0.5) * du - 0.5
    v_grid = (np.arange(h_ff, dtype=np.float64) + 0.5) * dv - 0.5
    u_idx = np.clip(np.rint(u_grid).astype(np.int64), 0, width - 1)
    v_idx = np.clip(np.rint(v_grid).astype(np.int64), 0, height - 1)
    aperture_grid = aperture[v_idx[:, None], u_idx[None, :]]
    if not bool(aperture_grid.any()):
        resized = Image.fromarray(
            np.where(aperture, 255, 0).astype(np.uint8), mode="L"
        ).resize((w_ff, h_ff), Image.Resampling.BILINEAR)
        aperture_grid = np.asarray(resized, dtype=np.uint8) > 0

    grid_tri_verts = np.zeros((h_ff, w_ff, 3), dtype=np.int32)
    grid_bary = np.zeros((h_ff, w_ff, 3), dtype=np.float64)
    grid_valid = np.zeros((h_ff, w_ff), dtype=bool)

    for tri in face_tris:
        pts_uv = uv_rest[tri]
        if not np.isfinite(pts_uv).all():
            continue
        xs = pts_uv[:, 0]
        ys = pts_uv[:, 1]
        c_min = max(0, math.floor((float(xs.min()) + 0.5) / du - 0.5))
        c_max = min(w_ff - 1, math.ceil((float(xs.max()) + 0.5) / du - 0.5))
        r_min = max(0, math.floor((float(ys.min()) + 0.5) / dv - 0.5))
        r_max = min(h_ff - 1, math.ceil((float(ys.max()) + 0.5) / dv - 0.5))
        if c_min > c_max or r_min > r_max:
            continue
        denom = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (
            ys[0] - ys[2]
        )
        if abs(float(denom)) <= 1e-12:
            continue
        ug, vg = np.meshgrid(u_grid[c_min : c_max + 1], v_grid[r_min : r_max + 1])
        a = ((ys[1] - ys[2]) * (ug - xs[2]) + (xs[2] - xs[1]) * (vg - ys[2])) / denom
        b = ((ys[2] - ys[0]) * (ug - xs[2]) + (xs[0] - xs[2]) * (vg - ys[2])) / denom
        c_bary = 1.0 - a - b
        inside = (
            (a >= -1e-6)
            & (b >= -1e-6)
            & (c_bary >= -1e-6)
            & aperture_grid[r_min : r_max + 1, c_min : c_max + 1]
        )
        if not bool(inside.any()):
            continue
        weights = np.maximum(np.stack((a, b, c_bary), axis=-1), 0.0)
        w_sum = weights.sum(axis=-1, keepdims=True)
        weights = np.where(w_sum > 0.0, weights / np.maximum(w_sum, 1e-12), 0.0)
        region_verts = grid_tri_verts[r_min : r_max + 1, c_min : c_max + 1]
        region_bary = grid_bary[r_min : r_max + 1, c_min : c_max + 1]
        region_valid = grid_valid[r_min : r_max + 1, c_min : c_max + 1]
        region_verts[inside] = tri
        region_bary[inside] = weights[inside]
        region_valid[inside] = True

    fallback = aperture_grid & ~grid_valid
    if bool(fallback.any()):
        finite_front = front_indices[np.isfinite(uv_rest[front_indices]).all(axis=1)]
        if len(finite_front) == 0:
            finite_front = front_indices
        fb_rows, fb_cols = np.nonzero(fallback)
        fb_u = u_grid[fb_cols]
        fb_v = v_grid[fb_rows]
        front_uv = uv_rest[finite_front]
        dist2 = (fb_u[:, None] - front_uv[None, :, 0]) ** 2 + (
            fb_v[:, None] - front_uv[None, :, 1]
        ) ** 2
        nearest = finite_front[np.argmin(dist2, axis=1)]
        grid_tri_verts[fb_rows, fb_cols] = nearest[:, None]
        grid_bary[fb_rows, fb_cols, 0] = 1.0
        grid_bary[fb_rows, fb_cols, 1] = 0.0
        grid_bary[fb_rows, fb_cols, 2] = 0.0
        grid_valid[fb_rows, fb_cols] = True

    return front_mask, aperture_grid, grid_tri_verts, grid_bary, grid_valid


@dataclass
class NeoteSensor:
    """A Neote tactile pad: GsMini-compatible optics plus speckle and force streams."""

    binding: SensorBinding
    pad_key: str
    optical_backend: str
    taxim_device: str
    optics: NeoteOptics = NEOTE_OPTICS
    gsmini_optics: GsMiniOptics = GSMINI_OPTICS
    finger_body: str | None = None
    _handles: Handles | None = field(default=None, init=False, repr=False)

    pad_proxy: ClassVar[bool] = True
    supported_streams: ClassVar[frozenset[StreamKind]] = frozenset(
        {
            "rgb",
            "depth",
            "marker_rgb",
            "gel_particle",
            "force_field",
            "force_field_img",
        }
    )

    @property
    def name(self) -> str:
        return self.pad_key

    @property
    def outputs(self) -> frozenset[StreamKind]:
        return frozenset(self.binding.streams)

    def _records_depth(self) -> bool:
        return "depth" in self.binding.streams

    def _camera_prim_path(self) -> str:
        camera = self.binding.mount.camera_prim
        if camera is not None:
            return camera
        return f"{self.binding.body_prim_path}/Camera"

    def requires(self) -> Requires:
        handles = self._handles
        if handles is None:
            raise RuntimeError(f"sensor {self.pad_key!r} was not attached")
        if handles.camera is None:
            raise RuntimeError(f"sensor {self.pad_key!r} has no camera handle")
        bodies = {BodyId(self.binding.body_name)}
        if self.finger_body is not None:
            bodies.add(BodyId(self.finger_body))
        deformables = {handles.soft_body.id} | {
            obj.id for obj in handles.objects if obj.deformable
        }
        return Requires(
            bodies=frozenset(bodies),
            deformables=frozenset(deformables),
            cameras=frozenset({handles.camera}),
            objects=frozenset(obj.id for obj in handles.objects),
        )

    def attach(self, builder: WorldBuilder) -> Handles:
        """Create this pad's render gear and resolve the contact object set."""
        body = builder.body(self.binding.body_name)
        if body is None:
            raise RuntimeError(
                f"tactile pad body {self.binding.body_name!r} is not in the scene"
            )
        soft_body = builder.add_soft_body(self.pad_key)
        proxy = builder.add_visual_proxy(self.binding.gelpad_prim_path)
        camera = builder.add_pad_camera(
            self._camera_prim_path(),
            PadCameraRequest(
                side=self.pad_key,
                width=self.binding.sensor.width,
                height=self.binding.sensor.height,
            ),
        )
        builder.remove_pad_proxy(body)
        objects = builder.contact_objects()
        self._reject_sensor_geometry(objects)
        handles = Handles(
            body=body,
            soft_body=soft_body,
            camera=camera,
            proxy=proxy,
            objects=objects,
        )
        self._handles = handles
        return handles

    def _reject_sensor_geometry(self, objects: Sequence[ContactObject]) -> None:
        """Assert no declared contact object is owned by any sensor."""
        owned = (
            self.binding.body_prim_path,
            self.binding.case_prim_path,
            self.binding.gelpad_prim_path,
        )
        for obj in objects:
            for prim in owned:
                if obj.prim_path == prim or obj.prim_path.startswith(f"{prim}/"):
                    raise RuntimeError(
                        f"sensor {self.pad_key!r} resolved {obj.prim_path!r} as a "
                        f"contact object, but it is the sensor's own prim {prim!r}; "
                        "the gelpad/case is the sensor, never an object"
                    )

    def bind(self, world: World) -> BoundNeoteSensor:
        """Calibrate rest surface, optical backend, grid weights and speckle coat."""
        handles = self._handles
        if handles is None:
            raise RuntimeError(f"tactile pad {self.pad_key!r} was not attached")
        sensor = self.binding.sensor
        side = self.binding.pad_key
        rest_world, triangles = world.pad_surface(handles.soft_body.id)
        pad_frame = world.pad_frame(handles.soft_body.id)
        camera_pose = np.asarray(
            world.rest_camera_pose(handles.soft_body.id), dtype=np.float64
        ).reshape(4, 4)
        camera_intrinsics = np.asarray(
            world.camera_intrinsics(handles.soft_body.id), dtype=np.float64
        ).reshape(3, 3)
        camera_from_pad = np.linalg.inv(camera_pose) @ pad_frame
        pad_from_world = np.linalg.inv(pad_frame)
        rest_world_arr = np.asarray(rest_world, dtype=np.float64).reshape(-1, 3)
        rest_pad = rest_world_arr @ pad_from_world[:3, :3].T + pad_from_world[:3, 3]

        objects = []
        for obj in handles.objects:
            if obj.deformable:
                vertices, object_triangles = world.object_surface(obj.id)
            else:
                vertices, object_triangles = load_usd_surface(obj.usd_path)
            objects.append(
                ObjectSurface.from_mesh(
                    body=str(obj.id),
                    prim_path=obj.prim_path,
                    vertices=vertices,
                    triangles=object_triangles,
                    deformable=obj.deformable,
                )
            )

        image_size = (sensor.width, sensor.height)
        visual = TactileSensorVisual.bind(
            side=side,
            rest_vertices=rest_pad,
            camera_from_pad=camera_from_pad,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            objects=objects,
            marker_rows=sensor.marker_rows or 7,
            marker_cols=sensor.marker_cols or 9,
            optics=self.gsmini_optics,
        )
        calib_dir = (
            self.gsmini_optics.taxim_calib_dir()
            if self.optical_backend == "taxim"
            else None
        )
        backend = build_optical_backend(
            backend=self.optical_backend,
            visual=visual,
            calib_dir=calib_dir,
            device=self.taxim_device,
            height_gain=self.gsmini_optics.height_gain,
        )
        handles.proxy.update(rest_world, triangles)

        rest_cam_from_world = np.linalg.inv(camera_pose)
        rest_cam = (
            rest_world_arr @ rest_cam_from_world[:3, :3].T
            + rest_cam_from_world[:3, 3]
        )
        uv_rest, _ = _project(rest_world_arr, camera_pose, camera_intrinsics)
        (
            front_mask,
            aperture_grid,
            grid_tri_verts,
            grid_bary,
            grid_valid,
        ) = _precompute_grid_weights(
            rest_cam=rest_cam,
            uv_rest=uv_rest,
            triangles=triangles,
            aperture=visual.aperture,
            image_size=image_size,
            force_grid=self.optics.force_grid,
        )

        face_area_m2 = (
            4.0
            * float(self.gsmini_optics.face_half_x_m)
            * float(self.gsmini_optics.face_half_y_m)
        )
        cell_area_m2 = face_area_m2 / max(1, int(aperture_grid.sum()))
        mean_rest_depth = float(visual.rest_plane_depth[visual.aperture].mean())
        px_per_m_x = float(camera_intrinsics[0, 0]) / mean_rest_depth
        px_per_m_y = float(camera_intrinsics[1, 1]) / mean_rest_depth

        coat, alpha, grain = _build_speckle_coating(
            image_size=image_size,
            aperture_alpha=visual.aperture_alpha,
            optics=self.optics,
            side=side,
        )

        return BoundNeoteSensor(
            pad_key=self.pad_key,
            streams=frozenset(self.binding.streams),
            visual=visual,
            backend=backend,
            records_depth=self._records_depth(),
            proxy=handles.proxy,
            camera=handles.camera,
            finger_body=BodyId(self.finger_body or self.binding.body_name),
            soft_body=handles.soft_body,
            optics=self.optics,
            gsmini_optics=self.gsmini_optics,
            youngs_mpa=float(sensor.youngs_mpa),
            rest_cam=rest_cam,
            front_mask=front_mask,
            aperture_grid=aperture_grid,
            grid_tri_verts=grid_tri_verts,
            grid_bary=grid_bary,
            grid_valid=grid_valid,
            cell_area_m2=cell_area_m2,
            px_per_m_x=px_per_m_x,
            px_per_m_y=px_per_m_y,
            coat=coat,
            alpha=alpha,
            grain=grain,
        )


@dataclass(frozen=True)
class BoundNeoteSensor:
    """One calibrated Neote pad: poses and deformable surface in, streams out."""

    pad_key: str
    streams: frozenset[StreamKind]
    visual: TactileSensorVisual
    backend: OpticalBackend
    records_depth: bool
    proxy: ProxyHandle
    camera: CameraId | None
    finger_body: BodyId
    soft_body: SoftBodyHandle
    optics: NeoteOptics
    gsmini_optics: GsMiniOptics
    youngs_mpa: float
    rest_cam: FloatArray
    front_mask: BoolArray
    aperture_grid: BoolArray
    grid_tri_verts: NDArray[np.int32]
    grid_bary: FloatArray
    grid_valid: BoolArray
    cell_area_m2: float
    px_per_m_x: float
    px_per_m_y: float
    coat: NDArray[np.float32]
    alpha: NDArray[np.float32]
    grain: NDArray[np.float32]

    @property
    def camera_from_pad(self) -> NDArray[np.floating[Any]]:
        return self.visual.camera_from_pad

    def aperture_mask(self) -> NDArray[np.bool_]:
        return self.backend.aperture_mask()

    def sync(self, snap: TickSnapshot) -> None:
        """Stage this pad's constraint for the next exchange."""
        self.soft_body.stage(snap.pose(self.finger_body))

    def publish(self, snap: TickSnapshot) -> None:
        """Publish this tick's live surface into the display mesh."""
        deformable = snap.deformable(self.soft_body.id)
        self.proxy.update(deformable.vertices, deformable.triangles)

    def _compute_grid_displacement(
        self, snap: TickSnapshot, camera_pose: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Interpolate baseline-corrected UIPC vertex displacement onto force_grid."""
        live_world = np.asarray(
            snap.deformable(self.soft_body.id).vertices, dtype=np.float64
        ).reshape(-1, 3)
        if live_world.shape != self.rest_cam.shape:
            raise ValueError(
                f"soft body {self.pad_key!r} vertex count changed from "
                f"{len(self.rest_cam)} to {len(live_world)}"
            )
        live_cam_from_world = np.linalg.inv(camera_pose)
        live_cam = (
            live_world @ live_cam_from_world[:3, :3].T
            + live_cam_from_world[:3, 3]
        )
        disp_cam = live_cam - self.rest_cam
        non_front = ~self.front_mask
        if bool(non_front.any()):
            disp_cam = disp_cam - np.median(disp_cam[non_front], axis=0)

        du_m = disp_cam[:, 0]
        dv_m = -disp_cam[:, 1]
        dn_m = np.maximum(0.0, disp_cam[:, 2])
        disp_uvn = np.stack((du_m, dv_m, dn_m), axis=-1)
        tri_vals = disp_uvn[self.grid_tri_verts]
        interp = np.einsum("ijk,ijkl->ijl", self.grid_bary, tri_vals)
        interp[~self.grid_valid] = 0.0
        return interp[..., 0], interp[..., 1], np.maximum(0.0, interp[..., 2])

    def _compute_force_field(
        self,
        height_mm: FloatArray,
        du_grid_m: FloatArray,
        dv_grid_m: FloatArray,
        dn_grid_m: FloatArray,
    ) -> NDArray[np.float32]:
        """Compute 3D ``(H_ff, W_ff, 3)`` force field in Newtons."""
        w_ff, h_ff = self.optics.force_grid
        height_grid_m = _resize_float(height_mm * 1e-3, (w_ff, h_ff)).astype(
            np.float64
        )
        height_grid_m = np.where(
            self.aperture_grid, np.maximum(0.0, height_grid_m), 0.0
        )
        contact_mask = self.aperture_grid & (
            (height_grid_m > 1e-6) | (dn_grid_m > 2e-5)
        )
        if not bool(contact_mask.any()):
            return np.zeros((h_ff, w_ff, 3), dtype=np.float32)

        indent_m = np.where(
            contact_mask, np.maximum(height_grid_m, dn_grid_m), 0.0
        )
        e_pa = self.youngs_mpa * 1e6
        h0 = float(self.optics.pad_thickness_m)
        fz = (e_pa / h0) * self.cell_area_m2 * indent_m

        contact_weight_raw = np.clip(indent_m / 2e-4, 0.0, 1.0).astype(np.float32)
        contact_weight = _gaussian_blur_2d(contact_weight_raw, 1.0).astype(
            np.float64
        )
        contact_weight = np.where(self.aperture_grid, contact_weight, 0.0)
        g_pa = e_pa / (2.0 * (1.0 + float(self.optics.poisson)))
        fx = (g_pa / h0) * self.cell_area_m2 * du_grid_m * contact_weight
        fy = (g_pa / h0) * self.cell_area_m2 * dv_grid_m * contact_weight
        return np.stack((fx, fy, fz), axis=-1).astype(np.float32)

    def _render_force_field_img(
        self, force_field: NDArray[np.float32]
    ) -> NDArray[np.uint8]:
        """Render normal-force heatmap with coarse shear arrows."""
        width, height = self.visual.image_size
        w_ff, h_ff = self.optics.force_grid
        fz = force_field[..., 2].astype(np.float64)
        denom = max(float(self.optics.normal_force_ref_n), float(fz.max()))
        t = np.clip(fz / denom, 0.0, 1.0)
        r = t * t * 255.0
        g = (1.0 - t) * t * 255.0
        b = np.zeros_like(t)
        heatmap_u8 = (
            np.rint(np.stack((r, g, b), axis=-1)).clip(0, 255).astype(np.uint8)
        )
        canvas = Image.fromarray(heatmap_u8, mode="RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        draw = ImageDraw.Draw(canvas)

        fx = force_field[..., 0].astype(np.float64)
        fy = force_field[..., 1].astype(np.float64)
        mag_grid = np.hypot(fx, fy)
        shear_ref = max(float(self.optics.shear_force_ref_n), float(mag_grid.max()))
        stride = self.optics.arrow_stride
        step_px = stride * min(width / float(w_ff), height / float(h_ff))
        max_len = 0.9 * step_px
        line_width = max(1, round(min(width, height) / 240.0))
        cos_a = math.cos(0.49)
        sin_a = math.sin(0.49)

        start = stride // 2
        for row in range(start, h_ff, stride):
            y0 = (row + 0.5) * (height / float(h_ff)) - 0.5
            for col in range(start, w_ff, stride):
                mag = float(mag_grid[row, col])
                if mag <= 1e-6:
                    continue
                x0 = (col + 0.5) * (width / float(w_ff)) - 0.5
                ux = float(fx[row, col]) / mag
                uy = float(fy[row, col]) / mag
                arrow_len = min(max_len, max(3.0, (mag / shear_ref) * max_len))
                x1 = x0 + ux * arrow_len
                y1 = y0 + uy * arrow_len
                draw.line(
                    [(x0, y0), (x1, y1)], fill=(255, 255, 255), width=line_width
                )
                head_len = max(2.5, 0.35 * arrow_len)
                wx1 = x1 + head_len * (-ux * cos_a + uy * sin_a)
                wy1 = y1 + head_len * (-uy * cos_a - ux * sin_a)
                wx2 = x1 + head_len * (-ux * cos_a - uy * sin_a)
                wy2 = y1 + head_len * (-uy * cos_a + ux * sin_a)
                draw.line(
                    [(x1, y1), (wx1, wy1)], fill=(255, 255, 255), width=line_width
                )
                draw.line(
                    [(x1, y1), (wx2, wy2)], fill=(255, 255, 255), width=line_width
                )

        return np.asarray(canvas, dtype=np.uint8)

    def _render_gel_particle(
        self,
        tactile_rgb: NDArray[np.uint8],
        height_mm: FloatArray,
        du_grid_m: FloatArray,
        dv_grid_m: FloatArray,
    ) -> NDArray[np.uint8]:
        """Render translucent warm gel base with advected speckle coating."""
        width, height = self.visual.image_size
        blurred_rgb = np.asarray(
            Image.fromarray(tactile_rgb, mode="RGB").filter(
                ImageFilter.GaussianBlur(1.5)
            ),
            dtype=np.float32,
        )
        lum = (
            np.float32(0.299) * blurred_rgb[..., 0]
            + np.float32(0.587) * blurred_rgb[..., 1]
            + np.float32(0.114) * blurred_rgb[..., 2]
        )
        g0 = np.clip(
            np.float32(158.0)
            + (lum - np.float32(lum.mean())) * np.float32(0.65),
            np.float32(112.0),
            np.float32(205.0),
        )
        tint = np.array([1.06, 0.99, 0.94], dtype=np.float32)
        gel = g0[..., None] * tint + self.grain[..., None]

        du_px_full = _resize_float(
            du_grid_m * self.px_per_m_x * self.optics.shear_gain_px,
            (width, height),
        )
        dv_px_full = _resize_float(
            dv_grid_m * self.px_per_m_y * self.optics.shear_gain_px,
            (width, height),
        )
        du_px_full = _gaussian_blur_2d(du_px_full, 2.0)
        dv_px_full = _gaussian_blur_2d(dv_px_full, 2.0)

        h_blur = _gaussian_blur_2d(height_mm.astype(np.float32), 3.0)
        dh_dv, dh_du = np.gradient(h_blur)
        bulge_gain = np.float32(self.optics.bulge_gain_px_per_mm)
        aperture_mask = self.visual.aperture.astype(np.float32)
        flow_u = (du_px_full - dh_du * bulge_gain) * aperture_mask
        flow_v = (dv_px_full - dh_dv * bulge_gain) * aperture_mask

        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        src_x = xs - flow_u
        src_y = ys - flow_v
        speckle = _bilinear_remap_reflect(self.coat, src_x, src_y)
        advected_alpha = _bilinear_remap_reflect(self.alpha, src_x, src_y)

        contact_ramp_mm = max(float(self.gsmini_optics.contact_ramp_m) * 1e3, 1e-6)
        shade = np.clip(
            height_mm.astype(np.float32) / np.float32(contact_ramp_mm), 0.0, 1.0
        ) * self.visual.aperture_alpha.astype(np.float32)
        blended = (
            gel * (np.float32(1.0) - advected_alpha[..., None])
            + speckle * advected_alpha[..., None]
        )
        blended *= (np.float32(1.0) - np.float32(0.08) * shade)[..., None]
        return np.rint(blended).clip(0.0, 255.0).astype(np.uint8)

    def observe(self, snap: TickSnapshot) -> SensorObservation:
        """Observe requested tactile, optical, particle and force-field streams."""
        if self.camera is None:
            raise RuntimeError(
                f"tactile pad {self.pad_key!r} has no camera handle"
            )
        camera_pose = snap.camera(self.camera).matrix
        poses = {
            obj.body: snap.pose(BodyId(obj.body)).matrix
            for obj in self.visual.objects
        }
        live_vertices = {
            obj.body: snap.deformable(BodyId(obj.body)).vertices
            for obj in self.visual.objects
            if obj.deformable
        }
        depth = self.visual.object_depth(
            poses,
            camera_pose,
            live_vertices=live_vertices or None,
        )
        height_mm = self.visual.height_map_mm(depth)

        need_optical = bool(
            self.streams & {"rgb", "marker_rgb", "gel_particle"}
        )
        need_deform = bool(
            self.streams & {"gel_particle", "force_field", "force_field_img"}
        )
        need_force = bool(self.streams & {"force_field", "force_field_img"})

        expected = (self.backend.image_size[1], self.backend.image_size[0], 3)
        rgb_out: NDArray[np.uint8] | None = None
        marker_out: NDArray[np.uint8] | None = None
        depth_out: NDArray[np.float32] | None = None
        gel_particle_out: NDArray[np.uint8] | None = None
        force_field_out: NDArray[np.float32] | None = None
        force_field_img_out: NDArray[np.uint8] | None = None

        frame = self.backend.render(height_mm=height_mm) if need_optical else None
        if frame is not None:
            if "rgb" in self.streams:
                if frame.tactile_rgb.shape != expected:
                    raise RuntimeError(
                        f"optical sensor {self.pad_key!r} returned "
                        f"{frame.tactile_rgb.shape}, expected {expected}"
                    )
                rgb_out = frame.tactile_rgb
            if "marker_rgb" in self.streams:
                if frame.marker_rgb.shape != expected:
                    raise RuntimeError(
                        f"marker sensor {self.pad_key!r} returned "
                        f"{frame.marker_rgb.shape}, expected {expected}"
                    )
                marker_out = frame.marker_rgb

        if self.records_depth:
            visible = self.visual.aperture & np.isfinite(depth)
            depth_out = np.where(visible, depth, 0.0).astype(np.float32)

        if need_deform:
            du_grid_m, dv_grid_m, dn_grid_m = self._compute_grid_displacement(
                snap, camera_pose
            )
            if need_force:
                computed_ff = self._compute_force_field(
                    height_mm, du_grid_m, dv_grid_m, dn_grid_m
                )
                if "force_field" in self.streams:
                    force_field_out = computed_ff
                if "force_field_img" in self.streams:
                    force_field_img_out = self._render_force_field_img(
                        computed_ff
                    )
            if "gel_particle" in self.streams:
                assert frame is not None
                gel_particle_out = self._render_gel_particle(
                    frame.tactile_rgb, height_mm, du_grid_m, dv_grid_m
                )

        return NeoteObservation(
            rgb=rgb_out,
            marker_rgb=marker_out,
            depth=depth_out,
            gel_particle=gel_particle_out,
            force_field=force_field_out,
            force_field_img=force_field_img_out,
            height_mm=height_mm,
        )

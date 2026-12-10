"""XenseWS tactile sensor: geometry, appearance policy, and visual pass.

Each declared contact object's triangle mesh is z-buffered through the pad
camera; the pad's flat gel contact face is a geometric plane in pad
coordinates; and ``height = clip(rest_plane - object_depth, 0, +inf)`` drives
both the optical shading (real Xense blur background or procedural fallback)
and the 11x20 marker lattice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from openvitac_spec.sensor import SensorBinding, StreamKind

from ..assets import assets_root
from ..imaging.height import (
    height_field,
    normals_from_height,
    plane_depth,
    plane_points,
    sample_bilinear,
)
from ..imaging.markers import _marker_image, marker_pixels_at
from ..imaging.objects import ObjectSurface, object_depth
from ..imaging.surface import BoolArray, FloatArray, _project
from ..imaging.types import TactileSensorImages
from ..mesh_io import load_usd_surface
from ..optical import OpticalBackend, build_optical_backend, resolve_taxim_calib_dir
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
from .gsmini import _lattice_pixels
from .ids import BodyId, CameraId
from .snapshot import Requires, TickSnapshot


@dataclass(frozen=True)
class XenseOptics:
    """XenseWS-specific geometry and appearance configuration."""

    # Rest plane and pad face extents (29.366 x 17.476 x 2.082 mm beveled pad;
    # flat contact patch 28.13 x 16.27 mm at z = +0.002 m).
    plane_height_m: float = 0.002
    plane_offset_m: float = 0.0
    face_half_x_m: float = 0.014065
    face_half_y_m: float = 0.0081335
    height_gain: float = 1.0
    aperture_inset_px: int = 0
    marker_gain: float = 1.0

    # Marker layout, authored in the 400x700 Xense sensor frame.
    marker_reference_width_px: float = 400.0
    marker_reference_height_px: float = 700.0
    marker_target_width_px: float = 360.0
    marker_target_height_px: float = 650.0
    marker_min_radius_px: float = 2.0
    marker_radius_px: float = 5.0
    marker_radius_reference_px: float = 400.0
    marker_roi_margin_px: int = 2

    # Aperture and shading policy.
    aperture_blur_sigma: float = 2.0
    shade_blur_sigma: float = 2.0
    contact_ramp_m: float = 0.0008
    contact_gain: float = 0.50
    normal_gain: float = 0.08

    # Procedural background fallback (used when real_{side}_blur_bg.png is absent).
    background_gain: float = 1.0
    blue_rgb: tuple[float, float, float] = (96.0, 118.0, 171.0)
    accent_rgb: tuple[float, float, float] = (102.0, 123.0, 172.0)
    mix_u: float = 0.62
    mix_v: float = 0.38
    vignette_gain: float = 0.12
    vignette_scale: float = 4.0
    noise_sigma: float = 1.7
    left_seed: int = 0
    right_seed: int = 1
    use_real_background: bool = True
    background_dir: Path | None = None

    def plane_height(self) -> float:
        """Contact-face plane height in pad coordinates, metres."""
        return self.plane_height_m + self.plane_offset_m

    def marker_radius(self, image_size: tuple[int, int]) -> float:
        width, height = image_size
        return max(
            self.marker_min_radius_px,
            self.marker_radius_px
            * min(width, height)
            / self.marker_radius_reference_px,
        )

    def marker_target(
        self, image_size: tuple[int, int], radius: float
    ) -> tuple[float, float]:
        """Printed-dot extent on this image, the two dot radii removed."""
        width, height = image_size
        return (
            self.marker_target_width_px * width / self.marker_reference_width_px
            - 2.0 * radius,
            self.marker_target_height_px * height / self.marker_reference_height_px
            - 2.0 * radius,
        )

    def face_corners_pad(
        self, center_xy: tuple[float, float] = (0.0, 0.0)
    ) -> FloatArray:
        """Counter-clockwise contact-face rectangle in pad coordinates."""
        cx, cy = center_xy
        hx, hy, z = self.face_half_x_m, self.face_half_y_m, self.plane_height()
        return np.array(
            [
                [cx - hx, cy - hy, z],
                [cx + hx, cy - hy, z],
                [cx + hx, cy + hy, z],
                [cx - hx, cy + hy, z],
            ],
            dtype=np.float64,
        )

    def background_seed(self, side: str) -> int:
        return self.left_seed if side == "left" else self.right_seed

    def taxim_calib_dir(self) -> Path | None:
        """Resolve the Taxim calibration directory, or ``None`` if absent."""
        return resolve_taxim_calib_dir()

    def background_path(self, side: str) -> Path | None:
        """Locate ``real_{side}_blur_bg.png`` if present."""
        filename = f"real_{side}_blur_bg.png"
        if self.background_dir is not None:
            candidate = self.background_dir / filename
            return candidate if candidate.is_file() else None
        try:
            candidate = assets_root() / "tactile" / "xense" / filename
        except FileNotFoundError:
            return None
        return candidate if candidate.is_file() else None

    def load_background(
        self, image_size: tuple[int, int], side: str
    ) -> NDArray[np.uint8]:
        """Load real Xense blur background if present, else fall back to procedural."""
        if self.use_real_background:
            path = self.background_path(side)
            if path is not None:
                image = Image.open(path).convert("RGB")
                if image.size != image_size:
                    image = image.resize(image_size, Image.Resampling.BILINEAR)
                arr = np.asarray(image, dtype=np.float64) * self.background_gain
                return np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return self.background(image_size, side)

    def aperture(
        self,
        corners_px: NDArray[np.floating[Any]],
        image_size: tuple[int, int],
    ) -> tuple[BoolArray, FloatArray]:
        """The projected contact-face rectangle, plus feathered alpha."""
        width, height = image_size
        canvas = Image.new("L", (width, height), 0)
        ImageDraw.Draw(canvas).polygon(
            [(float(u), float(v)) for u, v in np.asarray(corners_px)], fill=255
        )
        aperture = np.asarray(canvas, dtype=np.uint8) > 0
        if not bool(aperture.any()):
            raise RuntimeError("pad face rectangle projects outside the image")
        if self.aperture_inset_px > 0:
            size = 2 * self.aperture_inset_px + 1
            eroded = Image.fromarray(
                np.where(aperture, 255, 0).astype(np.uint8)
            ).filter(ImageFilter.MinFilter(size))
            aperture = np.asarray(eroded, dtype=np.uint8) > 0
        alpha = np.asarray(
            Image.fromarray(np.where(aperture, 255, 0).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(self.aperture_blur_sigma)
            ),
            dtype=np.float64,
        ) / 255.0
        return aperture, alpha

    def background(
        self, image_size: tuple[int, int], side: str
    ) -> NDArray[np.uint8]:
        """Procedural gel background; the seed is fixed per pad side."""
        width, height = image_size
        ys, xs = np.mgrid[0:height, 0:width]
        u = xs.astype(np.float64) / max(1, width - 1)
        v = ys.astype(np.float64) / max(1, height - 1)
        primary = np.array(self.blue_rgb)
        secondary = np.array(self.accent_rgb)
        mix = np.clip(self.mix_u * u + self.mix_v * v, 0.0, 1.0)[..., None]
        base = primary * (1.0 - mix) + secondary * mix
        radius = (u - 0.5) ** 2 + (v - 0.5) ** 2
        vignette = 1.0 - self.vignette_gain * np.clip(
            radius * self.vignette_scale, 0.0, 1.0
        )
        base *= vignette[..., None]
        base *= self.background_gain
        rng = np.random.default_rng(self.background_seed(side))
        noise = rng.normal(0.0, self.noise_sigma, size=(height, width, 1))
        return np.clip(base + noise, 0.0, 255.0).astype(np.uint8)

    def surface_shading(
        self,
        height_mm: FloatArray,
        rest_plane_depth: FloatArray,
        aperture: BoolArray,
        aperture_alpha: FloatArray,
        intrinsics: NDArray[np.floating[Any]],
    ) -> FloatArray:
        """Contact and tilt shading derived only from the height field."""
        height, width = height_mm.shape
        shade = np.ones((height, width), dtype=np.float64)
        if not bool(aperture.any()):
            return shade
        contact = np.clip(
            np.asarray(height_mm, dtype=np.float64) / (self.contact_ramp_m * 1e3),
            0.0,
            1.0,
        )
        normals = normals_from_height(
            np.asarray(height_mm, dtype=np.float64) * 1e-3,
            rest_plane_depth,
            intrinsics,
        )
        tilt = np.clip(1.0 - normals[..., 2], 0.0, 1.0)
        shade[aperture] = 1.0 - aperture_alpha[aperture] * (
            self.contact_gain * contact[aperture]
            + self.normal_gain * tilt[aperture]
        )
        return shade


XENSE_OPTICS = XenseOptics()


@dataclass(frozen=True)
class XenseVisual:
    """One Xense pad's geometry and appearance: object meshes in, sensor images out."""

    side: str
    image_width: int
    image_height: int
    intrinsics: FloatArray
    camera_from_pad: FloatArray
    camera_offset: FloatArray
    objects: tuple[ObjectSurface, ...]
    background: NDArray[np.uint8]
    aperture: BoolArray
    aperture_alpha: FloatArray
    rest_plane_normal: FloatArray
    rest_plane_offset: float
    rest_plane_depth: FloatArray
    marker_pixels: FloatArray
    marker_rest_points: FloatArray
    marker_radius: float
    marker_rows: int
    marker_cols: int
    optics: XenseOptics

    @classmethod
    def bind(
        cls,
        *,
        side: str,
        rest_vertices: NDArray[np.floating[Any]],
        camera_from_pad: NDArray[np.floating[Any]],
        camera_intrinsics: NDArray[np.floating[Any]],
        image_size: tuple[int, int] = (400, 700),
        objects: Sequence[ObjectSurface] = (),
        marker_rows: int = 20,
        marker_cols: int = 11,
        optics: XenseOptics = XENSE_OPTICS,
    ) -> XenseVisual:
        """Calibrate camera_from_pad, rest plane, aperture, and marker lattice."""
        width, height = image_size
        if width <= 0 or height <= 0:
            raise ValueError("sensor image size must be positive")
        K = np.asarray(camera_intrinsics, dtype=np.float64).reshape(3, 3)
        C_raw = np.asarray(camera_from_pad, dtype=np.float64).reshape(4, 4)

        rest_arr = np.asarray(rest_vertices, dtype=np.float64).reshape(-1, 3)
        if len(rest_arr) > 0:
            if not np.isfinite(rest_arr).all():
                raise ValueError("pad rest_vertices contain non-finite coordinates")
            center_xy = (
                float(0.5 * (rest_arr[:, 0].min() + rest_arr[:, 0].max())),
                float(0.5 * (rest_arr[:, 1].min() + rest_arr[:, 1].max())),
            )
        else:
            center_xy = (0.0, 0.0)

        C_cal, camera_offset = _calibrate_camera_from_pad(
            C_raw, center_xy=center_xy, plane_height=optics.plane_height()
        )
        normal, offset = _rest_plane(optics, C_cal, center_xy=center_xy)
        corners_camera = _face_corners_camera(optics, C_cal, center_xy=center_xy)
        corners_px, _depth = _project(corners_camera, np.eye(4, dtype=np.float64), K)
        aperture, aperture_alpha = optics.aperture(corners_px, image_size)
        rest_plane_depth = plane_depth(normal, offset, K, image_size)
        radius = optics.marker_radius(image_size)
        marker_px = _lattice_pixels(
            aperture,
            optics.marker_target(image_size, radius),
            optics.marker_roi_margin_px,
            marker_rows,
            marker_cols,
        )
        marker_camera = plane_points(marker_px, normal, offset, K)
        return cls(
            side=side,
            image_width=width,
            image_height=height,
            intrinsics=K,
            camera_from_pad=C_cal,
            camera_offset=camera_offset,
            objects=tuple(objects),
            background=optics.load_background(image_size, side),
            aperture=aperture,
            aperture_alpha=aperture_alpha,
            rest_plane_normal=normal,
            rest_plane_offset=offset,
            rest_plane_depth=rest_plane_depth,
            marker_pixels=marker_px,
            marker_rest_points=marker_camera,
            marker_radius=radius,
            marker_rows=marker_rows,
            marker_cols=marker_cols,
            optics=optics,
        )

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.image_width, self.image_height)

    def aperture_mask(self) -> BoolArray:
        """Fixed rest aperture, eroded at bind; never follows live contact."""
        return self.aperture

    def object_depth(
        self,
        poses: Mapping[str, NDArray[np.floating[Any]]],
        camera_pose: NDArray[np.floating[Any]],
        *,
        live_vertices: Mapping[str, NDArray[np.floating[Any]]] | None = None,
    ) -> FloatArray:
        """Nearest declared-object depth through this pad's camera, metres."""
        return object_depth(
            self.objects,
            poses,
            np.asarray(camera_pose, dtype=np.float64).reshape(4, 4),
            self.intrinsics,
            self.image_size,
            max_depth=float(self.rest_plane_depth[self.aperture].max()),
            live_vertices=live_vertices,
        )

    def height_map_mm(self, depth: FloatArray) -> FloatArray:
        """Contact height in millimetres from an object depth image."""
        height_m = height_field(self.rest_plane_depth, depth, self.aperture)
        return height_m * 1e3

    def marker_positions(self, height_map_mm: FloatArray) -> FloatArray:
        """Printed-dot pixel positions after the height field moves them."""
        lift = (
            sample_bilinear(
                height_map_mm,
                self.marker_pixels[:, 0],
                self.marker_pixels[:, 1],
            )
            * 1e-3
            * self.optics.marker_gain
        )
        pixels, _visible = marker_pixels_at(
            self.marker_rest_points, lift, self.intrinsics
        )
        return pixels

    def marker_mask(self, height_map_mm: FloatArray) -> NDArray[np.uint8]:
        """Black printed-dot keep-mask, displaced by the height field."""
        return _marker_image(
            self.marker_positions(height_map_mm),
            self.image_size,
            radius=self.marker_radius,
        )

    def render(self, height_map_mm: FloatArray) -> TactileSensorImages:
        """Render one tactile/marker frame from the height field alone."""
        shade = self.optics.surface_shading(
            height_map_mm,
            self.rest_plane_depth,
            self.aperture,
            self.aperture_alpha,
            self.intrinsics,
        )
        shade_image = Image.fromarray(
            np.clip(shade * 255.0, 0.0, 255.0).astype(np.uint8)
        )
        blurred = shade_image.filter(
            ImageFilter.GaussianBlur(self.optics.shade_blur_sigma)
        )
        shade = np.asarray(blurred, dtype=np.float64) / 255.0
        tactile = np.clip(
            self.background.astype(np.float64) * shade[..., None],
            0.0,
            255.0,
        ).astype(np.uint8)
        marker = self.marker_mask(height_map_mm)
        marker_rgb = (
            tactile.astype(np.uint16) * marker.astype(np.uint16)[..., None] // 255
        ).astype(np.uint8)
        return TactileSensorImages(
            tactile_rgb=tactile,
            marker_rgb=marker_rgb,
            aperture_mask=self.aperture,
        )


def _calibrate_camera_from_pad(
    camera_from_pad: NDArray[np.floating[Any]],
    *,
    center_xy: tuple[float, float],
    plane_height: float,
) -> tuple[FloatArray, FloatArray]:
    """Center an authored camera's optical axis on the flat pad face."""
    C_raw = np.asarray(camera_from_pad, dtype=np.float64).reshape(4, 4)
    pad_center = np.array(
        [center_xy[0], center_xy[1], plane_height], dtype=np.float64
    )
    cam_center = C_raw[:3, :3] @ pad_center + C_raw[:3, 3]
    shift = np.eye(4, dtype=np.float64)
    shift[0, 3] = -cam_center[0]
    shift[1, 3] = -cam_center[1]
    C_cal = shift @ C_raw
    camera_offset = np.eye(4, dtype=np.float64)
    camera_offset[0, 3] = cam_center[0]
    camera_offset[1, 3] = cam_center[1]
    return C_cal, camera_offset


def _face_corners_camera(
    optics: XenseOptics,
    camera_from_pad: NDArray[np.floating[Any]],
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> FloatArray:
    """Contact-face rectangle corners in camera coordinates."""
    C = np.asarray(camera_from_pad, dtype=np.float64).reshape(4, 4)
    corners = optics.face_corners_pad(center_xy=center_xy)
    return corners @ C[:3, :3].T + C[:3, 3]


def _rest_plane(
    optics: XenseOptics,
    camera_from_pad: NDArray[np.floating[Any]],
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[FloatArray, float]:
    """The gel contact-face plane in camera coordinates."""
    C = np.asarray(camera_from_pad, dtype=np.float64).reshape(4, 4)
    height = optics.plane_height()
    point = C @ np.array(
        [center_xy[0], center_xy[1], height, 1.0], dtype=np.float64
    )
    normal = C[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        raise ValueError("camera-to-pad calibration has a degenerate rotation")
    normal /= norm
    if float(normal @ point[:3]) > 0.0:
        normal = -normal
    offset = float(normal @ point[:3])
    if offset >= 0.0:
        raise ValueError(
            "pad rest plane lies behind the pad camera; check that pad +z "
            "points from the gel back to the contact face"
        )
    return normal, offset


@dataclass(frozen=True)
class XenseObservation:
    """One XenseWS frame: only the streams this pad actually produced."""

    rgb: NDArray[np.uint8] | None = None
    marker_rgb: NDArray[np.uint8] | None = None
    depth: NDArray[np.float32] | None = None
    height_mm: NDArray[np.float64] | None = None
    camera_pose: NDArray[np.float64] | None = None

    def streams(self) -> Mapping[StreamKind, NDArray[Any]]:
        streams: dict[StreamKind, NDArray[Any]] = {}
        if self.rgb is not None:
            streams["rgb"] = self.rgb
        if self.marker_rgb is not None:
            streams["marker_rgb"] = self.marker_rgb
        if self.depth is not None:
            streams["depth"] = self.depth
        return streams

    def extras(self) -> Mapping[str, Any]:
        extras: dict[str, Any] = {}
        if self.height_mm is not None:
            extras["height_mm"] = self.height_mm
        if self.camera_pose is not None:
            extras["camera_pose"] = self.camera_pose
        return extras


@dataclass
class XenseSensor:
    """A XenseWS pad: owns its camera, soft body, and object set."""

    binding: SensorBinding
    pad_key: str
    optical_backend: str
    taxim_device: str
    optics: XenseOptics = XENSE_OPTICS
    finger_body: str | None = None
    _handles: Handles | None = field(default=None, init=False, repr=False)

    pad_proxy: ClassVar[bool] = True
    supported_streams: ClassVar[frozenset[StreamKind]] = frozenset(
        {"rgb", "depth", "marker_rgb"}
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
        return f"{self.binding.gelpad_prim_path}/Camera"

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

    def bind(self, world: World) -> BoundXenseSensor:
        """Calibrate the rest surface, plane, objects, optics, and markers."""
        handles = self._handles
        if handles is None:
            raise RuntimeError(f"tactile pad {self.pad_key!r} was not attached")
        sensor = self.binding.sensor
        side = self.binding.pad_key
        rest_world, triangles = world.pad_surface(handles.soft_body.id)
        pad_frame = world.pad_frame(handles.soft_body.id)
        camera_pose = world.rest_camera_pose(handles.soft_body.id)
        camera_intrinsics = world.camera_intrinsics(handles.soft_body.id)
        camera_from_pad = np.linalg.inv(camera_pose) @ pad_frame
        pad_from_world = np.linalg.inv(pad_frame)
        rest_pad = (
            np.asarray(rest_world, dtype=np.float64) @ pad_from_world[:3, :3].T
            + pad_from_world[:3, 3]
        )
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
        visual = XenseVisual.bind(
            side=side,
            rest_vertices=rest_pad,
            camera_from_pad=camera_from_pad,
            camera_intrinsics=camera_intrinsics,
            image_size=(sensor.width, sensor.height),
            objects=objects,
            marker_rows=sensor.marker_rows or 20,
            marker_cols=sensor.marker_cols or 11,
            optics=self.optics,
        )
        calib_dir = (
            resolve_taxim_calib_dir()
            if self.optical_backend == "taxim"
            else None
        )
        backend = build_optical_backend(
            backend=self.optical_backend,
            visual=visual,
            calib_dir=calib_dir,
            device=self.taxim_device,
            height_gain=self.optics.height_gain,
            rest_background_rgb=visual.background,
        )
        handles.proxy.update(rest_world, triangles)
        return BoundXenseSensor(
            pad_key=self.pad_key,
            streams=frozenset(self.binding.streams),
            visual=visual,
            backend=backend,
            records_depth=self._records_depth(),
            proxy=handles.proxy,
            camera=handles.camera,
            finger_body=BodyId(self.finger_body or self.binding.body_name),
            soft_body=handles.soft_body,
        )


@dataclass(frozen=True)
class BoundXenseSensor:
    """One calibrated Xense pad: object poses in, sensor streams out."""

    pad_key: str
    streams: frozenset[StreamKind]
    visual: XenseVisual
    backend: OpticalBackend
    records_depth: bool
    proxy: ProxyHandle
    camera: CameraId | None
    finger_body: BodyId
    soft_body: SoftBodyHandle

    @property
    def camera_from_pad(self) -> NDArray[np.floating[Any]]:
        return self.visual.camera_from_pad

    def aperture_mask(self) -> NDArray[np.bool_]:
        return self.backend.aperture_mask()

    def sync(self, snap: TickSnapshot) -> None:
        """Stage this pad's constraint for the next exchange."""
        self.soft_body.stage(snap.pose(self.finger_body))

    def publish(self, snap: TickSnapshot) -> None:
        """Forward live surface updates if a non-null proxy is attached."""
        if self.soft_body.id in snap.deformables:
            deformable = snap.deformable(self.soft_body.id)
            self.proxy.update(deformable.vertices, deformable.triangles)

    def observe(self, snap: TickSnapshot) -> SensorObservation:
        """Image this tick's declared objects through this tick's camera."""
        if self.camera is None:
            raise RuntimeError(
                f"tactile pad {self.pad_key!r} has no camera handle"
            )
        camera_pose = snap.camera(self.camera).matrix @ self.visual.camera_offset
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
        frame = self.backend.render(height_mm=height_mm)
        expected = (self.backend.image_size[1], self.backend.image_size[0], 3)
        rgb_out: NDArray[np.uint8] | None = None
        marker_out: NDArray[np.uint8] | None = None
        depth_out: NDArray[np.float32] | None = None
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
        return XenseObservation(
            rgb=rgb_out,
            marker_rgb=marker_out,
            depth=depth_out,
            height_mm=height_mm,
            camera_pose=camera_pose,
        )

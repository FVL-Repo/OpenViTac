"""XenseWS tactile sensor: geometry, appearance policy, and visual pass."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..assets import assets_root
from ..imaging.objects import ObjectSurface
from .optical_pad import (
    BoundOpticalPadSensor,
    OpticalPadObservation,
    OpticalPadOptics,
    OpticalPadSensor,
    OpticalPadVisual,
)

__all__ = [
    "XENSE_OPTICS",
    "BoundXenseSensor",
    "XenseObservation",
    "XenseOptics",
    "XenseSensor",
    "XenseVisual",
]


@dataclass(frozen=True)
class XenseOptics(OpticalPadOptics):
    """XenseWS-specific geometry and appearance configuration."""

    plane_height_m: float = 0.002
    face_half_x_m: float = 0.014065
    face_half_y_m: float = 0.0081335
    marker_reference_width_px: float = 400.0
    marker_reference_height_px: float = 700.0
    marker_target_width_px: float = 360.0
    marker_target_height_px: float = 650.0
    marker_radius_px: float = 5.0
    marker_radius_reference_px: float = 400.0
    primary_rgb: tuple[float, float, float] = (96.0, 118.0, 171.0)
    secondary_rgb: tuple[float, float, float] = (102.0, 123.0, 172.0)
    use_real_background: bool = True
    background_dir: Path | None = None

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


XENSE_OPTICS = XenseOptics()


@dataclass(frozen=True)
class XenseVisual(OpticalPadVisual):
    """XenseWS visual pass: centers camera on beveled pad contact face."""

    center_to_vertices: ClassVar[bool] = True
    validate_face: ClassVar[bool] = False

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
        return cls._bind_pad(
            side=side,
            rest_vertices=rest_vertices,
            camera_from_pad=camera_from_pad,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            objects=objects,
            marker_rows=marker_rows,
            marker_cols=marker_cols,
            optics=optics,
        )


XenseObservation = OpticalPadObservation
BoundXenseSensor = BoundOpticalPadSensor


@dataclass
class XenseSensor(OpticalPadSensor):
    """XenseWS pad adapter."""

    optics: OpticalPadOptics = XENSE_OPTICS

    camera_on_gelpad: ClassVar[bool] = True
    pass_rest_background: ClassVar[bool] = True
    record_camera_pose: ClassVar[bool] = True
    default_marker_rows: ClassVar[int] = 20
    default_marker_cols: ClassVar[int] = 11

    def _build_visual(
        self,
        *,
        side: str,
        rest_vertices: NDArray[np.floating[Any]],
        camera_from_pad: NDArray[np.floating[Any]],
        camera_intrinsics: NDArray[np.floating[Any]],
        image_size: tuple[int, int],
        objects: Sequence[ObjectSurface],
        marker_rows: int,
        marker_cols: int,
    ) -> XenseVisual:
        return XenseVisual._bind_pad(
            side=side,
            rest_vertices=rest_vertices,
            camera_from_pad=camera_from_pad,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            objects=objects,
            marker_rows=marker_rows,
            marker_cols=marker_cols,
            optics=self.optics,
        )

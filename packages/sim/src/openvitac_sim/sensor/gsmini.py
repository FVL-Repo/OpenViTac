"""GsMini tactile sensor: geometry, appearance policy, and visual pass."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..imaging.objects import ObjectSurface
from .optical_pad import (
    BoundOpticalPadSensor,
    OpticalPadObservation,
    OpticalPadOptics,
    OpticalPadSensor,
    OpticalPadVisual,
    _lattice_pixels,
)

__all__ = [
    "GSMINI_OPTICS",
    "BoundGsMiniSensor",
    "GsMiniObservation",
    "GsMiniOptics",
    "GsMiniSensor",
    "TactileSensorVisual",
    "_lattice_pixels",
]


@dataclass(frozen=True)
class GsMiniOptics(OpticalPadOptics):
    """GsMini-specific geometry and appearance configuration."""

    plane_height_m: float = 0.004
    face_half_x_m: float = 0.012625
    face_half_y_m: float = 0.010375
    marker_reference_width_px: float = 320.0
    marker_reference_height_px: float = 240.0
    marker_margin_x_px: float = 44.0
    marker_margin_y_px: float = 35.0
    marker_target_width_px: float = 232.0
    marker_target_height_px: float = 170.0
    marker_radius_px: float = 6.2
    marker_radius_reference_px: float = 240.0
    primary_rgb: tuple[float, float, float] = (24.0, 128.0, 132.0)
    secondary_rgb: tuple[float, float, float] = (112.0, 58.0, 128.0)

    def marker_fallback_margins(
        self, image_size: tuple[int, int]
    ) -> tuple[float, float]:
        width, height = image_size
        return (
            self.marker_margin_x_px * width / self.marker_reference_width_px,
            self.marker_margin_y_px * height / self.marker_reference_height_px,
        )


GSMINI_OPTICS = GsMiniOptics()


@dataclass(frozen=True)
class TactileSensorVisual(OpticalPadVisual):
    """GsMini visual pass: enforces exact rest-plane match to the gel mesh."""

    center_to_vertices: ClassVar[bool] = False
    validate_face: ClassVar[bool] = True

    @classmethod
    def bind(
        cls,
        *,
        side: str,
        rest_vertices: NDArray[np.floating[Any]],
        camera_from_pad: NDArray[np.floating[Any]],
        camera_intrinsics: NDArray[np.floating[Any]],
        image_size: tuple[int, int],
        objects: Sequence[ObjectSurface] = (),
        marker_rows: int = 7,
        marker_cols: int = 9,
        optics: GsMiniOptics = GSMINI_OPTICS,
    ) -> TactileSensorVisual:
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


GsMiniObservation = OpticalPadObservation
BoundGsMiniSensor = BoundOpticalPadSensor


@dataclass
class GsMiniSensor(OpticalPadSensor):
    """GsMini pad adapter."""

    optics: OpticalPadOptics = GSMINI_OPTICS

    default_marker_rows: ClassVar[int] = 7
    default_marker_cols: ClassVar[int] = 9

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
    ) -> TactileSensorVisual:
        return TactileSensorVisual._bind_pad(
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

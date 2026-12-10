"""Sensor kind registry: which sim adapter implements each sensor kind."""

from __future__ import annotations

from typing import Protocol, cast

from openvitac_spec.sensor import SensorBinding, SensorKind

from .base import Sensor
from .gsmini import GsMiniSensor
from .neote import NeoteSensor
from .xense import XenseSensor

SENSOR_CLASSES: dict[SensorKind, type[Sensor]] = {
    "gsmini": GsMiniSensor,
    "neote": NeoteSensor,
    "xense_ws": XenseSensor,
}


class _SensorCtor(Protocol):
    """The construction contract every registered adapter shares."""

    def __call__(
        self,
        *,
        binding: SensorBinding,
        pad_key: str,
        optical_backend: str,
        taxim_device: str,
        finger_body: str | None = None,
    ) -> Sensor: ...


def sensor_class(kind: SensorKind) -> type[Sensor] | None:
    """Adapter class for ``kind``, or ``None`` when it has no sim-side pass."""
    return SENSOR_CLASSES.get(kind)


def sensor_has_pad_proxy(kind: SensorKind) -> bool:
    """Whether the registered sensor's case USD carries ``pad_proxy`` cubes."""
    sensor = SENSOR_CLASSES.get(kind)
    return bool(getattr(sensor, "pad_proxy", False))


def sensor_supported_streams(kind: SensorKind) -> frozenset[str]:
    """Stream kinds produced by the sim adapter for ``kind``."""
    sensor = SENSOR_CLASSES.get(kind)
    if sensor is None:
        empty: frozenset[str] = frozenset()
        return empty
    supported = getattr(sensor, "supported_streams", None)
    if supported is None:
        return frozenset({"rgb", "depth", "marker_rgb"})
    return frozenset(str(item) for item in supported)


def make_sensor(
    kind: SensorKind,
    *,
    binding: SensorBinding,
    pad_key: str,
    optical_backend: str,
    taxim_device: str,
    finger_body: str | None = None,
) -> Sensor:
    """Construct the adapter for ``kind``; fail loud when unregistered."""
    cls = SENSOR_CLASSES.get(kind)
    if cls is None:
        raise ValueError(f"sensor kind {kind!r} has no sim-side adapter")
    factory = cast(_SensorCtor, cls)
    return factory(
        binding=binding,
        pad_key=pad_key,
        optical_backend=optical_backend,
        taxim_device=taxim_device,
        finger_body=finger_body,
    )

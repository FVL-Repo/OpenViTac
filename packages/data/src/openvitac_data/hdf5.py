"""HDF5 v2 episode writer and reader with flat paths and RGB-JPEG image streams."""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self, cast

import h5py
import numpy as np
import numpy.typing as npt
from PIL import Image

from openvitac_data.episode import (
    SCHEMA_VERSION,
    ActionSpec,
    CameraMeta,
    EpisodeExtra,
    EpisodeMeta,
    Outcome,
    PadTactileMeta,
    TactileFrame,
    TactileImageStream,
)
from openvitac_data.stream import StreamReader, StreamWriter

_OUTCOMES: frozenset[str] = frozenset(
    ("success", "fail", "timeout", "unknown", "policy_error")
)
_TACTILE_STREAMS: tuple[TactileImageStream, ...] = (
    "rgb",
    "marker_rgb",
    "depth",
    "gel_particle",
    "force_field",
    "force_field_img",
)
_TACTILE_JPEG_STREAMS: frozenset[str] = frozenset(
    ("rgb", "marker_rgb", "gel_particle", "force_field_img")
)
_VLEN_UINT8 = h5py.vlen_dtype(np.uint8)
_JPEG_QUALITY = 95


class Hdf5SchemaError(ValueError):
    """Raised when an episode file violates the HDF5 v2 layout invariants."""


@dataclass(frozen=True)
class Frame:
    """One recorded step; every field may also hold a ``(T, ...)`` chunk."""

    images: dict[str, npt.NDArray[np.uint8]]
    joint_pos: npt.NDArray[np.floating[Any]]
    joint_vel: npt.NDArray[np.floating[Any]]
    action: npt.NDArray[np.floating[Any]]
    state: npt.NDArray[np.floating[Any]]
    ee_pose: npt.NDArray[np.floating[Any]]
    step: int | npt.NDArray[np.int64]
    timestamp_us: int | npt.NDArray[np.int64]
    tactile: dict[str, TactileFrame] | None = None
    actors: dict[str, npt.NDArray[np.floating[Any]]] | None = None


def _attr_str(attrs: h5py.AttributeManager, key: str) -> str:
    value = attrs[key]
    return value.decode() if isinstance(value, bytes) else str(value)


def _keys(node: Any) -> list[str]:
    return [str(key) for key in node]


def _str_list(dataset: h5py.Dataset) -> list[str]:
    values = cast(Any, dataset[0 : dataset.shape[0]])
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _encode_jpeg(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=_JPEG_QUALITY)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()


def _decode_jpeg(raw: Any, name: str) -> npt.NDArray[np.uint8]:
    arr = np.asarray(raw, dtype=np.uint8)
    with Image.open(io.BytesIO(arr.tobytes())) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise Hdf5SchemaError(f"{name}: expected (H, W, 3) RGB, got {rgb.shape}")
    return np.ascontiguousarray(rgb)


def _float_rows(
    value: Any, name: str, width: int
) -> tuple[npt.NDArray[np.float32], int]:
    arr = np.asarray(value)
    if arr.ndim == 1:
        rows = arr[None, :]
    elif arr.ndim == 2:
        rows = arr
    else:
        raise ValueError(f"{name} must be ({width},) or (T, {width}), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} must be floating, got {arr.dtype}")
    if rows.shape[1] != width:
        raise ValueError(f"{name} must have {width} columns, got {rows.shape[1]}")
    return rows.astype(np.float32), int(rows.shape[0])


def _int_rows(value: Any, name: str) -> tuple[npt.NDArray[np.int64], int]:
    arr = np.asarray(value)
    if arr.ndim == 0:
        rows = np.asarray([int(arr)], dtype=np.int64)
    elif arr.ndim == 1:
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} must be integer, got {arr.dtype}")
        rows = arr.astype(np.int64)
    else:
        raise ValueError(f"{name} must be scalar or 1D, got {arr.shape}")
    return rows, int(rows.shape[0])


def _rgb_batch(
    value: Any, name: str, *, width: int, height: int
) -> tuple[npt.NDArray[np.uint8], int]:
    arr = np.asarray(value)
    if arr.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8, got {arr.dtype}")
    if arr.ndim == 3:
        rows = arr[None, ...]
    elif arr.ndim == 4:
        rows = arr
    else:
        raise ValueError(f"{name} must be (H, W, 3) or (T, H, W, 3), got {arr.shape}")
    if rows.shape[1:] != (height, width, 3):
        raise ValueError(
            f"{name} must have shape ({height}, {width}, 3), got {rows.shape[1:]}"
        )
    return rows, int(rows.shape[0])


def _jpeg_rows(batch: npt.NDArray[np.uint8]) -> npt.NDArray[Any]:
    out = np.empty(batch.shape[0], dtype=object)
    for i in range(batch.shape[0]):
        out[i] = _encode_jpeg(batch[i])
    return out


def _float_grid_rows(
    value: Any, name: str, expected_tail: tuple[int, ...] | None, *, ndim_single: int
) -> npt.NDArray[np.float32]:
    arr = np.asarray(value)
    if arr.ndim == ndim_single:
        rows = arr[None, ...]
    elif arr.ndim == ndim_single + 1:
        rows = arr
    else:
        raise ValueError(
            f"{name} must have {ndim_single} or {ndim_single + 1} dims, got {arr.shape}"
        )
    if not np.issubdtype(rows.dtype, np.floating):
        raise ValueError(f"{name} must be floating, got {rows.dtype}")
    if expected_tail is not None and rows.shape[1:] != expected_tail:
        raise ValueError(
            f"{name} must have trailing shape {expected_tail}, got {rows.shape}"
        )
    rows_f32 = rows.astype(np.float32)
    if not np.isfinite(rows_f32).all():
        raise ValueError(f"{name} contains non-finite values")
    return rows_f32


def _create_stream(
    group: h5py.Group, name: str, data: npt.NDArray[Any], *, vlen_jpeg: bool = False
) -> h5py.Dataset:
    if vlen_jpeg:
        ds = group.create_dataset(
            name,
            shape=(int(data.shape[0]),),
            maxshape=(None,),
            dtype=_VLEN_UINT8,
            chunks=(16,),
        )
        for i in range(int(data.shape[0])):
            ds[i] = data[i]
        return ds
    chunk_t = 1 if data.ndim >= 3 else 256
    return group.create_dataset(
        name,
        data=data,
        maxshape=(None, *data.shape[1:]),
        chunks=(chunk_t, *data.shape[1:]),
    )


def _append_dataset(
    dataset: h5py.Dataset, rows: npt.NDArray[Any], *, vlen_jpeg: bool = False
) -> None:
    if rows.shape[0] == 0:
        return
    old = int(dataset.shape[0])
    dataset.resize(old + rows.shape[0], axis=0)
    if vlen_jpeg:
        for i in range(int(rows.shape[0])):
            dataset[old + i] = rows[i]
    else:
        dataset[old:] = rows


class Hdf5EpisodeWriter(StreamWriter[Frame]):
    """Append-only HDF5 v2 writer for single episodes."""

    def __init__(self, path: str | Path, meta: EpisodeMeta[EpisodeExtra]) -> None:
        if not meta.cameras:
            raise ValueError("meta.cameras must declare at least one camera")
        if len({c.role for c in meta.cameras}) != len(meta.cameras):
            raise ValueError("duplicate camera roles in meta.cameras")
        if not meta.joint_names or not meta.action.joint_names:
            raise ValueError(
                "meta.joint_names and meta.action.joint_names are required"
            )
        if len({p.side for p in meta.tactile}) != len(meta.tactile):
            raise ValueError("duplicate tactile pad sides in meta.tactile")
        for pad in meta.tactile:
            unknown = sorted(set(pad.image_streams) - set(_TACTILE_STREAMS))
            if unknown:
                raise ValueError(
                    f"tactile {pad.side!r} unsupported image_streams: {unknown}"
                )
            if set(pad.image_streams) & _TACTILE_JPEG_STREAMS and (
                pad.width is None or pad.height is None
            ):
                raise ValueError(
                    f"tactile {pad.side!r} declares image streams without width/height"
                )

        self._path = Path(path)
        self._meta = meta
        self._cameras = {c.role: c for c in meta.cameras}
        self._pads = {p.side: p for p in meta.tactile}
        self._datasets: dict[str, h5py.Dataset] = {}
        self._count = 0
        self._closed = False
        self._file = h5py.File(self._path, "w")
        try:
            self._file.attrs["schema_version"] = SCHEMA_VERSION
            self._file.attrs["task_id"] = meta.task_id
            self._file.attrs["sim_dt"] = meta.sim_dt
            self._file.attrs["seed"] = meta.extra.seed
            self._file.attrs["instruction"] = meta.extra.instruction
            self._file.attrs["outcome"] = meta.extra.outcome
            self._file.attrs["episode_id"] = meta.episode_id
            self._file.attrs["image_encoding"] = "jpeg_rgb"
            self._write_meta()
        except Exception:
            self._file.close()
            raise

    def _write_meta(self) -> None:
        meta = self._meta
        root = self._file.create_group("meta")
        root.create_dataset(
            "joint_names", data=np.asarray(list(meta.joint_names), dtype=object)
        )
        action = root.create_group("action")
        action.attrs["representation"] = meta.action.representation
        action.create_dataset(
            "joint_names", data=np.asarray(list(meta.action.joint_names), dtype=object)
        )
        cameras = root.create_group("cameras")
        for cam in meta.cameras:
            cg = cameras.create_group(cam.role)
            cg.attrs["prim_path"] = cam.prim_path
            cg.attrs["width"] = cam.width
            cg.attrs["height"] = cam.height
            cg.attrs["mount"] = cam.mount or ""
        tactile = root.create_group("tactile")
        for pad in meta.tactile:
            pg = tactile.create_group(pad.side)
            pg.attrs["image_streams"] = ",".join(pad.image_streams)
            if pad.width is not None:
                pg.attrs["width"] = pad.width
            if pad.height is not None:
                pg.attrs["height"] = pad.height
            if pad.contact_object is not None:
                pg.attrs["contact_object"] = pad.contact_object
        rand = root.create_group("randomization")
        for key, value in meta.extra.randomization.items():
            rand.attrs[key] = value

    @property
    def path(self) -> Path:
        return self._path

    @property
    def meta(self) -> EpisodeMeta[EpisodeExtra]:
        return self._meta

    @property
    def frame_count(self) -> int:
        return self._count

    def set_outcome(self, outcome: Outcome) -> None:
        if outcome not in _OUTCOMES:
            raise ValueError(f"invalid outcome {outcome!r}")
        if self._closed:
            raise ValueError("writer is closed")
        self._file.attrs["outcome"] = outcome
        self._meta = replace(
            self._meta, extra=replace(self._meta.extra, outcome=outcome)
        )

    def _collect_rows(
        self, frame: Frame
    ) -> tuple[dict[str, tuple[npt.NDArray[Any], bool]], int]:
        if set(frame.images) != set(self._cameras):
            raise ValueError(
                f"images roles {sorted(frame.images)} != "
                f"meta cameras {sorted(self._cameras)}"
            )
        step_rows, count = _int_rows(frame.step, "step")
        ts_rows, ts_n = _int_rows(frame.timestamp_us, "timestamp_us")
        if ts_n != count:
            raise ValueError(f"timestamp_us has {ts_n} rows, expected {count}")

        out: dict[str, tuple[npt.NDArray[Any], bool]] = {
            "step": (step_rows, False),
            "timestamp_us": (ts_rows, False),
        }
        for ds_key, value, width in (
            ("embodiment/joint", frame.joint_pos, len(self._meta.joint_names)),
            ("embodiment/joint_vel", frame.joint_vel, len(self._meta.joint_names)),
            ("embodiment/action", frame.action, len(self._meta.action.joint_names)),
            ("embodiment/state", frame.state, 8),
            ("embodiment/ee", frame.ee_pose, 7),
        ):
            rows, n = _float_rows(value, ds_key, width)
            if n != count:
                raise ValueError(f"{ds_key} has {n} rows, expected {count}")
            out[ds_key] = (rows, False)

        for role, image in frame.images.items():
            cam = self._cameras[role]
            batch, n = _rgb_batch(
                image, f"images[{role!r}]", width=cam.width, height=cam.height
            )
            if n != count:
                raise ValueError(f"images[{role!r}] has {n} rows, expected {count}")
            out[f"observation/{role}/rgb"] = (_jpeg_rows(batch), True)

        tactile_frames = frame.tactile or {}
        if set(tactile_frames) != set(self._pads):
            raise ValueError(
                f"tactile keys {sorted(tactile_frames)} != "
                f"meta.tactile {sorted(self._pads)}"
            )
        for side, pad_meta in self._pads.items():
            tf = tactile_frames[side]
            if tf.side != side:
                raise ValueError(f"tactile[{side!r}].side is {tf.side!r}")
            declared = set(pad_meta.image_streams)
            for stream in _TACTILE_STREAMS:
                val = getattr(tf, stream)
                if stream not in declared:
                    if val is not None:
                        raise ValueError(f"undeclared tactile[{side!r}].{stream}")
                    continue
                if val is None:
                    raise ValueError(f"missing required tactile[{side!r}].{stream}")
                key = f"tactile/{side}/{stream}"
                if stream in _TACTILE_JPEG_STREAMS:
                    assert pad_meta.width is not None and pad_meta.height is not None
                    batch, n = _rgb_batch(
                        val, key, width=pad_meta.width, height=pad_meta.height
                    )
                    if n != count:
                        raise ValueError(f"{key} has {n} rows, expected {count}")
                    out[key] = (_jpeg_rows(batch), True)
                elif stream == "depth":
                    tail = (
                        (pad_meta.height, pad_meta.width)
                        if pad_meta.height and pad_meta.width
                        else None
                    )
                    arr = _float_grid_rows(val, key, tail, ndim_single=2)
                    if arr.shape[0] != count:
                        raise ValueError(
                            f"{key} has {arr.shape[0]} rows, expected {count}"
                        )
                    out[key] = (arr, False)
                else:  # force_field
                    arr = _float_grid_rows(val, key, None, ndim_single=3)
                    if arr.ndim != 4 or arr.shape[3] != 3 or arr.shape[0] != count:
                        raise ValueError(
                            f"{key} invalid shape {arr.shape} for {count} rows"
                        )
                    out[key] = (arr, False)
            if tf.pose is not None:
                pose_rows, n = _float_rows(tf.pose, f"tactile/{side}/pose", 7)
                if n != count:
                    raise ValueError(
                        f"tactile/{side}/pose has {n} rows, expected {count}"
                    )
                out[f"tactile/{side}/pose"] = (pose_rows, False)

        for name, pose in (frame.actors or {}).items():
            pose_rows, n = _float_rows(pose, f"actor/{name}", 7)
            if n != count:
                raise ValueError(f"actor/{name} has {n} rows, expected {count}")
            out[f"actor/{name}"] = (pose_rows, False)
        return out, count

    def append(self, frame: Frame) -> None:
        if self._closed:
            raise ValueError("writer is closed")
        rows_map, count = self._collect_rows(frame)
        if not self._datasets:
            for key, (data, is_jpeg) in rows_map.items():
                self._datasets[key] = _create_stream(
                    self._file, key, data, vlen_jpeg=is_jpeg
                )
        else:
            if set(rows_map) != set(self._datasets):
                raise ValueError(
                    f"frame streams {sorted(rows_map)} != "
                    f"initial streams {sorted(self._datasets)}"
                )
            for key, (data, is_jpeg) in rows_map.items():
                _append_dataset(self._datasets[key], data, vlen_jpeg=is_jpeg)
        self._count += count

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class Hdf5EpisodeReader(StreamReader[Frame]):
    """Sequential HDF5 v2 reader verifying schema invariants on open."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._file = h5py.File(self._path, "r")
        self._closed = False
        try:
            self._meta = self._read_meta()
            self._count = self._validate_lengths()
        except Exception:
            self._file.close()
            self._closed = True
            raise
        self._index = 0

    def _require_ds(self, path: str) -> h5py.Dataset:
        node = self._file.get(path)
        if not isinstance(node, h5py.Dataset):
            raise Hdf5SchemaError(f"{self._path}: missing dataset {path!r}")
        return node

    def _read_meta(self) -> EpisodeMeta[EpisodeExtra]:
        attrs = self._file.attrs
        version = int(cast(int, attrs["schema_version"]))
        if version != SCHEMA_VERSION:
            raise Hdf5SchemaError(
                f"unsupported schema_version {version}, expected {SCHEMA_VERSION}"
            )
        outcome = _attr_str(attrs, "outcome")
        if outcome not in _OUTCOMES:
            raise Hdf5SchemaError(f"invalid outcome {outcome!r}")
        meta_grp = cast(h5py.Group, self._file["meta"])
        joint_names = tuple(_str_list(cast(h5py.Dataset, meta_grp["joint_names"])))
        action_grp = cast(h5py.Group, meta_grp["action"])
        action = ActionSpec(
            representation=cast(
                Literal["abs_joint_pos"], _attr_str(action_grp.attrs, "representation")
            ),
            joint_names=tuple(_str_list(cast(h5py.Dataset, action_grp["joint_names"]))),
        )
        cam_grp = cast(h5py.Group, meta_grp["cameras"])
        cameras = tuple(
            CameraMeta(
                role=role,
                prim_path=_attr_str(cast(h5py.Group, cam_grp[role]).attrs, "prim_path"),
                width=int(cast(int, cast(h5py.Group, cam_grp[role]).attrs["width"])),
                height=int(cast(int, cast(h5py.Group, cam_grp[role]).attrs["height"])),
                mount=_attr_str(cast(h5py.Group, cam_grp[role]).attrs, "mount") or None,
            )
            for role in _keys(cam_grp)
        )
        pads: list[PadTactileMeta] = []
        if "tactile" in _keys(meta_grp):
            tac_grp = cast(h5py.Group, meta_grp["tactile"])
            for side in _keys(tac_grp):
                pa = cast(h5py.Group, tac_grp[side]).attrs
                raw_streams = _attr_str(pa, "image_streams")
                streams = tuple(
                    cast(TactileImageStream, s) for s in raw_streams.split(",") if s
                )
                pads.append(
                    PadTactileMeta(
                        side=side,
                        width=int(cast(int, pa["width"]))
                        if "width" in _keys(pa)
                        else None,
                        height=int(cast(int, pa["height"]))
                        if "height" in _keys(pa)
                        else None,
                        image_streams=streams,
                        contact_object=(
                            _attr_str(pa, "contact_object")
                            if "contact_object" in _keys(pa)
                            else None
                        ),
                    )
                )
        rand_attrs: dict[str, float | str] = {}
        if "randomization" in _keys(meta_grp):
            ra = cast(h5py.Group, meta_grp["randomization"]).attrs
            for k in _keys(ra):
                v = ra[k]
                rand_attrs[k] = (
                    v.decode()
                    if isinstance(v, bytes)
                    else str(v)
                    if isinstance(v, (str, np.str_))
                    else float(cast(float, v))
                )
        return EpisodeMeta(
            schema_version=version,
            task_id=_attr_str(attrs, "task_id"),
            sim_dt=int(cast(int, attrs["sim_dt"])),
            joint_names=joint_names,
            cameras=cameras,
            action=action,
            episode_id=_attr_str(attrs, "episode_id")
            if "episode_id" in _keys(attrs)
            else "",
            tactile=tuple(pads),
            extra=EpisodeExtra(
                seed=int(cast(int, attrs["seed"])),
                instruction=_attr_str(attrs, "instruction"),
                outcome=cast(Outcome, outcome),
                randomization=rand_attrs,
            ),
        )

    def _validate_lengths(self) -> int:
        required = [
            "step",
            "timestamp_us",
            "embodiment/joint",
            "embodiment/joint_vel",
            "embodiment/action",
            "embodiment/state",
            "embodiment/ee",
            *(f"observation/{cam.role}/rgb" for cam in self._meta.cameras),
            *(
                f"tactile/{pad.side}/{s}"
                for pad in self._meta.tactile
                for s in pad.image_streams
            ),
        ]
        datasets: list[tuple[str, h5py.Dataset]] = [
            (k, self._require_ds(k)) for k in required
        ]
        for group_name in ("actor",):
            if group_name in _keys(self._file):
                grp = cast(h5py.Group, self._file[group_name])
                for name in _keys(grp):
                    datasets.append(
                        (
                            f"{group_name}/{name}",
                            self._require_ds(f"{group_name}/{name}"),
                        )
                    )
        for pad in self._meta.tactile:
            pose_key = f"tactile/{pad.side}/pose"
            if self._file.get(pose_key) is not None:
                datasets.append((pose_key, self._require_ds(pose_key)))
        lengths = {key: int(ds.shape[0]) for key, ds in datasets}
        if len(set(lengths.values())) != 1:
            raise Hdf5SchemaError(
                f"{self._path}: inconsistent stream lengths {lengths}"
            )
        return lengths["step"]

    @property
    def meta(self) -> EpisodeMeta[EpisodeExtra]:
        return self._meta

    @property
    def frame_count(self) -> int:
        return self._count

    @property
    def timestamps_us(self) -> npt.NDArray[np.int64]:
        return np.asarray(self._require_ds("timestamp_us")[:], dtype=np.int64)

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Frame:
        if self._closed:
            raise ValueError("reader is closed")
        if self._index >= self._count:
            raise StopIteration
        i = self._index
        self._index += 1
        images = {
            cam.role: _decode_jpeg(
                self._require_ds(f"observation/{cam.role}/rgb")[i],
                f"observation/{cam.role}/rgb",
            )
            for cam in self._meta.cameras
        }
        tactile: dict[str, TactileFrame] | None = None
        if self._meta.tactile:
            tactile = {}
            for pad in self._meta.tactile:
                kwargs: dict[str, Any] = {"side": pad.side}
                for stream in pad.image_streams:
                    key = f"tactile/{pad.side}/{stream}"
                    ds = self._require_ds(key)
                    kwargs[stream] = (
                        _decode_jpeg(ds[i], key)
                        if stream in _TACTILE_JPEG_STREAMS
                        else np.asarray(ds[i])
                    )
                pose_ds = self._file.get(f"tactile/{pad.side}/pose")
                if isinstance(pose_ds, h5py.Dataset):
                    kwargs["pose"] = np.asarray(pose_ds[i], dtype=np.float32)
                tactile[pad.side] = TactileFrame(**kwargs)
        actors: dict[str, npt.NDArray[np.float32]] | None = None
        if "actor" in _keys(self._file):
            actor_grp = cast(h5py.Group, self._file["actor"])
            actors = {
                name: np.asarray(
                    cast(h5py.Dataset, actor_grp[name])[i], dtype=np.float32
                )
                for name in _keys(actor_grp)
            }
        return Frame(
            images=images,
            joint_pos=np.asarray(
                self._require_ds("embodiment/joint")[i], dtype=np.float32
            ),
            joint_vel=np.asarray(
                self._require_ds("embodiment/joint_vel")[i], dtype=np.float32
            ),
            action=np.asarray(
                self._require_ds("embodiment/action")[i], dtype=np.float32
            ),
            state=np.asarray(self._require_ds("embodiment/state")[i], dtype=np.float32),
            ee_pose=np.asarray(self._require_ds("embodiment/ee")[i], dtype=np.float32),
            step=int(cast(int, self._require_ds("step")[i])),
            timestamp_us=int(cast(int, self._require_ds("timestamp_us")[i])),
            tactile=tactile,
            actors=actors,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

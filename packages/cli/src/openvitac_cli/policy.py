"""Policy adapters for scripted experts, Python callables, and OpenPI servers."""

from __future__ import annotations

import importlib
import inspect
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, cast
from urllib.parse import urlparse

import numpy as np
import numpy.typing as npt
from PIL import Image

from openvitac_sim import EnvObservation
from openvitac_tactile.observation import TactileObservation
from openvitac_tasks import Task

type ControlMode = Literal["abs_joint", "relative_joint"]


class Policy(Protocol):
    """Unified policy lifecycle consumed by the episode runner."""

    def reset(self, task: Task, obs: EnvObservation, *, world: Any) -> None: ...

    def act(self, obs: EnvObservation, *, world: Any) -> Any | None: ...

    def close(self) -> None: ...


class ExpertPolicyAdapter:
    """Adapter wrapping a task's scripted expert factory."""

    def __init__(self) -> None:
        self._expert: Any = None

    def reset(self, task: Task, obs: EnvObservation, *, world: Any) -> None:
        del obs, world
        self._expert = task.expert(task)

    def act(self, obs: EnvObservation, *, world: Any) -> Any | None:
        del obs
        if self._expert is None:
            raise RuntimeError("ExpertPolicyAdapter.act() called before reset()")
        return self._expert.step(world)

    def close(self) -> None:
        self._expert = None


class IdlePolicy:
    """Diagnostic zero-motion policy that holds the reset joint configuration."""

    def __init__(self) -> None:
        self._hold_state: npt.NDArray[np.float32] | None = None

    def reset(self, task: Task, obs: EnvObservation, *, world: Any) -> None:
        del task, world
        self._hold_state = np.array(obs.state, dtype=np.float32, copy=True)

    def act(self, obs: EnvObservation, *, world: Any) -> npt.NDArray[np.float32]:
        del obs, world
        if self._hold_state is None:
            raise RuntimeError("IdlePolicy.act() called before reset()")
        return self._hold_state

    def close(self) -> None:
        self._hold_state = None


def _call_with_accepted_args(
    fn: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Any:
    """Invoke a callable cleanly across 0/1/2-arg user signatures."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return fn(*args)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(*args, **kwargs)
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return fn(*args[: len(positional)])


class CallablePolicy:
    """Load a user Python callable or class via ``module.path:attr``."""

    def __init__(self, spec: str) -> None:
        module_name, sep, attr_path = spec.partition(":")
        if not sep or not module_name or not attr_path:
            raise ValueError(
                f"invalid Python policy spec {spec!r}; expected 'module.path:callable'"
            )
        self._spec = spec
        self._module_name = module_name
        self._attr_path = attr_path
        self._target: Any = None
        self._is_loaded = False

    def _ensure_loaded(self) -> Any:
        if not self._is_loaded:
            module = importlib.import_module(self._module_name)
            obj: Any = module
            for part in self._attr_path.split("."):
                obj = getattr(obj, part)
            if inspect.isclass(obj):
                obj = obj()
            self._target = obj
            self._is_loaded = True
        return self._target

    def reset(self, task: Task, obs: EnvObservation, *, world: Any) -> None:
        target = self._ensure_loaded()
        reset_fn = getattr(target, "reset", None)
        if callable(reset_fn):
            _call_with_accepted_args(reset_fn, task, obs, world=world)

    def act(self, obs: EnvObservation, *, world: Any) -> Any | None:
        target = self._ensure_loaded()
        act_fn = getattr(target, "act", None)
        if callable(act_fn):
            return act_fn(obs)
        step_fn = getattr(target, "step", None)
        if callable(step_fn):
            return step_fn(world)
        if callable(target):
            return target(obs)
        raise TypeError(
            f"policy target {self._spec!r} must be callable or expose .act/.step"
        )

    def close(self) -> None:
        if self._target is not None:
            close_fn = getattr(self._target, "close", None)
            if callable(close_fn):
                close_fn()
            self._target = None
        self._is_loaded = False


def _resize_rgb_uint8(
    image: npt.NDArray[np.uint8], size: int
) -> npt.NDArray[np.uint8]:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB image (H, W, 3), got {arr.shape}")
    if arr.shape[0] == size and arr.shape[1] == size:
        return np.ascontiguousarray(arr)
    resized = Image.fromarray(arr).resize((size, size), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def _tactile_image_for_side(
    tactile: TactileObservation, side: str
) -> npt.NDArray[np.uint8] | None:
    for stream in (
        tactile.tactile_marker_rgb,
        tactile.tactile_gel_particle,
        tactile.tactile_force_field_img,
        tactile.tactile_rgb,
    ):
        image = stream.get(side)
        if image is not None:
            return image
    return None


def build_openpi_observation(
    obs: EnvObservation,
    *,
    image_size: int = 224,
    send_tactile: bool = True,
    tactile_clips: Mapping[str, npt.NDArray[np.uint8]] | None = None,
) -> dict[str, Any]:
    """Translate :class:`EnvObservation` into an OpenPI WebSocket payload dict."""
    if "head" not in obs.images:
        raise KeyError(
            f"OpenPI policy requires a 'head' camera, got {sorted(obs.images)}"
        )
    payload: dict[str, Any] = {
        "observation/state": np.asarray(obs.state, dtype=np.float32),
        "observation/image": _resize_rgb_uint8(obs.images["head"], image_size),
        "prompt": obs.instruction,
    }
    if "wrist" in obs.images:
        payload["observation/wrist_image"] = _resize_rgb_uint8(
            obs.images["wrist"], image_size
        )
    if send_tactile and obs.tactile is not None:
        if tactile_clips is not None:
            for side, key in (
                ("left", "observation/left_tactile_clip"),
                ("right", "observation/right_tactile_clip"),
            ):
                clip = tactile_clips.get(side)
                if clip is not None:
                    payload[key] = clip
        else:
            for side, key in (
                ("left", "observation/left_tactile_image"),
                ("right", "observation/right_tactile_image"),
            ):
                tac_img = _tactile_image_for_side(obs.tactile, side)
                if tac_img is not None:
                    payload[key] = _resize_rgb_uint8(tac_img, image_size)
    return payload


def _filter_connect_kwargs(**kwargs: Any) -> dict[str, Any]:
    import websockets.sync.client

    sig = inspect.signature(websockets.sync.client.connect)
    supported = set(sig.parameters)
    keepalive_or_none = ("compression", "max_size", "ping_interval", "ping_timeout")
    return {
        k: v
        for k, v in kwargs.items()
        if k in supported and (v is not None or k in keepalive_or_none)
    }


class OpenPiWebsocketPolicy:
    """WebSocket client policy speaking the OpenPI ``msgpack_numpy`` protocol."""

    def __init__(
        self,
        uri: str,
        *,
        open_loop_horizon: int = 8,
        control_mode: ControlMode = "abs_joint",
        image_size: int = 224,
        send_tactile: bool = True,
        tactile_history_frames: int = 1,
        tactile_history_stride: int = 2,
        record_every: int = 2,
        action_repeat: int = 1,
        api_key: str | None = None,
        open_timeout: float = 10.0,
    ) -> None:
        parsed = urlparse(uri)
        if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
            raise ValueError(
                f"invalid WebSocket URI {uri!r}; expected ws://host:port or wss://host:port"
            )
        if open_loop_horizon < 1:
            raise ValueError(
                f"--open-loop-horizon must be at least 1, got {open_loop_horizon}"
            )
        if image_size < 1:
            raise ValueError(f"--image-size must be at least 1, got {image_size}")
        if tactile_history_frames < 1:
            raise ValueError(
                "--tactile-history-frames must be at least 1, "
                f"got {tactile_history_frames}"
            )
        if tactile_history_stride < 1:
            raise ValueError(
                "--tactile-history-stride must be at least 1, "
                f"got {tactile_history_stride}"
            )
        if record_every < 1:
            raise ValueError(f"--record-every must be at least 1, got {record_every}")
        if action_repeat < 1:
            raise ValueError(f"--action-repeat must be at least 1, got {action_repeat}")
        self._uri = uri
        self._open_loop_horizon = int(open_loop_horizon)
        self._control_mode: ControlMode = control_mode
        self._image_size = int(image_size)
        self._send_tactile = bool(send_tactile)
        self._tactile_history_frames = int(tactile_history_frames)
        self._tactile_history_stride = int(tactile_history_stride)
        self._record_every = int(record_every)
        self._action_repeat = int(action_repeat)
        self._api_key = api_key
        self._open_timeout = float(open_timeout)
        self._ws: Any = None
        self._server_metadata: dict[str, Any] = {}
        self._chunk: npt.NDArray[np.float32] | None = None
        self._chunk_idx = 0
        self._repeat_left = 0
        self._tick_count = 0
        max_hist = (
            self._tactile_history_frames - 1
        ) * self._tactile_history_stride + 1
        self._tactile_history: dict[str, deque[npt.NDArray[np.uint8]]] = {
            "left": deque(maxlen=max_hist),
            "right": deque(maxlen=max_hist),
        }

    @property
    def server_metadata(self) -> dict[str, Any]:
        return dict(self._server_metadata)

    def _ensure_connected(self) -> Any:
        if self._ws is not None:
            return self._ws
        import websockets.sync.client

        from . import msgpack_numpy

        headers = (
            {"Authorization": f"Api-Key {self._api_key}"}
            if self._api_key
            else None
        )
        kwargs = _filter_connect_kwargs(
            compression=None,
            max_size=None,
            additional_headers=headers,
            open_timeout=self._open_timeout,
            ping_interval=None,
            ping_timeout=None,
        )
        conn = websockets.sync.client.connect(self._uri, **kwargs)
        metadata_frame = conn.recv()
        if isinstance(metadata_frame, str):
            conn.close()
            raise RuntimeError(
                f"OpenPI inference server failed during handshake:\n{metadata_frame}"
            )
        self._server_metadata = cast(
            dict[str, Any], msgpack_numpy.unpackb(metadata_frame)
        )
        self._ws = conn
        return conn

    def reset(self, task: Task, obs: EnvObservation, *, world: Any) -> None:
        del task, obs, world
        self._chunk = None
        self._chunk_idx = 0
        self._repeat_left = 0
        self._tick_count = 0
        for buf in self._tactile_history.values():
            buf.clear()
        self._ensure_connected()

    def _record_tactile_history(self, obs: EnvObservation) -> None:
        if not self._send_tactile or self._tactile_history_frames <= 1:
            return
        if obs.tactile is None:
            return
        if self._tick_count % self._record_every != 0 and all(
            len(buf) > 0 for buf in self._tactile_history.values()
        ):
            return
        for side, buf in self._tactile_history.items():
            img = _tactile_image_for_side(obs.tactile, side)
            if img is not None:
                buf.append(_resize_rgb_uint8(img, self._image_size))

    def _tactile_clips(self) -> dict[str, npt.NDArray[np.uint8]] | None:
        if not self._send_tactile or self._tactile_history_frames <= 1:
            return None
        clips: dict[str, npt.NDArray[np.uint8]] = {}
        for side, buf in self._tactile_history.items():
            if not buf:
                continue
            n = len(buf)
            indices = [
                max(0, n - 1 - k * self._tactile_history_stride)
                for k in reversed(range(self._tactile_history_frames))
            ]
            clips[side] = np.ascontiguousarray(
                np.stack([buf[idx] for idx in indices], axis=0), dtype=np.uint8
            )
        return clips or None

    def act(self, obs: EnvObservation, *, world: Any) -> npt.NDArray[np.float32]:
        del world
        from . import msgpack_numpy

        self._record_tactile_history(obs)
        if self._chunk is None or self._chunk_idx >= len(self._chunk):
            conn = self._ensure_connected()
            payload = build_openpi_observation(
                obs,
                image_size=self._image_size,
                send_tactile=self._send_tactile,
                tactile_clips=self._tactile_clips(),
            )
            conn.send(msgpack_numpy.packb(payload))
            response = conn.recv()
            if isinstance(response, str):
                raise RuntimeError(
                    f"OpenPI inference server returned error:\n{response}"
                )
            decoded = msgpack_numpy.unpackb(response)
            if not isinstance(decoded, Mapping) or "actions" not in decoded:
                raise RuntimeError(
                    f"OpenPI server response missing 'actions': {decoded!r}"
                )
            actions = np.asarray(decoded["actions"], dtype=np.float32)
            if actions.ndim == 1:
                actions = actions[None, :]
            if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] != 8:
                raise ValueError(
                    f"OpenPI actions must have shape (H, 8), got {actions.shape}"
                )
            if not np.all(np.isfinite(actions)):
                raise ValueError("OpenPI actions contain non-finite values")
            if self._control_mode == "relative_joint":
                actions = actions.copy()
                actions[:, :7] = actions[:, :7] + obs.state[:7]
            self._chunk = np.ascontiguousarray(
                actions[: self._open_loop_horizon], dtype=np.float32
            )
            self._chunk_idx = 0
            self._repeat_left = self._action_repeat

        action = self._chunk[self._chunk_idx]
        self._repeat_left -= 1
        if self._repeat_left <= 0:
            self._chunk_idx += 1
            self._repeat_left = self._action_repeat
        self._tick_count += 1
        return action

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None
        self._chunk = None
        self._chunk_idx = 0
        self._repeat_left = 0
        self._tick_count = 0
        for buf in self._tactile_history.values():
            buf.clear()


def resolve_policy(
    spec: str,
    *,
    open_loop_horizon: int = 8,
    control_mode: ControlMode = "abs_joint",
    image_size: int = 224,
    send_tactile: bool = True,
    tactile_history_frames: int = 1,
    tactile_history_stride: int = 2,
    record_every: int = 2,
    action_repeat: int = 1,
) -> Policy:
    """Resolve ``expert``, ``idle``, ``ws[s]://...``, or ``module:callable``."""
    if spec == "expert":
        return ExpertPolicyAdapter()
    if spec == "idle":
        return IdlePolicy()
    if spec.startswith(("ws://", "wss://")):
        return OpenPiWebsocketPolicy(
            spec,
            open_loop_horizon=open_loop_horizon,
            control_mode=control_mode,
            image_size=image_size,
            send_tactile=send_tactile,
            tactile_history_frames=tactile_history_frames,
            tactile_history_stride=tactile_history_stride,
            record_every=record_every,
            action_repeat=action_repeat,
        )
    if ":" in spec:
        return CallablePolicy(spec)
    raise ValueError(
        f"unsupported policy {spec!r}; pass 'expert', 'ws://host:port', "
        "or 'module.path:callable'"
    )

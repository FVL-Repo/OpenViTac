"""Self-contained MsgPack codec with NumPy array support.

Wire-compatible with ``openpi_client.msgpack_numpy`` (uses bin keys
``b"__ndarray__"``, ``b"data"``, ``b"dtype"``, ``b"shape"``, and
``b"__npgeneric__"``) without requiring an external ``msgpack`` package.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


def pack_array(obj: Any) -> Any:
    """Convert ``np.ndarray`` and ``np.generic`` scalars for MsgPack serialization."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in (
        "V",
        "O",
        "c",
    ):
        raise ValueError(f"Unsupported NumPy dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            b"__ndarray__": True,
            b"data": arr.tobytes(),
            b"dtype": arr.dtype.str,
            b"shape": arr.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_array(obj: Any) -> Any:
    """Reconstruct ``np.ndarray`` and ``np.generic`` scalars from decoded maps."""
    if not isinstance(obj, dict):
        return obj
    if b"__ndarray__" in obj:
        raw = obj[b"data"]
        dtype = np.dtype(obj[b"dtype"])
        shape = tuple(int(dim) for dim in obj[b"shape"])
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def _encode_len(
    buf: bytearray,
    length: int,
    *,
    fix_base: int | None = None,
    fix_max: int = 0,
    tag8: int | None = None,
    tag16: int,
    tag32: int,
) -> None:
    if fix_base is not None and length <= fix_max:
        buf.append(fix_base | length)
    elif tag8 is not None and length <= 0xFF:
        buf.append(tag8)
        buf.append(length)
    elif length <= 0xFFFF:
        buf.append(tag16)
        buf.extend(struct.pack(">H", length))
    elif length <= 0xFFFFFFFF:
        buf.append(tag32)
        buf.extend(struct.pack(">I", length))
    else:
        raise ValueError(f"container/payload too large for MsgPack: {length}")


def _pack_into(
    obj: Any, buf: bytearray, default: Callable[[Any], Any] | None
) -> None:
    if obj is None:
        buf.append(0xC0)
        return
    if isinstance(obj, bool):
        buf.append(0xC3 if obj else 0xC2)
        return
    if isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            buf.append(obj)
        elif -32 <= obj < 0:
            buf.append(obj & 0xFF)
        elif 0 <= obj <= 0xFF:
            buf.extend((0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            buf.append(0xCD)
            buf.extend(struct.pack(">H", obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            buf.append(0xCE)
            buf.extend(struct.pack(">I", obj))
        elif 0 <= obj <= 0xFFFFFFFFFFFFFFFF:
            buf.append(0xCF)
            buf.extend(struct.pack(">Q", obj))
        elif -128 <= obj < 0:
            buf.append(0xD0)
            buf.extend(struct.pack(">b", obj))
        elif -32768 <= obj < 0:
            buf.append(0xD1)
            buf.extend(struct.pack(">h", obj))
        elif -2147483648 <= obj < 0:
            buf.append(0xD2)
            buf.extend(struct.pack(">i", obj))
        elif -9223372036854775808 <= obj < 0:
            buf.append(0xD3)
            buf.extend(struct.pack(">q", obj))
        else:
            raise OverflowError(f"integer out of MsgPack 64-bit range: {obj}")
        return
    if isinstance(obj, float):
        buf.append(0xCB)
        buf.extend(struct.pack(">d", obj))
        return
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        _encode_len(
            buf,
            len(raw),
            fix_base=0xA0,
            fix_max=31,
            tag8=0xD9,
            tag16=0xDA,
            tag32=0xDB,
        )
        buf.extend(raw)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        _encode_len(buf, len(raw), tag8=0xC4, tag16=0xC5, tag32=0xC6)
        buf.extend(raw)
        return
    if isinstance(obj, (list, tuple)):
        _encode_len(
            buf,
            len(obj),
            fix_base=0x90,
            fix_max=15,
            tag16=0xDC,
            tag32=0xDD,
        )
        for item in obj:
            _pack_into(item, buf, default)
        return
    if isinstance(obj, Mapping):
        _encode_len(
            buf,
            len(obj),
            fix_base=0x80,
            fix_max=15,
            tag16=0xDE,
            tag32=0xDF,
        )
        for key, value in obj.items():
            _pack_into(key, buf, default)
            _pack_into(value, buf, default)
        return
    if default is not None:
        converted = default(obj)
        if converted is not obj:
            _pack_into(converted, buf, default)
            return
    raise TypeError(f"Object of type {type(obj).__name__} is not MsgPack-serializable")


class _Reader:
    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        object_hook: Callable[[dict[Any, Any]], Any] | None,
    ) -> None:
        self.view = memoryview(data)
        self.pos = 0
        self.object_hook = object_hook

    def _read_exact(self, size: int) -> bytes:
        end = self.pos + size
        if end > len(self.view):
            raise ValueError("unexpected end of MsgPack payload")
        chunk = bytes(self.view[self.pos : end])
        self.pos = end
        return chunk

    def _read_u8(self) -> int:
        if self.pos >= len(self.view):
            raise ValueError("unexpected end of MsgPack payload")
        value = int(self.view[self.pos])
        self.pos += 1
        return value

    def _read_struct(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self._read_exact(size))[0]

    def read(self) -> Any:
        tag = self._read_u8()
        if tag <= 0x7F:
            return tag
        if tag >= 0xE0:
            return tag - 256
        if 0x80 <= tag <= 0x8F:
            return self._read_map(tag & 0x0F)
        if 0x90 <= tag <= 0x9F:
            return self._read_array(tag & 0x0F)
        if 0xA0 <= tag <= 0xBF:
            return self._read_exact(tag & 0x1F).decode("utf-8")

        if tag == 0xC0:
            return None
        if tag == 0xC2:
            return False
        if tag == 0xC3:
            return True
        if tag == 0xC4:
            return self._read_exact(self._read_u8())
        if tag == 0xC5:
            return self._read_exact(self._read_struct(">H"))
        if tag == 0xC6:
            return self._read_exact(self._read_struct(">I"))
        if tag == 0xCA:
            return float(self._read_struct(">f"))
        if tag == 0xCB:
            return float(self._read_struct(">d"))
        if tag == 0xCC:
            return self._read_u8()
        if tag == 0xCD:
            return int(self._read_struct(">H"))
        if tag == 0xCE:
            return int(self._read_struct(">I"))
        if tag == 0xCF:
            return int(self._read_struct(">Q"))
        if tag == 0xD0:
            return int(self._read_struct(">b"))
        if tag == 0xD1:
            return int(self._read_struct(">h"))
        if tag == 0xD2:
            return int(self._read_struct(">i"))
        if tag == 0xD3:
            return int(self._read_struct(">q"))
        if tag == 0xD9:
            return self._read_exact(self._read_u8()).decode("utf-8")
        if tag == 0xDA:
            return self._read_exact(self._read_struct(">H")).decode("utf-8")
        if tag == 0xDB:
            return self._read_exact(self._read_struct(">I")).decode("utf-8")
        if tag == 0xDC:
            return self._read_array(int(self._read_struct(">H")))
        if tag == 0xDD:
            return self._read_array(int(self._read_struct(">I")))
        if tag == 0xDE:
            return self._read_map(int(self._read_struct(">H")))
        if tag == 0xDF:
            return self._read_map(int(self._read_struct(">I")))
        raise ValueError(f"unsupported MsgPack format tag: 0x{tag:02x}")

    def _read_array(self, length: int) -> list[Any]:
        return [self.read() for _ in range(length)]

    def _read_map(self, length: int) -> Any:
        out: dict[Any, Any] = {}
        for _ in range(length):
            key = self.read()
            out[key] = self.read()
        if self.object_hook is not None:
            return self.object_hook(out)
        return out


class Packer:
    """MsgPack packer configured with NumPy array support."""

    def __init__(self, *, default: Callable[[Any], Any] | None = pack_array) -> None:
        self._default = default

    def pack(self, obj: Any) -> bytes:
        buf = bytearray()
        _pack_into(obj, buf, self._default)
        return bytes(buf)


def packb(
    obj: Any, *, default: Callable[[Any], Any] | None = pack_array
) -> bytes:
    """Serialize ``obj`` to MsgPack bytes with NumPy support."""
    return Packer(default=default).pack(obj)


def unpackb(
    data: bytes | bytearray | memoryview,
    *,
    object_hook: Callable[[dict[Any, Any]], Any] | None = unpack_array,
) -> Any:
    """Deserialize MsgPack bytes to Python/NumPy objects."""
    reader = _Reader(data, object_hook)
    value = reader.read()
    if reader.pos != len(reader.view):
        raise ValueError(
            f"trailing bytes after MsgPack payload ({len(reader.view) - reader.pos})"
        )
    return value

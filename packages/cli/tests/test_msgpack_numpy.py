"""Round-trip and wire-format tests for the pure-Python MsgPack+NumPy codec."""

from __future__ import annotations

import unittest

import numpy as np

from openvitac_cli import msgpack_numpy


class MsgpackNumpyTests(unittest.TestCase):
    def test_scalars_and_containers_round_trip(self) -> None:
        payload = {
            "none": None,
            "t": True,
            "f": False,
            "ints": [
                0,
                1,
                127,
                128,
                255,
                65535,
                70000,
                2**40,
                -1,
                -32,
                -33,
                -200,
                -40000,
                -(2**40),
            ],
            "floats": [0.0, -1.5, 3.141592653589793],
            "text": "pick up the USB plug and insert it — 测试",
            "raw": b"\x00\x01\xfe\xff",
            "nested": [{"k": "v"}, (1, 2)],
        }
        decoded = msgpack_numpy.unpackb(msgpack_numpy.packb(payload))
        self.assertIsNone(decoded["none"])
        self.assertIs(decoded["t"], True)
        self.assertIs(decoded["f"], False)
        self.assertEqual(decoded["ints"], payload["ints"])
        self.assertEqual(decoded["floats"], payload["floats"])
        self.assertEqual(decoded["text"], payload["text"])
        self.assertEqual(decoded["raw"], payload["raw"])
        self.assertEqual(decoded["nested"], [{"k": "v"}, [1, 2]])

    def test_ndarray_and_npgeneric_round_trip(self) -> None:
        base_img = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
        non_contig = base_img[::2, 1::2, :]
        actions = np.linspace(-1.0, 1.0, 50 * 8, dtype=np.float32).reshape(50, 8)
        payload = {
            "observation/state": np.zeros(8, dtype=np.float32),
            "observation/image": non_contig,
            "actions": actions,
            "scalar": np.float32(0.25),
        }
        raw = msgpack_numpy.packb(payload)
        decoded = msgpack_numpy.unpackb(raw)
        np.testing.assert_array_equal(
            decoded["observation/state"], payload["observation/state"]
        )
        np.testing.assert_array_equal(decoded["observation/image"], non_contig)
        np.testing.assert_allclose(decoded["actions"], actions)
        self.assertEqual(decoded["actions"].dtype, np.float32)
        self.assertTrue(decoded["actions"].flags.writeable)
        self.assertEqual(decoded["scalar"], np.float32(0.25))

    def test_rejects_unsupported_dtype_and_trailing_bytes(self) -> None:
        with self.assertRaises(ValueError):
            msgpack_numpy.packb(np.array([object()], dtype=object))
        encoded = msgpack_numpy.packb({"ok": 1})
        with self.assertRaisesRegex(ValueError, "trailing bytes"):
            msgpack_numpy.unpackb(encoded + b"\x00")


if __name__ == "__main__":
    unittest.main()

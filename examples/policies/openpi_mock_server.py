"""Minimal WebSocket policy server speaking the OpenPI ``msgpack_numpy`` protocol.

Run in terminal 1:
    uv run python examples/policies/openpi_mock_server.py --port 8000

Run evaluation in terminal 2:
    uv run openvitac eval insert_USB --policy ws://127.0.0.1:8000 \\
        --tactile-history-frames 4 --tactile-history-stride 2 --action-repeat 2 \\
        --steps 20 --no-video
"""

from __future__ import annotations

import argparse

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from openvitac_cli import msgpack_numpy


def handle_connection(
    ws: ServerConnection,
    *,
    action_horizon: int,
    action_dim: int,
) -> None:
    ws.send(msgpack_numpy.packb({"server": "openpi-mock", "horizon": action_horizon}))
    logged_schema = False
    while True:
        try:
            raw = ws.recv()
        except ConnectionClosed:
            break
        if isinstance(raw, str):
            continue
        obs = msgpack_numpy.unpackb(raw)
        if not logged_schema and isinstance(obs, dict):
            summary = {
                k: (list(v.shape), str(v.dtype))
                if isinstance(v, np.ndarray)
                else repr(v)
                for k, v in sorted(obs.items())
            }
            print(f"[openpi-mock] received obs keys: {summary}", flush=True)
            logged_schema = True
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        chunk = np.tile(state[:action_dim], (action_horizon, 1))
        ws.send(msgpack_numpy.packb({"actions": chunk}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--action-horizon", type=int, default=8)
    args = parser.parse_args()

    def _handler(ws: ServerConnection) -> None:
        handle_connection(ws, action_horizon=args.action_horizon, action_dim=8)

    print(f"Serving OpenPI mock policy on ws://{args.host}:{args.port}", flush=True)
    with serve(
        _handler, args.host, args.port, compression=None, max_size=None
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()

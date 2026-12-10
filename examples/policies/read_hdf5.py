"""Example: read collected HDF5 v2 episodes via ``Hdf5EpisodeReader``.

Run:
    uv run python examples/policies/read_hdf5.py path/to/episode.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from openvitac_data import Hdf5EpisodeReader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()

    with Hdf5EpisodeReader(args.episode) as reader:
        meta = reader.meta
        print(
            f"task={meta.task_id} outcome={meta.extra.outcome} "
            f"frames={reader.frame_count} cameras={[c.role for c in meta.cameras]} "
            f"pads={[p.side for p in meta.tactile]}"
        )
        first = next(iter(reader))
        print(
            f"frame[0]: step={first.step} state={first.state.shape} "
            f"ee={first.ee_pose.shape} head={first.images['head'].shape}"
        )
        if first.tactile:
            for side, tf in sorted(first.tactile.items()):
                streams = [
                    name
                    for name in (
                        "rgb",
                        "marker_rgb",
                        "depth",
                        "gel_particle",
                        "force_field",
                        "force_field_img",
                    )
                    if getattr(tf, name) is not None
                ]
                print(f"  tactile[{side}]: streams={streams}")


if __name__ == "__main__":
    main()

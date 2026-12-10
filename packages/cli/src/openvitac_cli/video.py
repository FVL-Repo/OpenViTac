"""Render a recorded episode to video.

Video is always post-processing: the collector closes the HDF5 episode first,
then this module re-reads the finished file and pipes the recorded camera
frames to ffmpeg. Nothing here touches the simulation.
"""

from __future__ import annotations

import contextlib
import itertools
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Self

import imageio_ffmpeg
import numpy as np
import numpy.typing as npt

from openvitac_data import Frame, Hdf5EpisodeReader
from openvitac_tactile.observation import TactileObservation


def _even(value: int) -> int:
    """Round up to an even size; yuv420p requires even dimensions."""
    return value + value % 2


def _resize(
    image: npt.NDArray[np.uint8], height: int, width: int
) -> npt.NDArray[np.uint8]:
    """Nearest-neighbour resize; only used to align cameras of different sizes."""
    source_height, source_width = image.shape[:2]
    rows = np.minimum(np.arange(height) * source_height // height, source_height - 1)
    cols = np.minimum(np.arange(width) * source_width // width, source_width - 1)
    return image[rows[:, None], cols]


def _layout(
    images: Mapping[str, npt.NDArray[np.uint8]], roles: Sequence[str]
) -> npt.NDArray[np.uint8]:
    """Place all camera streams left to right, aligned to a common height."""
    target_height = _even(max(images[role].shape[0] for role in roles))
    panels: list[npt.NDArray[np.uint8]] = []
    for role in roles:
        image = images[role]
        width = max(2, _even(round(image.shape[1] * target_height / image.shape[0])))
        panels.append(_resize(image, target_height, width))
    return np.concatenate(panels, axis=1)


_BENCHMARK_WIDTH = 1140
_BENCHMARK_HEIGHT = 270
_BENCHMARK_MARKER_WIDTH = 180
_BENCHMARK_MARKER_HEIGHT = 135
_BENCHMARK_PORTRAIT_WIDTH = 90


def _normalize_tactile_image(
    raw_image: npt.NDArray[np.uint8] | None,
) -> npt.NDArray[np.uint8] | None:
    if raw_image is None:
        return None
    image = np.asarray(raw_image)
    if image.ndim == 4:
        if image.shape[0] == 0:
            return None
        image = image[0]
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return None
    return image.astype(np.uint8, copy=False)


def _fit_column(
    image: npt.NDArray[np.uint8], col_width: int, col_height: int
) -> npt.NDArray[np.uint8]:
    """Scale ``image`` to fit inside ``(col_height, col_width)`` with black padding."""
    h, w = image.shape[:2]
    if col_width * h <= col_height * w:
        scaled_w = col_width
        scaled_h = min(col_height, max(1, round(col_width * h / w)))
    else:
        scaled_h = col_height
        scaled_w = min(col_width, max(1, round(col_height * w / h)))
    panel = np.zeros((col_height, col_width, 3), dtype=np.uint8)
    y0 = (col_height - scaled_h) // 2
    x0 = (col_width - scaled_w) // 2
    panel[y0 : y0 + scaled_h, x0 : x0 + scaled_w] = _resize(
        image, scaled_h, scaled_w
    )
    return panel


def _frame_tactile_image(
    frame: Frame, side: str
) -> npt.NDArray[np.uint8] | None:
    """Return the first displayable tactile image for ``side`` in ``frame``."""
    if not frame.tactile:
        return None
    pad = frame.tactile.get(side)
    if pad is None:
        return None
    for stream in (
        pad.marker_rgb,
        pad.gel_particle,
        pad.force_field_img,
        pad.rgb,
    ):
        if stream is not None:
            return stream
    return None


def layout_images(
    images: Mapping[str, npt.NDArray[np.uint8]],
    roles: Sequence[str],
    *,
    marker_left: npt.NDArray[np.uint8] | None = None,
    marker_right: npt.NDArray[np.uint8] | None = None,
) -> npt.NDArray[np.uint8]:
    """Compose camera and optional tactile marker panels into one RGB frame."""
    left_image = _normalize_tactile_image(marker_left)
    right_image = _normalize_tactile_image(marker_right)
    if (
        "head" not in images
        or "wrist" not in images
        or left_image is None
        or right_image is None
    ):
        return _layout(images, roles)
    canvas = np.zeros((_BENCHMARK_HEIGHT, _BENCHMARK_WIDTH, 3), dtype=np.uint8)
    canvas[:, :480] = _resize(images["head"], 270, 480)
    canvas[:, 480:960] = _resize(images["wrist"], 270, 480)
    if (
        left_image.shape[0] > left_image.shape[1]
        and right_image.shape[0] > right_image.shape[1]
    ):
        canvas[:, 960:1050] = _fit_column(
            left_image, _BENCHMARK_PORTRAIT_WIDTH, _BENCHMARK_HEIGHT
        )
        canvas[:, 1050:1140] = _fit_column(
            right_image, _BENCHMARK_PORTRAIT_WIDTH, _BENCHMARK_HEIGHT
        )
    else:
        canvas[:135, 960:1140] = _resize(
            left_image, _BENCHMARK_MARKER_HEIGHT, _BENCHMARK_MARKER_WIDTH
        )
        canvas[135:270, 960:1140] = _resize(
            right_image, _BENCHMARK_MARKER_HEIGHT, _BENCHMARK_MARKER_WIDTH
        )
    return canvas


def layout_tactile_markers(
    tactile: TactileObservation | None,
) -> tuple[npt.NDArray[np.uint8] | None, npt.NDArray[np.uint8] | None]:
    """Select displayable tactile images from a live ``TactileObservation``."""
    if tactile is None:
        return None, None
    for stream in (
        tactile.tactile_marker_rgb,
        tactile.tactile_gel_particle,
        tactile.tactile_force_field_img,
        tactile.tactile_rgb,
    ):
        left = stream.get("left")
        right = stream.get("right")
        if left is not None and right is not None:
            return left, right
    return None, None


def _layout_frame(
    frame: Frame, roles: list[str]
) -> npt.NDArray[np.uint8]:
    """Build the benchmark grid when head, wrist, and both tactile panels exist.

    Layout is fixed for these evidence videos: head and wrist at 480x270,
    followed by a 180x270 tactile region (portrait pairs side-by-side at
    90x270 with preserved aspect ratio; landscape pairs stacked 180x135).
    Episodes without both tactile streams keep the generic side-by-side layout.
    """
    return layout_images(
        frame.images,
        roles,
        marker_left=_frame_tactile_image(frame, "left"),
        marker_right=_frame_tactile_image(frame, "right"),
    )


class VideoStreamWriter:
    """Incrementally encode RGB frames directly to MP4 via ``ffmpeg``."""

    def __init__(self, video: Path, *, fps: int) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._video = Path(video)
        self._fps = int(fps)
        self._process: subprocess.Popen[bytes] | None = None
        self._frame_count = 0
        self._closed = False

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def _start(self, width: int, height: int) -> None:
        self._video.parent.mkdir(parents=True, exist_ok=True)
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self._fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(self._fps),
            str(self._video),
        ]
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )

    def append_frame(self, rgb: npt.NDArray[np.uint8]) -> None:
        if self._closed:
            raise RuntimeError("VideoStreamWriter is closed")
        frame = np.ascontiguousarray(rgb, dtype=np.uint8)
        height, width = frame.shape[:2]
        if self._process is None:
            self._start(width, height)
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(frame.tobytes())
        self._frame_count += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        self._process = None
        if process is None:
            return
        stdin = process.stdin
        stderr = process.stderr
        assert stdin is not None and stderr is not None
        try:
            with contextlib.suppress(OSError, ValueError):
                stdin.close()
            error = stderr.read()
            returncode = process.wait()
        except BaseException:
            _stop_process(process)
            raise
        if returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed with exit code {returncode}: "
                f"{error.decode(errors='replace')}"
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _recorded_fps(episode: Path, timestamps_us: npt.NDArray[np.int64] | None) -> int:
    """Playback fps from recorded frame timestamps.

    Files without timestamps have no safe default: ``sim_dt`` describes the
    physics step, not a throttled recording cadence.
    """
    if timestamps_us is None:
        raise ValueError(
            f"{episode} has no recorded frame timestamps; pass fps explicitly"
        )
    if timestamps_us.size < 2:
        raise ValueError(f"{episode} has fewer than two frames; pass fps explicitly")
    intervals = np.diff(timestamps_us)
    if np.any(intervals <= 0):
        raise ValueError(
            f"{episode} has non-increasing frame timestamps; pass fps explicitly"
        )
    return max(1, round(1_000_000 / float(np.median(intervals))))


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    """Terminate a render process that failed mid-stream, then reap it."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def render_video(episode: Path, video: Path, fps: int | None = None) -> int:
    """Render ``episode`` into ``video`` and return the frame count.

    Cameras come from the episode metadata. Benchmark recordings with head,
    wrist, and both gelpad marker streams use a fixed 1140x270 grid; other
    episodes stitch their cameras side by side. No labels are drawn. ``fps``
    defaults to the rate implied by the recorded ``timestamp_us`` intervals so
    playback runs at wall-clock speed; pass a value to override it. Files
    without timestamps require an explicit ``fps``.
    """
    with Hdf5EpisodeReader(episode) as reader:
        if fps is None:
            fps = _recorded_fps(episode, reader.timestamps_us)
        elif fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        roles = [camera.role for camera in reader.meta.cameras]
        if not roles:
            raise ValueError(f"{episode} has no camera streams")
        frames = iter(reader)
        first = next(frames)
        first_frame = _layout_frame(first, roles)
        height, width = first_frame.shape[:2]
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            str(video),
        ]
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdin = process.stdin
        stderr = process.stderr
        assert stdin is not None and stderr is not None
        count = 0
        try:
            for frame in itertools.chain((first,), frames):
                stdin.write(_layout_frame(frame, roles).tobytes())
                count += 1
        except BrokenPipeError:
            # ffmpeg died; its stderr below explains why.
            pass
        except BaseException as exc:
            _stop_process(process)
            stderr_bytes = stderr.read()
            exc.add_note(f"ffmpeg stderr: {stderr_bytes.decode(errors='replace')}")
            raise
        finally:
            with contextlib.suppress(OSError, ValueError):
                stdin.close()
        error = stderr.read()
        returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed with exit code {returncode}: "
            f"{error.decode(errors='replace')}"
        )
    return count

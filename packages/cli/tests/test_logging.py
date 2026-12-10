"""Run-scoped logger lifecycle and fd2 tee tests."""

from __future__ import annotations

import logging
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from openvitac_cli.run_log import run_logger
from openvitac_cli.tee import tee_output
from openvitac_sim.scene import Scene


class LoggerTeeTests(unittest.TestCase):
    def test_scene_exposes_setter_and_property(self) -> None:
        self.assertTrue(callable(Scene.set_logger))
        self.assertIsInstance(Scene.__dict__["logger"], property)

    def test_handler_writes_through_fd2_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "collect.log"
            with (
                tee_output(path),
                run_logger(task="fd2", seed=0, run_id="fd") as log,
            ):
                handler = cast(Any, log.task.logger.handlers[-1])
                fd = handler.stream.fileno()
                self.assertNotEqual(fd, 2)
                duplicate = os.fstat(fd)
                redirected = os.fstat(2)
                self.assertEqual(
                    (duplicate.st_dev, duplicate.st_ino),
                    (redirected.st_dev, redirected.st_ino),
                )
                os.write(fd, b"direct fd marker\n")
            with self.assertRaises(OSError):
                os.fstat(fd)
            self.assertIn("direct fd marker", path.read_text())
        os.fstat(2)

    def test_task_and_run_loggers_reach_collect_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "collect.log"
            with (
                tee_output(path),
                run_logger(task="demo", seed=7, run_id="run_1") as log,
            ):
                log.task.info("hello task")
                log.run.warning("run warning")
            text = path.read_text()
        self.assertIn("hello task", text)
        self.assertIn("run warning", text)
        self.assertIn("openvitac.task.demo", text)
        self.assertIn("task=demo seed=7 run=run_1", text)

    def test_handlers_are_removed_between_runs(self) -> None:
        task = "handler_test"
        logger = logging.getLogger(f"openvitac.task.{task}")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "first.log", Path(directory) / "second.log"]
            for index, path in enumerate(paths):
                with (
                    tee_output(path),
                    run_logger(task=task, seed=index, run_id=str(index)) as log,
                ):
                    log.task.info("once")
            for path in paths:
                self.assertEqual(path.read_text().count("once"), 1)
        self.assertEqual(logger.handlers, [])

    def test_debug_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            info_path = Path(directory) / "info.log"
            debug_path = Path(directory) / "debug.log"
            with (
                tee_output(info_path),
                run_logger(task="level_test", seed=0, run_id="info") as log,
            ):
                log.task.debug("hidden")
            with (
                tee_output(debug_path),
                run_logger(
                    task="level_test", seed=0, run_id="debug", level=logging.DEBUG
                ) as log,
            ):
                log.task.debug("visible")
            self.assertNotIn("hidden", info_path.read_text())
            self.assertIn("visible", debug_path.read_text())


if __name__ == "__main__":
    unittest.main()

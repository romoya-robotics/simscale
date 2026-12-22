import os
import runpy
import sys
import tempfile
import unittest
from argparse import Namespace
from itertools import product
from pathlib import Path
from unittest.mock import patch

from simscale.envs import launcher

PRESENT = "--/exts/omni.kit.renderer.core/present/enabled"


class LaunchReached(Exception):
    pass


class CameraLaunchTest(unittest.TestCase):
    def test_golden_camera_options(self):
        repo = Path(__file__).resolve().parents[1]
        checks = repo / "scripts/checks"
        self.enterContext(patch.object(sys, "dont_write_bytecode", True))
        self.enterContext(patch.object(sys, "path", [str(checks), *sys.path]))
        cases = (("", ""), (str(repo), f"{PRESENT}=false"))
        for name, (root, expected) in product(("overlays", "policy"), cases):
            script = checks / f"check_yam_{name}.py"
            with self.subTest(name=name, root=root), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "output"
                self.assertTrue(output.resolve().is_relative_to(Path(temporary).resolve()))
                with (
                    patch.dict(os.environ, _SIMSCALE_GOLDEN_ROOT=root),
                    patch.object(sys, "argv", [str(script), "--headless", "--output-dir", str(output)]),
                    patch.object(launcher, "launch_app", side_effect=LaunchReached) as launch,
                    self.assertRaises(LaunchReached),
                ):
                    runpy.run_path(str(script), run_name="__main__")
                self.assertEqual(launch.call_args.args[0].kit_args, expected)

    def test_present_thread_options(self):
        for renderer, cameras, options, argv, expected in (
            ("isaac_rtx", True, "", [], f"{PRESENT}=false"),
            ("isaac_rtx", True, "--info", [], f"--info {PRESENT}=false"),
            ("isaac_rtx", True, f"{PRESENT}=true --info", [], f"{PRESENT}=true --info"),
            ("isaac_rtx", True, "--info", [f"{PRESENT}=true"], "--info"),
            ("isaac_rtx", True, PRESENT, [], PRESENT),
            ("isaac_rtx", False, "--info", [], "--info"),
            ("ovrtx", True, "--info", [], "--info"),
        ):
            args = Namespace(camera_renderer=renderer, enable_cameras=cameras, kit_args=options, visualizer=[])
            with self.subTest(args=args, argv=argv), patch.object(sys, "argv", ["launch", *argv]), patch.object(
                launcher, "launch_simulation", side_effect=LaunchReached
            ) as launch:
                with self.assertRaises(LaunchReached):
                    launcher.launch_app(args)
                self.assertEqual(launch.call_args.args[1].kit_args, expected)
                self.assertEqual(args.kit_args, options)
                self.assertEqual(args.enable_cameras, cameras)

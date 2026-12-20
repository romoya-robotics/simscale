import sys
import unittest
from argparse import Namespace
from unittest.mock import patch

from simscale.envs import launcher

PRESENT = "--/exts/omni.kit.renderer.core/present/enabled"


class LaunchReached(Exception):
    pass


class CameraLaunchTest(unittest.TestCase):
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

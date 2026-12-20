import argparse
import importlib.util
import io
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_script_cli as cli
from scripts.checks import check_common

CHECKS = Path(__file__).resolve().parents[1] / "scripts/checks"
COMMANDS = (
    "demos", "lerobot", "mimic", "overlays", "policy", "replay", "sysid", "teleop", "viewports",
)


class LaunchReached(Exception):
    pass


class OutputPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("portal", "pyarrow.parquet", "simscale.datasets.metadata", "torch"):
            importlib.import_module(name)

    def setUp(self):
        self.enterContext(patch.object(sys, "dont_write_bytecode", True))
        self.enterContext(patch.object(sys, "path", [str(CHECKS), *sys.path]))

    def run_check(self, command: str, output: Path, root: Path) -> None:
        self.assertTrue(output.parent.resolve().is_relative_to(root))

        def launch(*_args, **_kwargs):
            raise LaunchReached

        def add_simulation_args(parser: argparse.ArgumentParser):
            parser.add_argument("--headless", action="store_true")
            parser.add_argument("--enable_cameras", action="store_true")
            parser.add_argument("--device")
            parser.add_argument("--camera_renderer")

        def run_worker(args, **kwargs):
            if args[0] == sys.executable:
                launch()
            self.assertEqual(args[:3], ["git", "hash-object", "--no-filters"])
            return run_subprocess(args, **kwargs)

        def replay_spec(name, path, **kwargs):
            spec = load_spec(name, path, **kwargs)
            if Path(path) == check_common.REPO_ROOT / "scripts/replay_data.py":
                spec.loader.exec_module = launch
            return spec

        run_subprocess = subprocess.run
        load_spec = importlib.util.spec_from_file_location
        utils = SimpleNamespace(math=SimpleNamespace(quat_apply=None, quat_from_matrix=None),
                                seed=SimpleNamespace(configure_seed=None))
        modules = {
            "check_common": check_common,
            "isaaclab": SimpleNamespace(utils=utils),
            "isaaclab.utils": utils,
            "isaaclab.utils.math": utils.math,
            "isaaclab.utils.seed": utils.seed,
            "simscale.envs.launcher": SimpleNamespace(launch_app=launch, add_simulation_args=add_simulation_args),
            "simscale.teleoperation.portal_server": SimpleNamespace(PortalSimServer=None,
                                                                   apply_teleop_render_optimizations=None),
            "simscale.utils.perception": SimpleNamespace(setup_real_camera_viewports_from_scene=None),
        }

        def mkdir(path, *args, **kwargs):
            self.assertTrue(path.parent.resolve().is_relative_to(root))
            real_mkdir(path, *args, **kwargs)

        real_mkdir = Path.mkdir
        script = str(CHECKS / f"check_yam_{command}.py")
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.object(sys, "argv", [script, "--output-dir", str(output)]))
            stack.enter_context(patch.object(check_common, "GOLDEN_DIR", root / "golden"))
            stack.enter_context(patch.object(tempfile, "tempdir", str(root)))
            stack.enter_context(patch.object(subprocess, "run", run_worker))
            stack.enter_context(patch.object(importlib.util, "spec_from_file_location", replay_spec))
            stack.enter_context(patch.object(Path, "mkdir", mkdir))
            runpy.run_path(script, run_name="__main__")

    def test_new_directory(self):
        for command in COMMANDS:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                if command in ("lerobot", "sysid"):
                    golden = root / "golden"
                    self.assertTrue(golden.resolve().is_relative_to(root))
                    golden.mkdir()
                    recording = golden / "yam_replay.hdf5"
                    self.assertTrue(recording.resolve().is_relative_to(root))
                    shutil.copyfile(check_common.GOLDEN_DIR / recording.name, recording)
                output = root / "run" / "outputs"
                with self.assertRaises(LaunchReached):
                    self.run_check(command, output, root)
                self.assertTrue(output.is_dir())

    def test_new_directory_returns_canonical_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            parent = root / "run"
            self.assertTrue(parent.resolve().is_relative_to(root))
            parent.mkdir()
            alias = root / "alias"
            self.assertTrue(alias.resolve().is_relative_to(root))
            alias.symlink_to(parent, target_is_directory=True)
            output = alias / "outputs"
            expected = parent / "outputs"
            self.assertTrue(output.resolve().is_relative_to(root))
            self.assertFalse(output.exists())
            self.assertEqual(check_common.create_output_dir(argparse.ArgumentParser(), output), expected)
            self.assertTrue(expected.is_dir())

    def test_existing_directory(self):
        for command in COMMANDS:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                output = root / "outputs"
                self.assertTrue(output.resolve().is_relative_to(root))
                output.mkdir()
                with self.assertRaises(FileExistsError) as error:
                    self.run_check(command, output, root)
                self.assertEqual(error.exception.filename, str(output))

    def test_golden_directory(self):
        for command in COMMANDS:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                golden = root / "golden"
                self.assertTrue(golden.resolve().is_relative_to(root))
                golden.mkdir()
                link = root / "alias"
                self.assertTrue(link.resolve().is_relative_to(root))
                link.symlink_to(golden, target_is_directory=True)
                for output in (golden, golden / "outputs", link / "outputs"):
                    with self.subTest(output=output), redirect_stderr(io.StringIO()) as stderr:
                        with self.assertRaises(SystemExit) as error:
                            self.run_check(command, output, root)
                        self.assertEqual(error.exception.code, 2)
                        self.assertIn("--output-dir must be outside the golden directory", stderr.getvalue())
                        self.assertEqual(list(golden.iterdir()), [])

    def test_dangling_link(self):
        commands = cli.ScriptCliTest()
        checkouts = self.enterContext(cli.checkouts())
        for command in COMMANDS:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                target = root / "missing"
                output = root / "outputs"
                self.assertTrue(output.resolve().is_relative_to(root))
                output.symlink_to(target, target_is_directory=True)
                with self.assertRaises(FileExistsError) as error:
                    self.run_check(command, output, root)
                self.assertEqual(error.exception.filename, str(output))
                self.assertEqual(output.readlink(), target)
                self.assertFalse(target.exists())

                for checkout in checkouts:
                    self.assertTrue(output.parent.resolve().is_relative_to(root))
                    commands.invoke(checkout, f"checks/check_yam_{command}.py", "--output-dir", str(output),
                                    mode=cli.Probe.EXISTING, status=1)
                    self.assertEqual(output.readlink(), target)
                    self.assertFalse(target.exists())

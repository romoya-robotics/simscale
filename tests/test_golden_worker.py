import os
import runpy
import shutil
import site
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from test_script_cli import OUTPUT_CHECKS, PRODUCTION, ROOT, offline


WORKER = """
import os
import subprocess
import sys
from pathlib import Path

import check_common
import numpy as np

root = Path(__file__).resolve().parents[2]
Path(check_common.__file__).resolve().relative_to(root)
output = Path(sys.argv[-1]).resolve()
output.relative_to(root)
output.parent.relative_to(Path(sys.argv[1]).resolve())
output.mkdir()
"""

IMPORTS = """
from importlib import import_module
from importlib.util import find_spec

for name in ("simscale", "simscale_teleop", "simscale_control", "joylo", "scripts.download_data"):
    module = import_module(name)
    print(Path(module.__file__).resolve().relative_to(root), flush=True)
import installed_dependency
import outside_dependency
if hasattr(sys, "live_hook") or Path(sys.dependency_file).name != "extra.paths":
    raise RuntimeError("Incorrect project or dependency hook")
if sys.startup_alias is not None or sys.optional_project is not None:
    raise RuntimeError("Dependency startup found a live project module")
if any("simscale_teleop" in getattr(finder, "__module__", "") for finder in sys.meta_path):
    raise RuntimeError("Live teleop editable finder still installed")
if leaked := set(outside_dependency.sources).intersection(sys.path):
    raise RuntimeError(f"Live checkout in import path: {leaked}")
for name in ("download_data", "feedback", "launch_joylo", "calibrate_joints_yam"):
    spec = find_spec(name)
    if spec and spec.origin and str(Path(spec.origin).resolve().parent) in outside_dependency.sources:
        raise RuntimeError(f"Resolved live module {spec.origin}")
try:
    import simscale_teleop.live_only
except ModuleNotFoundError as error:
    if error.name != "simscale_teleop.live_only":
        raise
else:
    raise RuntimeError("Loaded a module missing from the pinned archive")
"""


def parent_imports():
    temporary = Path(sys.argv[2]).resolve()
    if temporary.parent != ROOT or Path.cwd() != temporary / "current":
        raise ValueError(f"Expected a temporary checkout, found {Path.cwd()}")
    checks = Path.cwd() / "scripts/checks"
    sys.path.insert(0, str(checks))
    run = subprocess.run

    def check_origin(event, args):
        if event != "exec":
            return
        path = Path(args[0].co_filename).resolve()
        for repo in (Path.cwd(), ROOT):
            if path.is_relative_to(repo / "scripts/checks"):
                return
            if any(path.is_relative_to(repo / folder) for folder in ("simscale", "scripts", "packages")):
                raise RuntimeError(f"Parent executed {path}")

    sys.addaudithook(check_origin)

    def launch(command, **kwargs):
        if len(command) < 2 or Path(command[1]) != path:
            return run(command, **kwargs)
        output = Path(command[command.index("--output-dir") + 1])
        output.resolve().relative_to(temporary)
        shutil.copytree(checks / "data/golden", output)
        workers.append(Path(command[1]))
        return subprocess.CompletedProcess(command, 0)

    for script, *_ in OUTPUT_CHECKS:
        workers = []
        path = Path("scripts") / script
        with patch.object(sys, "argv", [str(path), "--write-golden"]), patch.object(subprocess, "run", launch):
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exit_code:
                if exit_code.code:
                    raise
            if workers != [path]:
                raise RuntimeError(f"Expected one worker for {script}, found {workers}")
            for name in ("simscale", "simscale_teleop", "simscale_control", "joylo", "scripts"):
                if name in sys.modules:
                    raise RuntimeError(f"{script} loaded {name}")


class GoldenWorkerTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT))).resolve()
        self.repo = self.folder / "current"
        self.checks = self.repo / "scripts/checks"
        self.env = offline(self.folder)
        self.python = sys.executable
        self.repo.resolve().relative_to(self.folder)
        subprocess.run(["git", "clone", "-qn", "--shared", ROOT, self.repo],
                       env=dict(self.env, GIT_ALLOW_PROTOCOL="file"), check=True)
        self.repo.resolve().relative_to(self.folder)
        subprocess.run(["git", "checkout", "--quiet", "--detach", PRODUCTION], cwd=self.repo, env=self.env, check=True)
        self.checks.resolve().relative_to(self.folder)
        shutil.copytree(ROOT / "scripts/checks", self.checks, ignore=shutil.ignore_patterns("__pycache__", ".pending"))

    def write(self, path, text):
        path.resolve().relative_to(self.folder)
        path.write_text(text)

    def run_worker(self, source, pin=PRODUCTION):
        script = self.checks / "probe.py"
        self.write(script, WORKER + source)
        self.write(self.checks / "launch.py", """
import argparse
import sys
import check_common

check_common.GOLDEN_CODE_COMMIT = sys.argv[2]
args = argparse.Namespace(write_golden=True, output_dir=None)
raise SystemExit(check_common.run_golden(["probe.npz"], ["probe.py", sys.argv[1]], args))
""")
        result = self.checks / "data/golden/probe.npz"
        result.resolve().relative_to(self.folder)
        subprocess.run([self.python, self.checks / "launch.py", self.folder, pin], cwd=self.repo, env=self.env, check=True)
        with np.load(result) as data:
            self.assertEqual(data["value"], 17)

    def commit(self, message):
        for command in (["add", "scripts/checks", "packages"],
                        ["-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", message]):
            self.repo.resolve().relative_to(self.folder)
            subprocess.run(["git", *command], cwd=self.repo, env=self.env, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, env=self.env, text=True).strip()

    def test_current_checks(self):
        pipe = self.checks / "scratch/pipe"
        for path in (pipe.parent, self.checks / "golden"):
            path.resolve().relative_to(self.folder)
            path.mkdir()
        pipe.resolve().relative_to(self.folder)
        os.mkfifo(pipe)
        self.env["TMPDIR"] = str(pipe.parent)
        demo = "data/demos/PutPotOnCooktop/human_source"
        for name in ("golden/support.py", "removed.py", f"{demo}/current", f"{demo}/removed"):
            self.write(self.checks / name, "raise RuntimeError('Loaded a pinned check')")
        self.write(self.repo / "packages/revision", "10")
        pin = self.commit("Pin older checks")
        self.write(self.repo / "packages/revision", "20")
        self.commit("Change production code")
        for name in ("removed.py", f"{demo}/removed"):
            path = self.checks / name
            path.resolve().relative_to(self.folder)
            path.unlink()
        self.write(self.checks / "removed.bak", "ignored")
        self.write(self.checks / "golden/support.py", "value = 1")
        self.write(self.checks / demo / "current", "6")
        self.run_worker("""
from check_yam_demos import Demo
from golden import support

Path(support.__file__).resolve().relative_to(root)
demo = Demo.PutPotOnCooktop.source.resolve()
demo.relative_to(root)
checks = root / "scripts/checks"
if extra := [*checks.rglob("removed*"), *checks.glob("data/golden/*"), *checks.glob("scratch/*")]:
    raise RuntimeError(f"Found unexpected files: {extra}")
values = (root / "packages/revision", demo / "current")
np.savez(output / "probe.npz", value=support.value + sum(int(path.read_text()) for path in values))
""", pin)

    def test_pinned_imports(self):
        self.env["TMPDIR"] = self.enterContext(tempfile.TemporaryDirectory(dir=self.folder, prefix="worker:#\n"))
        runtime = self.repo / ".venv"
        runtime.resolve().relative_to(self.folder)
        venv.EnvBuilder(symlinks=True).create(runtime)
        self.python = runtime / "bin/python"
        dependencies = Path(site.getsitepackages([str(runtime)])[0])
        shared = Path(site.getsitepackages([str(self.repo / "packages/robot_control/.venv")])[0])
        self.write(dependencies / "locked.pth", "\n".join([
            f"import site; site.addsitedir({str(shared)!r})", *site.getsitepackages()]))
        project = self.repo / "packages/simscale_teleop"
        project.resolve().relative_to(self.folder)
        shared.resolve().relative_to(self.folder)
        subprocess.run(["uv", "pip", "install", "--offline", "--no-cache", "--no-deps", "--no-build-isolation",
                        "--python", self.python, "--target", shared, "-q", "-e", project], cwd=self.repo, env=self.env, check=True)
        sources = [str(repo / name) for repo in (self.repo, ROOT)
                   for name in ("", "scripts", "packages/joylo/scripts", "packages/simscale_teleop/simscale_teleop")]
        mixed = project / "simscale_teleop/extra-1.dist-info"
        mixed.resolve().relative_to(self.folder)
        mixed.mkdir()
        self.write(self.folder / "outside_dependency.py", f"sources = {sources!r}")
        self.write(shared / "outside.pth", "import site; site.addpackage(sitedir=sitedir, name='extra.paths', known_paths=None)")
        self.write(shared / "extra.paths", "\n".join([
            str(self.folder), *sources, f"import sys; sys.dependency_file = fullname; sys.path.append({sources[1]!r})",
            "import importlib.util; sys.startup_alias = importlib.util.find_spec('feedback')",
            "import importlib.util; sys.optional_project = importlib.util.find_spec('simscale_teleop.live_only')",
            "import sys; sys.path.append('packages/joylo/scripts')"]))
        metadata = dependencies / "simscale_control-1.dist-info"
        for path in (metadata, dependencies / "joylo"):
            path.resolve().relative_to(self.folder)
            path.mkdir()
        self.write(shared / "installed_dependency.py", "")
        self.write(metadata / "METADATA", "Name: simscale-control\nVersion: 1\n")
        self.write(metadata / "RECORD", "control_hook.pth,,\n")
        self.write(dependencies / "control_hook.pth", "import sys; sys.live_hook = True\n")
        self.write(self.repo / "packages/simscale_teleop/simscale_teleop/live_only.py", "value = 1")
        subprocess.run([self.python, "-I", "-c", "import simscale_teleop.live_only"], cwd=self.repo, env=self.env, check=True)
        self.env["PYTHONEXECUTABLE"] = str(self.python)
        self.env["PATH"] = str(self.python.parent) + os.pathsep + self.env["PATH"]
        self.env["PYTHONPATH"] = os.pathsep.join(map(str, (self.repo, self.repo / "packages/robot_control")))
        child = "from pathlib import Path\nimport sys\nroot = Path(sys.argv[1])\n" + IMPORTS
        probe = IMPORTS + f"""
live = Path(sys.argv[1]) / "current"
os.chdir(live)
from importlib import invalidate_caches
invalidate_caches()
spec = find_spec("launch_joylo")
if spec and Path(spec.origin).resolve().is_relative_to(live):
    raise RuntimeError(f"Resolved live JoyLo script after chdir: {{spec.origin}}")
env = dict(os.environ, PYTHONPATH=str(live))
for python in (sys.executable, "python", "python3", "python3.12"):
    for flags in ([], ["-I"], ["-E"]):
        subprocess.run([python, *flags, "-c", {child!r}, root], check=True, cwd=live, env=env)
np.savez(output / "probe.npz", value=17)
"""
        record, = shared.glob("simscale_teleop-*.dist-info/RECORD")
        for recorded in (True, False):
            with self.subTest(editable_record=recorded):
                if not recorded:
                    record.resolve().relative_to(self.folder)
                    record.unlink()
                    marker = project / "pyproject.toml"
                    marker.resolve().relative_to(self.folder)
                    marker.unlink()
                self.run_worker(probe)

    def test_parent_imports(self):
        subprocess.run([self.python, __file__, "--probe", self.folder], cwd=self.repo, env=self.env, check=True)

    def test_imported_mimic_metadata(self):
        with patch.object(sys, "path", [str(ROOT / "scripts/checks"), *sys.path]):
            from check_yam_mimic import check_metadata

        recording = self.folder / "recording.hdf5"
        recording.resolve().relative_to(self.folder)
        with h5py.File(recording, "w") as file:
            file.attrs["format_version"] = 1
            data = file.create_group("data")
            data.attrs["env_args"] = '{"env_name":"","type":2}'
            data.attrs["ASSETS_INSTANCE_PATHS"] = "{}"
            data.attrs["total"] = 0
        with h5py.File(recording) as file:
            check_metadata(file, recording)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        parent_imports()
    else:
        unittest.main()

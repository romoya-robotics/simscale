import argparse
import errno
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from test_script_cli import PRODUCTION, ROOT, offline

if __name__ == "__main__":
    import check_common

NAMES = ("first.npz", "new.npz", "second.npz", "another.npz", "last.npz")
ORIGINALS = NAMES[::2]
WORKER = """
import os
import shutil
import sys
from pathlib import Path

import check_common

folder = Path(os.environ["TMPDIR"]).resolve()
output = Path(sys.argv[-1]).resolve()
output.relative_to(folder)
shutil.copytree(folder / "outputs", output)
print("worker", Path(check_common.__file__).resolve().relative_to(Path.cwd()))
"""


class Scenario(Enum):
    PUBLISH = auto()
    EDIT = auto()
    REVERT = auto()
    DENY_DESTINATION = auto()
    FAIL_REPLACEMENT = auto()
    FAIL_ROLLBACK = auto()
    FAIL_REMOVAL = auto()
    FAIL_CLEANUP = auto()


FAILED_REPLACEMENTS = (Scenario.FAIL_REPLACEMENT, Scenario.FAIL_ROLLBACK, Scenario.FAIL_REMOVAL)


def files(directory):
    contents = {}
    for path in directory.iterdir():
        if path.is_symlink():
            raise AssertionError(f"Unexpected symbolic link: {path}")
        if path.is_file():
            contents[path.name] = path.read_bytes()
    return MappingProxyType(contents)


def modes(directory):
    return {path.name: path.stat().st_mode for path in directory.iterdir() if path.is_file()}


def locked(directory, mode):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)


def probe():
    folder = Path(os.environ["TMPDIR"]).resolve()
    if folder.parent != ROOT or Path.cwd() != folder / "current":
        raise ValueError(f"Unexpected test checkout: {Path.cwd()}")
    scenario = Scenario[sys.argv[1]]
    parser = argparse.ArgumentParser()
    check_common.add_check_args(parser)
    args = parser.parse_args(sys.argv[2:])
    golden = check_common.GOLDEN_DIR
    golden.resolve().relative_to(folder)
    pending = golden / ".pending"
    source = Path.cwd() / "simscale/__init__.py"
    original_source = source.read_bytes()
    originals = files(golden)
    replace = os.replace
    remove = shutil.rmtree
    unlink = Path.unlink
    published = set()

    def checked_path(path):
        path = Path(path)
        path.parent.resolve().relative_to(folder)
        path.resolve().relative_to(folder)
        return path

    def replace_file(src, dst):
        checked_path(src)
        target = checked_path(dst)
        if target.parent != golden:
            return replace(src, dst)
        if not locked(golden, fcntl.LOCK_SH):
            raise RuntimeError(f"Unlocked replacement: {target}")
        if not published and set(originals.values()) <= set(files(pending).values()):
            print("backups ready")
        if target.name in published:
            if scenario is Scenario.FAIL_ROLLBACK:
                raise PermissionError("injected rollback failure")
            replace(src, dst)
            print("rolled back", target.name)
            return
        if target.name == NAMES[-1] and scenario in FAILED_REPLACEMENTS:
            raise PermissionError("injected replacement failure")
        if scenario is Scenario.REVERT and len(published) == 1:
            source.resolve().relative_to(folder)
            source.write_bytes(original_source)
            print("reverted")
        replace(src, dst)
        published.add(target.name)
        print("published", target.name)
        if (scenario is Scenario.EDIT and len(published) == len(NAMES)
                or scenario is Scenario.REVERT and len(published) == 1):
            source.resolve().relative_to(folder)
            source.write_bytes(original_source + b"\n")

    def remove_file(path, *args, **kwargs):
        target = checked_path(path)
        if target == golden / NAMES[1] and scenario is Scenario.FAIL_REMOVAL:
            raise PermissionError(errno.EACCES, "injected removal failure", str(path))
        unlink(path, *args, **kwargs)
        if target.parent == golden:
            print("rolled back", target.name)

    def remove_tree(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None:
            raise ValueError(f"Unsupported directory descriptor for {path}")
        if checked_path(path) != pending:
            return remove(path, *args, **kwargs)
        if scenario is Scenario.FAIL_CLEANUP:
            with patch.object(os, "rmdir", side_effect=PermissionError(errno.EACCES, "injected cleanup failure")):
                return remove(path, *args, **kwargs)
        remove(path, *args, **kwargs)
        if not pending.exists() and locked(golden, fcntl.LOCK_SH):
            print("removed while locked")

    try:
        with (patch.object(os, "replace", replace_file), patch.object(Path, "unlink", remove_file),
              patch.object(shutil, "rmtree", remove_tree)):
            return check_common.run_golden(NAMES, ["worker.py"], args)
    finally:
        if locked(golden, fcntl.LOCK_EX):
            raise RuntimeError("Directory still locked after publication")
        print("unlocked")
        if pending.exists():
            for write in (False, True):
                golden.resolve().relative_to(folder)
                try:
                    with check_common.golden_files(write):
                        raise RuntimeError(f"Unfinished update allowed access with write={write}")
                except check_common.CheckFailed:
                    print("refused", write)


@dataclass(frozen=True)
class Publication:
    stdout: str
    stderr: str
    before: MappingProxyType[str, bytes]
    expected: MappingProxyType[str, bytes]
    after: MappingProxyType[str, bytes]
    entries: frozenset[str]
    pending: Path
    backups: tuple[bytes, ...]


class GoldenRollbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.publications = {}
        cls.addClassCleanup(cls.publications.clear)

    def publish(self, scenario):
        if scenario in self.publications:
            return self.publications[scenario]
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT))).resolve()

        def safe(path):
            path.resolve().relative_to(folder)
            return path

        env = offline(folder)
        repo = folder / "current"
        subprocess.run(["git", "clone", "-qn", "--shared", ROOT, safe(repo)],
                       env=dict(env, GIT_ALLOW_PROTOCOL="file"), check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", PRODUCTION], cwd=safe(repo), env=env, check=True)
        checks = repo / "scripts/checks"
        self.golden = checks / "data/golden"
        pending = self.golden / ".pending"
        safe(self.golden).mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/checks/check_common.py", safe(checks / "check_common.py"))
        safe(checks / "worker.py").write_text(WORKER)
        outputs = folder / "outputs"
        safe(outputs).mkdir()
        for index, name in enumerate(NAMES):
            np.savez(safe(outputs / name), value=index)
            if name in ORIGINALS:
                np.savez(safe(self.golden / name), value=10 + index)
        safe(self.golden / NAMES[0]).chmod(0o700)
        if scenario is Scenario.DENY_DESTINATION:
            safe(self.golden / NAMES[-1]).chmod(0o444)
        before, original_modes, expected = files(self.golden), modes(self.golden), files(outputs)
        result = subprocess.run([sys.executable, __file__, scenario.name, "--write-golden"],
                                cwd=safe(repo), env=dict(env, PYTHONPATH="scripts/checks"), text=True, capture_output=True)
        self.assertIn("worker scripts/checks/check_common.py", result.stdout, result.stderr)
        self.assertIn("unlocked", result.stdout, result.stderr)
        success = scenario in (Scenario.PUBLISH, Scenario.REVERT)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        replaced = [line.split()[1] for line in result.stdout.splitlines() if line.startswith("published ")]
        order = NAMES[:-1] if scenario in FAILED_REPLACEMENTS else NAMES
        self.assertEqual(replaced, [] if scenario is Scenario.DENY_DESTINATION else list(order), result.stderr)
        if scenario in (Scenario.EDIT, Scenario.FAIL_REPLACEMENT):
            self.assertEqual(modes(self.golden), original_modes)
            rolled_back = [line.removeprefix("rolled back ") for line in result.stdout.splitlines()
                           if line.startswith("rolled back ")]
            self.assertEqual(rolled_back, replaced[::-1], result.stderr)
        if scenario in (Scenario.FAIL_ROLLBACK, Scenario.FAIL_REMOVAL, Scenario.FAIL_CLEANUP):
            self.assertIn("refused False", result.stdout)
            self.assertIn("refused True", result.stdout)
        else:
            self.assertFalse(pending.exists())
        entries = frozenset(path.name for path in self.golden.iterdir())
        backups = tuple(files(pending).values()) if pending.exists() else ()
        self.publications[scenario] = Publication(result.stdout, result.stderr, before, expected,
                                                  files(self.golden), entries, pending, backups)
        return self.publications[scenario]

    def test_change_after_replace(self):
        result = self.publish(Scenario.EDIT)
        self.assertIn("simscale/__init__.py", result.stderr)
        self.assertIn("removed while locked", result.stdout)
        self.assertEqual(result.after, result.before)

    def test_reverted_edit(self):
        result = self.publish(Scenario.REVERT)
        self.assertIn("reverted", result.stdout)
        self.assertEqual(result.after, result.expected)

    def test_restore_replaced_files(self):
        result = self.publish(Scenario.FAIL_REPLACEMENT)
        self.assertIn("injected replacement failure", result.stderr)
        self.assertEqual(result.after, result.before)

    def test_remove_new_files(self):
        for scenario in (Scenario.FAIL_REPLACEMENT, Scenario.EDIT):
            with self.subTest(scenario=scenario):
                self.assertEqual(self.publish(scenario).entries, set(ORIGINALS))

    def test_failed_rollback(self):
        result = self.publish(Scenario.FAIL_ROLLBACK)
        self.assertIn("injected rollback failure", result.stderr)
        self.assertIn(str(result.pending), result.stderr)
        for name in ORIGINALS:
            self.assertIn(result.before[name], result.backups)

    def test_failed_rollback_removal(self):
        result = self.publish(Scenario.FAIL_REMOVAL)
        self.assertIn("injected removal failure", result.stderr)
        self.assertIn(str(result.pending), result.stderr)
        self.assertIn(result.before[NAMES[-1]], result.backups)
        for name in ORIGINALS[:-1]:
            self.assertTrue(result.after[name] == result.before[name] or result.before[name] in result.backups, name)

    def test_backups_before_replace(self):
        result = self.publish(Scenario.PUBLISH)
        self.assertIn("backups ready", result.stdout)
        self.assertEqual(result.after, result.expected)

    def test_remove_own_pending(self):
        for scenario in (Scenario.PUBLISH, Scenario.DENY_DESTINATION, Scenario.FAIL_REPLACEMENT):
            with self.subTest(scenario=scenario):
                result = self.publish(scenario)
                self.assertIn("removed while locked", result.stdout)
                self.assertEqual(result.after, result.expected if scenario is Scenario.PUBLISH else result.before)

    def test_failed_pending_removal(self):
        result = self.publish(Scenario.FAIL_CLEANUP)
        self.assertIn("injected cleanup failure", result.stderr)
        self.assertEqual(result.after, result.expected)


if __name__ == "__main__":
    raise SystemExit(probe())

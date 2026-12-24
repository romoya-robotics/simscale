import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import h5py
import numpy as np

from scripts.checks import check_common
from test_script_cli import PRODUCTION, ROOT, offline


PROBE = """
import argparse
import os
import shutil
import sys
from pathlib import Path

import check_common

folder = Path(os.environ["TMPDIR"]).resolve()
root = check_common.REPO_ROOT
root.relative_to(folder)
parser = argparse.ArgumentParser()
check_common.add_check_args(parser)
args = parser.parse_args()
if args.write_golden:
    def observe(event, details):
        if event == "os.rename" and Path(details[1]).parent == check_common.GOLDEN_DIR:
            print("REPLACE", details[1], flush=True)

    def access(path, mode, **kwargs):
        if path == check_common.GOLDEN_DIR / "last.npz" and mode == os.W_OK:
            return os.environ["GOLDEN_TEST_ACCESS"] == "allow"
        return original_access(path, mode, **kwargs)

    sys.addaudithook(observe)
    if "GOLDEN_TEST_ACCESS" in os.environ:
        original_access = os.access
        os.access = access
    names = ("first.npz", "recording.hdf5", "last.npz")
    raise SystemExit(check_common.run_golden(names, sys.argv[:1], args))

print("START", Path(check_common.__file__).resolve().relative_to(root), flush=True)
args.output_dir.resolve().relative_to(folder)
shutil.copytree(folder / "outputs", args.output_dir)
if "GOLDEN_TEST_EDIT" in os.environ:
    source = folder / "current/scripts/download_data.py"
    source.resolve().relative_to(folder)
    source.write_text("changed")
print("DONE", flush=True)
"""


def snapshot(directory):
    entries = {}
    for path in directory.iterdir():
        mode = path.lstat().st_mode
        data = None
        if stat.S_ISREG(mode):
            data = path.read_bytes()
        elif stat.S_ISLNK(mode):
            data = path.readlink()
        entries[path.name] = mode, data
    return entries


class GoldenPublicationTest(unittest.TestCase):
    def safe(self, path):
        path.resolve().relative_to(self.folder)
        return path

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT))).resolve()
        self.repo = self.folder / "current"
        self.env = offline(self.folder)
        subprocess.run(["git", "clone", "-qn", "--shared", ROOT, self.safe(self.repo)],
                       env=dict(self.env, GIT_ALLOW_PROTOCOL="file"), check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", PRODUCTION],
                       cwd=self.safe(self.repo), env=self.env, check=True)
        checks = self.repo / "scripts/checks"
        self.golden = checks / "data/golden"
        self.safe(self.golden).mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/checks/check_common.py", self.safe(checks / "check_common.py"))
        self.script = checks / "probe.py"
        self.safe(self.script).write_text(PROBE)
        self.safe(self.golden / "first.npz").write_bytes(b"old")
        self.outputs = self.folder / "outputs"
        self.safe(self.outputs).mkdir()
        np.savez(self.safe(self.outputs / "first.npz"), value=17)
        np.savez(self.safe(self.outputs / "last.npz"), value=np.arange(1000))
        with h5py.File(self.safe(self.outputs / "recording.hdf5"), "w") as recording:
            recording["data/values"] = [1.5]

    def publish(self, **env):
        self.safe(self.golden)
        return subprocess.run([sys.executable, self.script, "--write-golden"], cwd=self.repo,
                              env=dict(self.env, **env), text=True, capture_output=True)

    def write_members(self, members):
        path = self.outputs / "last.npz"
        with zipfile.ZipFile(self.safe(path), "w", zipfile.ZIP_DEFLATED) as archive:
            archive.comment = b"run 7"
            for name, value in members:
                with archive.open(name, "w") as stream:
                    np.save(stream, value, allow_pickle=False)
        return path

    def assert_refused(self, *, launched=True, **env):
        before = snapshot(self.golden)
        result = self.publish(**env)
        self.assertEqual("START scripts/checks/check_common.py" in result.stdout, launched, result.stderr)
        self.assertEqual("DONE" in result.stdout, launched, result.stderr)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("REPLACE", result.stdout)
        self.assertEqual(snapshot(self.golden), before)
        return result.stderr

    def test_change_before_launch(self):
        self.safe(self.repo / "simscale/__init__.py").write_text("changed")
        self.assertIn("simscale/__init__.py", self.assert_refused(launched=False))

    def test_publish_missing_and_existing(self):
        path = self.write_members((("value", 12), ("value.npy.npy", 17)))
        arrays = check_common.read_arrays(path)
        self.assertEqual(set(arrays), {"value", "value.npy"})
        self.assertEqual(arrays["value"], 12)
        self.assertEqual(arrays["value.npy"], 17)
        result = self.publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("START scripts/checks/check_common.py", result.stdout)
        self.assertIn("DONE", result.stdout)
        replaced = [Path(line.removeprefix("REPLACE ")).name for line in result.stdout.splitlines()
                    if line.startswith("REPLACE ")]
        self.assertCountEqual(replaced, ("first.npz", "recording.hdf5", "last.npz"))
        self.assertEqual(snapshot(self.golden), snapshot(self.outputs))

    def test_change_after_worker(self):
        self.assertIn("scripts/download_data.py", self.assert_refused(GOLDEN_TEST_EDIT="yes"))

    def test_invalid_destinations(self):
        dest = self.golden / "last.npz"
        for kind in ("link", "dangling", "directory", "fifo", "read-only", "denied"):
            with self.subTest(kind=kind):
                if kind == "link":
                    self.safe(dest).symlink_to(self.golden / "first.npz")
                elif kind == "dangling":
                    self.safe(dest).symlink_to(self.folder / "missing")
                elif kind == "directory":
                    self.safe(dest).mkdir()
                elif kind == "fifo":
                    os.mkfifo(self.safe(dest))
                else:
                    self.safe(dest).write_bytes(b"existing")
                    if kind == "read-only":
                        self.safe(dest).chmod(0o444)
                try:
                    self.assert_refused(GOLDEN_TEST_ACCESS="deny" if kind == "denied" else "allow")
                finally:
                    self.safe(dest).rename(self.safe(self.folder / kind))

    def test_invalid_worker_outputs(self):
        for name in ("recording.hdf5", "last.npz"):
            target = self.outputs / name
            original = target.read_bytes()
            for kind in ("missing", "malformed", "nonfinite float", "nonfinite complex"):
                with self.subTest(name=name, kind=kind):
                    if kind == "missing":
                        self.safe(target).unlink()
                    elif kind == "malformed":
                        self.safe(target).write_bytes(original[:16])
                    else:
                        value = np.nan if kind == "nonfinite float" else complex(1, np.inf)
                        if target.suffix == ".npz":
                            np.savez(self.safe(target), data=[1, value])
                        else:
                            with h5py.File(self.safe(target), "w") as recording:
                                recording["data/first"] = [1.5]
                                recording["data/values"] = [1, value]
                    try:
                        self.assert_refused()
                    finally:
                        self.safe(target).write_bytes(original)
        last = self.outputs / "last.npz"
        single = self.folder / "single.npy"
        np.save(self.safe(single), [1.5])
        archive = last.read_bytes()
        packed = self.write_members([("value", 1)]).read_bytes()
        for kind, contents in (("empty", b""), ("truncated NPZ", archive[:16]),
                               ("single NPY", single.read_bytes()),
                               ("prefixed NPZ", b"recording result\n" + archive),
                               ("two archives", archive * 2),
                               ("empty archive after an archive", archive + b"PK\5\6" + bytes(18)),
                               ("array after an archive", archive + single.read_bytes()),
                               ("damaged header", archive.replace(b"), }", b"),  ")),
                               ("damaged compression", packed[:35] + b"\xff" + packed[36:]),
                               ("truncated comment", packed[:-1])):
            with self.subTest(kind=kind):
                self.safe(last).write_bytes(contents)
                self.assertIn("last.npz: expected an NPZ archive", self.assert_refused().splitlines()[-1])
        with self.subTest(kind="object array"):
            np.savez(self.safe(last), value=[None])
            self.assertIn("last.npz: expected an NPZ archive", self.assert_refused())
        with self.subTest(kind="duplicate array key"):
            self.write_members((("value", 12), ("value.npy", 17)))
            self.assert_refused()
        with self.subTest(kind="overlapping keys"):
            np.savez(self.safe(last), **{"value": 1, "value.npy": np.nan})
            self.assert_refused()
        with self.subTest(kind="malformed array"):
            np.savez(self.safe(last), value=1)
            with zipfile.ZipFile(self.safe(last), "a") as archive:
                archive.writestr("broken.npy", b"invalid array")
            self.assertIn("last.npz: expected an NPZ archive", self.assert_refused())
        with self.subTest(kind="two arrays in one member"):
            with zipfile.ZipFile(self.safe(last), "w") as archive:
                with archive.open("values.npy", "w") as stream:
                    np.save(stream, [1.5], allow_pickle=False)
                    np.save(stream, [2.5], allow_pickle=False)
            self.assertIn("values.npy", self.assert_refused())

    def test_invalid_worker_outputs_in_records(self):
        samples = np.zeros(2, dtype=[("id", "i4"), ("pose", [("xyz", "f8", 3), ("angle", "c16")])])
        last = self.outputs / "last.npz"
        recording = self.outputs / "recording.hdf5"
        np.savez(self.safe(last), samples=samples)
        with h5py.File(self.safe(recording), "w") as file:
            file["samples"] = samples
            file["done"] = [True, False]
            file["count"] = np.array(1, ">i4")
            file["swapped"] = np.zeros(2, {"names": ["a", "b"], "formats": ["f4", "f4"], "offsets": [4, 0]})
        result = self.publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(snapshot(self.golden), snapshot(self.outputs))

        with self.subTest(kind="NPZ record"):
            samples["pose"]["xyz"][1, 2] = np.nan
            np.savez(self.safe(last), samples=samples)
            self.assert_refused()
        samples["pose"]["xyz"][1, 2] = 0
        np.savez(self.safe(last), samples=samples)
        with self.subTest(kind="HDF5 record"):
            samples["pose"]["angle"][1] = complex(1, np.inf)
            with h5py.File(self.safe(recording), "r+") as file:
                file["samples"][:] = samples
            self.assert_refused()
        short = h5py.h5t.STD_U16LE.copy()
        short.set_precision(10)
        state = h5py.enum_dtype({"IDLE": 0, "RUN": 1})
        for kind, dtype in (("10-bit integer", short), ("array", np.dtype(("f4", 2))), ("enum", state),
                            ("record with an enum", np.dtype([("state", state)])), ("text", h5py.string_dtype("utf-8", 5)),
                            ("rows", h5py.vlen_dtype(np.dtype("f8"))), ("reference", h5py.ref_dtype), ("null", None)):
            with self.subTest(kind=kind):
                with h5py.File(self.safe(recording), "w") as file:
                    if dtype is None:
                        file["values"] = h5py.Empty("f4")
                    else:
                        stored = dtype if dtype is short else h5py.h5t.py_create(dtype, logical=True)
                        h5py.h5d.create(file.id, b"values", stored, h5py.h5s.create_simple((1,)))
                self.assertIn("recording.hdf5:/values", self.assert_refused())
        source = self.outputs / "source.hdf5"
        with h5py.File(self.safe(source), "w") as file:
            file["values"] = [1.5]
        layout = h5py.VirtualLayout((1,), "f8")
        layout[:] = h5py.VirtualSource(source, "values", (1,))
        for kind, add in (("external link", lambda file: file.update(values=h5py.ExternalLink(source, "values"))),
                          ("soft link", lambda file: file.update(values=h5py.SoftLink("/other"))),
                          ("virtual", lambda file: file.create_virtual_dataset("values", layout)),
                          ("named type", lambda file: file.update(values=np.dtype("f8"))),
                          ("external storage", lambda file: file.create_dataset("values", (1,), "f8", external=source)),
                          ("missing storage", lambda file: file.create_dataset("values", (1,), "f8", external="missing"))):
            with self.subTest(kind=kind):
                with h5py.File(self.safe(recording), "w") as file:
                    file["other"] = [1.5]
                    add(file)
                self.assertRegex(self.assert_refused(), "recording.hdf5:/.*values")

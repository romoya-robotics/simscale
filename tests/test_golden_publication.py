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
            for name, contents in members:
                with archive.open(name, "w", force_zip64=True) as stream:
                    stream.write(contents)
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

    def test_zero_width_records(self):
        path = self.outputs / "last.npz"
        for save in (np.savez, np.savez_compressed):
            for order in ("C", "F"):
                with self.subTest(save=save.__name__, order=order):
                    records = np.zeros((4, 2), dtype="V0", order=order)
                    save(self.safe(path), records=records)
                    actual = check_common.read_arrays(path)["records"]
                    self.assertEqual((actual.shape, actual.dtype), (records.shape, records.dtype))

    def test_record_layouts(self):
        path = self.outputs / "last.npz"
        for save in (np.savez, np.savez_compressed):
            for order in ("C", "F"):
                with self.subTest(save=save.__name__, order=order):
                    records = np.zeros((4, 2), dtype="V0", order=order)
                    dtype = np.dtype({"names": ["id"], "formats": ["u1"], "itemsize": 4})
                    padded = np.ndarray((2, 3), dtype, bytes(range(24)), order=order)
                    save(self.safe(path), records=records, padded=padded)
                    arrays = check_common.read_arrays(path)
                    self.assertEqual((arrays["records"].shape, arrays["records"].dtype), (records.shape, records.dtype))
                    rows = padded.view("V4").copy("C")
                    expected = {"records": records, "padded": rows.view(dtype)}
                    self.assertEqual(check_common.compare_arrays(path.name, arrays, expected), [])
                    expected["padded"].view("u1")[0, 1] = 0
                    self.assertEqual([d.values for d in check_common.compare_arrays(path.name, arrays, expected)], [1])

    def test_publish_missing_and_existing(self):
        path = self.outputs / "last.npz"
        np.savez_compressed(self.safe(path), **{"value": 12, "value.npy": 17})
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
        array = single.read_bytes()
        packed = self.write_members([("value.npy", array)]).read_bytes()
        self.assertEqual(check_common.read_arrays(last), {"value": 1.5})
        for kind, contents in (("empty", b""), ("truncated NPZ", archive[:16]),
                               ("single NPY", array),
                               ("prefixed NPZ", b"recording result\n" + archive),
                               ("two archives", archive * 2),
                               ("empty archive after an archive", archive + b"PK\5\6" + bytes(18)),
                               ("array after an archive", archive + array),
                               ("truncated comment", archive[:-2] + b"\2\0c"),
                               ("short extra field", archive[:41] + b"\x11" + archive[42:]),
                               ("damaged compression", packed[:59] + b"\xff" + packed[60:])):
            with self.subTest(kind=kind):
                self.safe(last).write_bytes(contents)
                self.assertIn("last.npz: expected an NPZ archive", self.assert_refused().splitlines()[-1])
        with self.subTest(kind="object array"):
            np.savez(self.safe(last), value=[None])
            self.assertIn("last.npz: expected an NPZ archive", self.assert_refused())
        with self.subTest(kind="overlapping keys"):
            np.savez(self.safe(last), **{"value": 1, "value.npy": np.nan})
            self.assert_refused()
        with self.subTest(kind="malformed array"):
            np.savez(self.safe(last), value=1)
            with zipfile.ZipFile(self.safe(last), "a") as archive:
                archive.writestr(zipfile.ZipInfo("broken.npy"), b"invalid array")
            self.assertIn("last.npz: expected an NPZ archive", self.assert_refused())
        for kind, members in (("duplicate array key", [("value.npy", array)] * 2),
                              ("name without a suffix", [("value", array)]), ("reserved name", [("file.npy", array)]),
                              ("another spelling of the type", [("value.npy", array.replace(b"<f8", b"=f8"))]),
                              ("malformed member", [("value.npy", b"invalid array")]),
                              ("damaged header", [("value.npy", array.replace(b"), }", b"),  "))])):
            with self.subTest(kind=kind):
                self.write_members(members)
                self.assertIn("last.npz: expected an NPZ archive", self.assert_refused())
        with self.subTest(kind="repeated array in one member"):
            self.write_members([("values.npy", array * 2)])
            self.assertIn("values.npy", self.assert_refused())
        with self.subTest(kind="two arrays in one member"):
            with zipfile.ZipFile(self.safe(last), "w") as archive:
                with archive.open("values.npy", "w") as stream:
                    np.save(stream, [1.5], allow_pickle=False)
                    np.save(stream, [2.5], allow_pickle=False)
            self.assertIn("values.npy", self.assert_refused())

    def test_golden_archives_are_readable(self):
        self.assertTrue([check_common.read_arrays(path) for path in check_common.GOLDEN_DIR.glob("*.npz")])

    def test_invalid_worker_outputs_at_every_byte(self):
        path = self.outputs / "last.npz"
        record = np.frombuffer(bytes(range(32)), np.dtype([("id", "i1"), ("value", "f8")], align=True))
        for save in (np.savez, np.savez_compressed):
            save(self.safe(path), record=record, grid=np.asfortranarray(np.arange(6.0).reshape(2, 3)))
            contents = path.read_bytes()
            self.assertEqual(check_common.read_arrays(path)["record"].tobytes(), record.tobytes())
            for i, byte in enumerate(contents):
                for damage in (bytes([byte ^ 1]), b"", bytes([byte, 0])):
                    self.safe(path).write_bytes(contents[:i] + damage + contents[i + 1:])
                    with self.subTest(writer=save.__name__, i=i, damage=damage), self.assertRaises(check_common.CheckFailed):
                        check_common.read_arrays(path)

    def test_invalid_worker_outputs_in_records(self):
        samples = np.zeros(2, dtype=[("id", "i4"), ("pose", [("xyz", "f8", 3), ("angle", "c16")])])
        last = self.outputs / "last.npz"
        recording = self.outputs / "recording.hdf5"
        np.savez(self.safe(last), samples=samples)
        with h5py.File(self.safe(recording), "w") as file:
            file["samples"] = samples
            rows = file.create_dataset("rows", (2,), dtype=h5py.vlen_dtype(np.dtype("f8")))
            rows[0] = [1.0]
            rows[1] = [2.0, 3.0]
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
        with self.subTest(kind="HDF5 variable-length array"):
            with h5py.File(self.safe(recording), "r+") as file:
                del file["samples"]
                file["rows"][1] = [2.0, np.inf]
            self.assert_refused()

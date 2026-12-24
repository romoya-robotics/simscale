import argparse
import fcntl
import io
import os
import subprocess
import sys
import tempfile
import unittest
import zlib
from contextlib import nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from scripts.checks import check_common
from simscale.datasets.metadata import read_asset_paths


def write_fixture(root, path, text):
    (root / path.parent.resolve().relative_to(root)).mkdir(parents=True, exist_ok=True)
    (root / path.resolve().relative_to(root)).write_text(text)


class ComparisonTest(unittest.TestCase):
    def set_up_golden_repo(self, repo):
        self.enterContext(patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}, clear=True))

        def git(*args):
            self.assertTrue((repo / ".git").resolve().is_relative_to(repo.resolve()))
            return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

        git("init", "-q", "--template=")
        for name, text in (("simscale/config", "4"), ("packages/config", "3"), ("objects/asset", ""),
                           ("simscale/__init__.py", ""), ("packages/__init__.py", ""), ("scripts/tool.py", "")):
            write_fixture(repo.resolve(), repo / name, text)
        git("add", ".")
        self.enterContext(patch.object(check_common, "GOLDEN_CODE_COMMIT", git("write-tree")))
        git("replace", ":simscale/config", ":packages/config")
        git("replace", git("write-tree", "--prefix=simscale/"), git("write-tree", "--prefix=packages/"))
        self.enterContext(patch.object(check_common, "REPO_ROOT", repo))
        return self.enterContext(patch.object(check_common, "GOLDEN_DIR", repo / "scripts/checks/data/golden"))

    def test_equal_inputs_give_no_difference(self):
        arrays = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.int64(4)}
        self.assertEqual(check_common.compare_arrays("file", arrays, {k: v.copy() for k, v in arrays.items()}), [])

    def test_npz_record_padding_is_ignored(self):
        sample, gap = np.dtype("i1, f8", align=True), np.dtype({"names": [], "formats": [], "itemsize": 16})
        records = (np.frombuffer(bytes([5, n, *bytes(29), n]), sample) for n in (0, 1))
        x, y = ({"a": r.view([("samples", sample, 2)]), "id": r[["f0"]], "gap": r.view(gap)} for r in records)
        self.assertEqual([d.message.split(": ")[0] for d in check_common.compare_arrays("file.npz", x, y)], ["file.npz:a.samples.f1[0, 1]"])

    def test_npz_stored_record_bytes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "records.npz"
        dtype = np.dtype("i1,i2", align=True)
        for save in (np.savez, np.savez_compressed):
            for shape, offset, index in (((), 0, "[]"), ((2, 3), 8, "[0, 1]")):
                raw = bytearray(range(24 if shape else 4))
                records = np.frombuffer(raw, dtype).reshape(shape, order="F")
                path.resolve().relative_to(root)
                save(path, records=records)
                first = check_common.read_arrays(path)
                with self.subTest(save=save, shape=shape):
                    self.assertEqual(first["records"].tobytes(order="F"), bytes(raw))
                    self.assertEqual(check_common.compare_arrays(path.name, first, check_common.read_arrays(path)), [])
                for byte in (offset + 1, offset):
                    with self.subTest(save=save, shape=shape, byte=byte):
                        raw[byte] ^= 1
                        path.resolve().relative_to(root)
                        save(path, records=records)
                        raw[byte] ^= 1
                        found = check_common.compare_arrays(path.name, first, check_common.read_arrays(path))
                        self.assertEqual([diff.values for diff in found], [1])
                        self.assertIn(f"records{index}", found[0].message)

    def test_npz_nested_record_differences(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "records.npz"
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                pair = np.dtype("u1,u2", align=aligned)
                dtype = np.dtype([("samples", pair, (2,))])
                raw = bytearray(range(dtype.itemsize))
                records = np.frombuffer(raw, dtype)
                path.resolve().relative_to(root)
                np.savez_compressed(path, records=records)
                first = check_common.read_arrays(path)
                self.assertEqual(first["records"].tobytes(), raw)
                raw[pair.itemsize + 1] ^= 1
                path.resolve().relative_to(root)
                np.savez_compressed(path, records=records)
                found = check_common.compare_arrays(path.name, first, check_common.read_arrays(path))
                self.assertEqual([diff.values for diff in found], [1])
                self.assertIn("records[0]", found[0].message)

    def test_each_array_difference_is_reported(self):
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        one_ulp, negative_zero = values.copy(), values.copy()
        one_ulp[0, 1] = np.nextafter(values[0, 1], np.float32(2))
        negative_zero[0, 0] = -0.0
        for name, other in (("missing", None), ("ulp", one_ulp), ("sign", negative_zero),
                            ("dtype", values.astype(np.float64)), ("shape", values.reshape(3, 2))):
            with self.subTest(name=name):
                changed = {} if other is None else {"joint_targets": other}
                found = check_common.compare_arrays("file", {"a": values, "joint_targets": values}, {"a": values, **changed})
                self.assertEqual(len(found), 1, found)
                self.assertIn("joint_targets", found[0].message)
        self.assertEqual(len(check_common.compare_arrays("file", {"a": np.bytes_("x")}, {"a": np.bytes_("y")})), 1)

    def test_variable_length_hdf5_values(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "out.hdf5"
        row_dtype = h5py.vlen_dtype(np.dtype("f8"))

        def read(last_row=(2.0, 0.0), record=(7, (1.0, 2.0)), label="joint position",
                 empty_dtype=row_dtype, unit_dtype=h5py.string_dtype(), shape=(0,), padding=0, row_padding=0):
            path.resolve().relative_to(root)
            with h5py.File(path, "w") as file:
                rows = file.create_dataset("rows", (3,), dtype=row_dtype)
                rows[1] = [1.0]
                rows[2] = last_row
                file["records"] = np.array([(record[0], np.array(record[1]))], dtype=[("id", "i4"), ("values", row_dtype)])
                aligned = np.dtype("i1,i2", align=True)
                file["padded"] = np.frombuffer(bytes([0, padding, 0, 0]), aligned)
                file.create_dataset("aligned", (1,), dtype=h5py.vlen_dtype(aligned))[0] = np.frombuffer(bytes([0, row_padding, 0, 0]), aligned)
                file.create_dataset("labels", data=[label], dtype=h5py.string_dtype())
                file.create_dataset("empty", shape, dtype=empty_dtype)
                file.create_dataset("unit", data="rad", dtype=unit_dtype)
            return check_common.read_arrays(path)

        def record_type(state):
            return {"empty_dtype": [("id", "i4"), ("state", state), ("step", "i4")]}

        self.assertEqual(check_common.compare_arrays(path.name, read(), check_common.read_arrays(path)), [])
        self.assertEqual(len(check_common.compare_arrays(path.name, read(), read(shape=None))), 1)
        idle, run = (h5py.enum_dtype({"IDLE": i, "RUN": 1 - i}, basetype="i4") for i in (0, 1))
        cases = [*(("rows", {}, {"last_row": row}) for row in ((2.0, -0.0), (2.0, 3.0), (2.0,))),
                 *(("records", {}, {"record": record}) for record in ((8, (1.0, 2.0)), (7, (1.0, 3.0)))),
                 ("padded", {}, {"padding": 1}),
                 ("aligned[0][0]", {}, {"row_padding": 1}),
                 ("labels", {}, {"label": "joint velocity"}),
                 ("unit", {}, {"unit_dtype": h5py.string_dtype("ascii")}),
                 ("empty", {}, {"empty_dtype": h5py.vlen_dtype(np.dtype("f4"))}),
                 ("empty", {"empty_dtype": h5py.string_dtype("ascii", 8)}, {"empty_dtype": h5py.string_dtype("utf-8", 8)}),
                 ("empty", {"empty_dtype": h5py.vlen_dtype(idle)}, {"empty_dtype": h5py.vlen_dtype(run)}),
                 ("empty", record_type(idle), record_type(run)),
                 ("empty", record_type((idle, 2)), record_type((run, 2)))]
        for key, before, after in cases:
            for shape in ((0,), None):
                with self.subTest(key=key, after=after, shape=shape):
                    found = check_common.compare_arrays(path.name, read(shape=shape, **before), read(shape=shape, **after))
                    self.assertEqual(len(found), 1, found)
                    self.assertIn(key, found[0].message)
        self.assertEqual(len(check_common.compare_arrays(path.name, read(), read(record=(8, (1.0, 3.0))))), 2)

    def test_hdf5_references_across_reads(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "refs.hdf5"

        def read(target="first", start=0, null=False, limit=3):
            path.resolve().relative_to(root)
            with h5py.File(path, "w", libver="earliest" if limit else "latest") as file:
                file.create_dataset("first", data=[1, 1, 1], maxshape=(limit,))
                file["second"] = [1, 1, 1]
                ref = h5py.Reference() if null else file[target].ref
                file.create_dataset("scalar", (), dtype=h5py.ref_dtype)[()] = ref
                file["regions"] = np.array([file["first"].regionref[start:start + 2], h5py.RegionReference()],
                                           dtype=h5py.regionref_dtype)
                file["record"] = np.array([(1, ref)], dtype=[("id", "i4"), ("object", h5py.ref_dtype)])
                rows = file.create_dataset("rows", (1,), dtype=h5py.vlen_dtype(h5py.ref_dtype))
                rows[0] = np.array([ref, h5py.Reference()], dtype=h5py.ref_dtype)
            return check_common.read_arrays(path)

        original = read()
        reference_changes = ["record.object[0]", "rows[0][0]", "scalar[]"]
        for other, expected in ((check_common.read_arrays(path), []), (read(limit=None), []),
                                (read("second"), reference_changes),
                                (read(null=True), reference_changes), (read(start=1), ["regions[0]"])):
            with self.subTest(expected=expected):
                found = check_common.compare_arrays(path.name, original, other)
                self.assertEqual([diff.message.split(":")[1] for diff in found], expected)
                self.assertEqual([diff.values for diff in found], [1] * len(expected))

    def test_hdf5_reference_uses_owning_file_and_stable_link(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source, path = root / "source.hdf5", root / "link.hdf5"
        path.resolve().relative_to(root)
        with h5py.File(path, "w") as file:
            file["reference"] = h5py.ExternalLink(source.name, "/reference")
        for first, second in (("a", "b"), ("b", "a")):
            source.resolve().relative_to(root)
            with h5py.File(source, "w", track_order=True) as file:
                file[second] = file.create_dataset(first, data=[1])
                file.create_dataset("reference", (), dtype=h5py.ref_dtype)[()] = file[first].ref
            self.assertEqual(check_common.read_arrays(path)["reference"].item(), b"/a")

    def test_hdf5_invalid_references_are_rejected(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "refs.hdf5"
        for key in ("dangling", "region"):
            path.resolve().relative_to(root)
            with h5py.File(path, "w") as file:
                target = file.create_dataset("target", data=[1, 2], chunks=True)
                if key == "dangling":
                    file.create_dataset(key, (), dtype=h5py.ref_dtype)[()] = target.ref
                    del file["target"]
                else:
                    file.create_dataset(key, (), dtype=h5py.regionref_dtype)[()] = target.regionref[1:]
                    target.resize((1,))
            with self.assertRaisesRegex(check_common.CheckFailed, key):
                check_common.read_arrays(path)

    def test_hdf5_reference_record_padding(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "records.hdf5"
        pair = np.dtype("u1,u2", align=True)
        dtype = np.dtype([("id", "i1"), ("ref", h5py.ref_dtype), ("pair", pair)], align=True)
        path.resolve().relative_to(root)
        with h5py.File(path, "w") as file:
            ref = file.create_dataset("target", data=[1]).ref
            records = np.array([(1, ref, (2, 3)), (2, ref, (3, 4))], dtype=dtype)
            plain = file.create_dataset("plain", data=records)
            file.create_dataset("rows", data=records, chunks=(1,), compression="gzip")
            file.flush()
            offset = plain.id.get_offset() + dtype.itemsize
        first = check_common.read_arrays(path)
        self.assertEqual(check_common.compare_arrays(path.name, first, check_common.read_arrays(path)), [])
        with path.open("rb") as stream:
            stream.seek(offset)
            record = stream.read(dtype.itemsize)
        for index in (1, dtype.fields["pair"][1] + 1):
            damaged = bytearray(record)
            damaged[index] ^= 1
            path.resolve().relative_to(root)
            with path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(damaged)
            path.resolve().relative_to(root)
            with h5py.File(path, "r+") as file:
                file["rows"].id.write_direct_chunk((1,), zlib.compress(damaged))
            found = check_common.compare_arrays(path.name, first, check_common.read_arrays(path))
            self.assertEqual([diff.values for diff in found], [1, 1])
            self.assertTrue(all("[1]" in diff.message for diff in found))

    def test_hdf5_array_type_keeps_dataset_dimensions(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "out.hdf5"

        def read(shape, dtype):
            path.resolve().relative_to(root)
            with h5py.File(path, "w") as file:
                file.create_dataset("row", shape, dtype=dtype)
            return check_common.read_arrays(path)

        for shape in ((), (0,), (1,)):
            with self.subTest(shape=shape):
                rows = read(shape, np.dtype(("i4", (2,))))
                self.assertEqual(check_common.compare_arrays(path.name, rows, check_common.read_arrays(path)), [])
                expanded = read((*shape, 2), "i4")
                self.assertEqual(len(check_common.compare_arrays(path.name, rows, expanded)), 1)

    def test_nested_hdf5_dataset_change_fails_the_compare(self):
        with tempfile.TemporaryDirectory() as root:
            for run, value in (("first", 1.0), ("second", 2.0)):
                path = Path(root, run, "out.hdf5")
                self.assertTrue(path.parent.resolve().is_relative_to(Path(root).resolve()))
                path.parent.mkdir()
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    file["data/demo_0/actions"] = np.array([[value, 0.0], [value, value]])
                    file["data/demo_1/actions"] = np.array([value])
                    file["data/demo_2/actions"] = np.zeros(int(value))
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(check_common.compare_dirs(["out.hdf5"], Path(root, "first"), Path(root, "second")), 1)
            self.assertIn("4 values differ, key/shape/dtype mismatches: 1\n", output.getvalue())
            self.assertIn("data/demo_0/actions[0, 0]", output.getvalue())
            self.assertIn("data/demo_2/actions", output.getvalue())

    def test_each_mode_requires_finite_replay_outputs(self):
        parser = argparse.ArgumentParser()
        check_common.add_check_args(parser)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            golden = self.set_up_golden_repo(folder)
            for name, key in (("out.hdf5", "data/demo_0/states/rigid_object/pot/root_pose"),
                              ("targets.npz", "joint_targets_0")):
                path = folder / name
                for value in (1.0, np.nan, np.inf, -np.inf):
                    self.assertTrue(path.resolve().is_relative_to(folder.resolve()))
                    if path.suffix == ".hdf5":
                        with h5py.File(path, "w") as file:
                            file[key] = np.array([[0.0, value]], dtype=np.float32)
                    else:
                        np.savez(path, joint_targets_0=np.array([[[0.0]], [[value]]], dtype=np.float32))
                    for flags in (["--write-golden"], ["--output-dir", root], []):
                        args = parser.parse_args(flags)
                        self.assertTrue(golden.resolve().is_relative_to(folder.resolve()))
                        with self.subTest(name=name, value=value, flags=flags), check_common.golden_files(args.write_golden):
                            error = self.assertRaisesRegex(check_common.CheckFailed, key)
                            with nullcontext() if value == 1.0 else error:
                                self.assertEqual(check_common.finish_outputs([name], folder, args), 0)
                            self.assertEqual(check_common.read_arrays(golden / name)[key].flat[-1], 1.0)

    def test_failed_update_preserves_both_originals(self):
        names = ("out.hdf5", "targets.npz")
        replace = Path.replace
        with tempfile.TemporaryDirectory() as root:
            golden = self.set_up_golden_repo(Path(root))

            def write(name, contents):
                self.assertTrue(Path(root, name).resolve().is_relative_to(Path(root).resolve()))
                Path(root, name).write_bytes(contents)

            def update(files=names):
                self.assertTrue(golden.resolve().is_relative_to(Path(root).resolve()))
                with check_common.golden_files(write=True):
                    check_common.write_golden(files, Path(root))

            def fail_second(source, target):
                if target.exists() and target.read_bytes() == b"obsolete":
                    raise PermissionError(target)
                if target == golden / names[1]:
                    fd = os.open(golden, os.O_RDONLY)
                    self.addCleanup(os.close, fd)
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    raise PermissionError(target)
                return replace(source, target)

            for name in names:
                write(name, b"old")
            with patch.object(Path, "replace", fail_second), self.assertRaises(PermissionError):
                update()
            self.assertEqual(list(golden.iterdir()), [])
            update()
            write(names[0], b"new")
            for fault, files, error in ((nullcontext(), (names[0], "missing"), FileNotFoundError),
                                        (patch("os.access", return_value=False), names, PermissionError),
                                        (patch.object(Path, "replace", fail_second), names, PermissionError)):
                with fault, self.assertRaises(error):
                    update(files)
                self.assertEqual([(golden / n).read_bytes() for n in names], [b"old", b"old"])
                self.assertEqual(set(golden.iterdir()), {golden / n for n in names})
            write(names[1], b"new")
            update()
            self.assertEqual([(golden / n).read_bytes() for n in names], [b"new", b"new"])

            write(names[0], b"obsolete")
            with patch.object(Path, "replace", fail_second), self.assertRaises(check_common.CheckFailed) as error:
                update()
            backup, = golden.glob("*/out.hdf5.old")
            self.assertIn(str(backup.parent), str(error.exception))
            self.assertEqual(backup.read_bytes(), b"new")
            with self.assertRaises(check_common.CheckFailed), check_common.golden_files(write=False):
                self.fail("Read a partially restored recording")

    def test_golden_camera_options(self):
        option = "--kit_args=--/exts/omni.kit.renderer.core/present/enabled=false"
        for command in ("lerobot", "demos"):
            for flags, expected in ((["--write-golden"], [option]), (["--output-dir", command], [])):
                with self.subTest(command=command, flags=flags):
                    self._assert_camera_options(command, flags, expected)

    def _assert_camera_options(self, command, flags, expected):
        with tempfile.TemporaryDirectory(prefix="replay:") as temporary:
            repo = Path(temporary).resolve()
            write = partial(write_fixture, repo)
            write(repo / "scripts/replay_data.py", """import sys
print("KIT", [arg for arg in sys.argv if arg.startswith("--kit_args")])
raise SystemExit(7)
""")
            golden = self.set_up_golden_repo(repo)
            source = Path("scripts/checks")
            checks = repo / source
            common = (source / "check_common.py").read_text()
            write(checks / "check_common.py", common + f"\nGOLDEN_CODE_COMMIT = {check_common.GOLDEN_CODE_COMMIT!r}\n")
            recording = ("data/golden/yam_replay.hdf5" if command == "lerobot" else
                         "data/demos/PutPotOnCooktop/human_source/teleop/pot_000000.hdf5")
            for name in ("check_yam_lerobot.py", "check_yam_demos.py", recording):
                target = checks / name
                self.assertTrue(target.parent.resolve().is_relative_to(repo))
                target.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(target.resolve().is_relative_to(repo))
                target.write_bytes((source / name).read_bytes())
            script = checks / f"check_yam_{command}.py"
            output = golden if "--write-golden" in flags else repo / flags[1]
            self.assertTrue(output.resolve().is_relative_to(repo))
            result = subprocess.run([sys.executable, script, *flags], cwd=repo, text=True, capture_output=True)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertIn(f"KIT {expected}", result.stdout.splitlines())

    def test_golden_replay_isolated_from_git_replacements_and_source_edits(self):
        with tempfile.TemporaryDirectory(prefix="replay:") as root, patch.object(tempfile, "tempdir", root):
            repo = Path(root).resolve()
            checks = repo / "scripts/checks"
            write = partial(write_fixture, repo)
            golden = self.set_up_golden_repo(repo)
            common = Path("scripts/checks/check_common.py").read_text()
            write(checks / "check_common.py", common + f"\nGOLDEN_CODE_COMMIT = {check_common.GOLDEN_CODE_COMMIT!r}\n")
            write(checks / "check_yam_replay.py", Path("scripts/checks/check_yam_replay.py").read_text())
            write(checks / "replay.py", """import sys
from pathlib import Path
import numpy as np
import simscale
root = Path(sys.argv[1]).resolve()
def safe(path):
    return root / path.resolve().relative_to(root)

config = root / "simscale/config"
output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
safe(config).write_text("3")
value = Path(simscale.__file__).with_name("config").read_text()
if sys.argv[2] == "restore":
    safe(config).write_text("4")
safe(output).mkdir()
for name in ("result.npz", "other.npz"):
    np.savez(safe(output / name), decimation=int(value))
""")
            args = argparse.Namespace(write_golden=True, output_dir=None)
            names = ("result.npz", "other.npz")

            def run(action):
                self.assertTrue(golden.resolve().is_relative_to(repo))
                return check_common.run_golden(names, ["replay.py", root, action], args)

            self.assertEqual(run("restore"), 0)
            self.assertEqual(check_common.read_arrays(golden / names[0])["decimation"], 4)
            for name in names:
                write(golden / name, name)
            replace = Path.replace

            def edit_during_publication(source, target):
                self.assertTrue(target.resolve().is_relative_to(repo))
                if source.name == names[1]:
                    write(repo / "simscale/config", "3")
                return replace(source, target)

            for action, edit in (("restore", patch.object(Path, "replace", edit_during_publication)),
                                 ("keep", nullcontext())):
                write(repo / "simscale/config", "4")
                with edit, self.assertRaisesRegex(check_common.CheckFailed, "simscale/config"):
                    run(action)
                self.assertEqual([(golden / name).read_text() for name in names], list(names))
            write(checks / "simscale.py", "raise RuntimeError('loaded live simscale')")
            command = [sys.executable, checks / "check_yam_replay.py", "--write-golden"]
            help_text = subprocess.check_output([*command, "--help"], cwd=repo, text=True)
            self.assertIn("--write-golden", help_text)
            self.assertNotIn("--device", help_text)
            result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Code differs from", result.stderr)


class LayerUnitsTest(unittest.TestCase):
    def test_importing_helpers_keeps_simulator_and_project_unloaded(self):
        probe = ("import sys\nfrom scripts.checks import check_common\n"
                 "sys.exit(bool({'pxr', 'torch', 'simscale'}.intersection(sys.modules)))")
        subprocess.run([sys.executable, "-c", probe], check=True)

    def test_invalid_meters_per_unit_is_rejected(self):
        for scale in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                check_common.LayerUnits(scale, check_common.UpAxis.Z)

    def test_up_axis_x_is_rejected(self):
        with self.assertRaises(ValueError):
            check_common.UpAxis("X")


class ReplayProgramTest(unittest.TestCase):
    def read(self, expected_width: int = 14, **changes: np.ndarray | None):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        arrays = {"actions": np.zeros((3, 5, 14)), "lengths": np.array([5, 4, 1]),
                  "pot_pose": poses, "cooktop_pose": poses} | changes
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "program.npz")
            self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
            np.savez(path, **{key: value for key, value in arrays.items() if value is not None})
            return check_common.read_replay_program(path, expected_width)

    def test_valid_program_is_read(self):
        program = self.read()
        np.testing.assert_array_equal(program.lengths, [5, 4, 1])
        actions = program.sequence_actions(1)
        self.assertEqual(actions.shape, (4, 14))
        actions[:, 6] = 1
        np.testing.assert_array_equal(program.actions, 0)
        self.assertEqual(self.read(7, actions=np.zeros((3, 5, 7))).actions.shape, (3, 5, 7))

    def test_poses_require_rigid_transforms(self):
        for name in ("pot_pose", "cooktop_pose"):
            for row, column, value in ((0, 0, 0), (1, 1, -1), (0, 1, 0.1), (3, 0, 1), (3, 3, 0),
                                       (2, 3, np.finfo(np.float64).max)):
                poses = np.repeat(np.eye(4)[None], 3, axis=0)
                poses[2, row, column] = value
                with self.subTest(name=name, row=row, column=column), self.assertRaisesRegex(ValueError, name):
                    self.read(**{name: poses})

    def test_replay_requires_three_sequences(self):
        for count in (0, 2, 4):
            poses = np.repeat(np.eye(4)[None], count, axis=0)
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.read(actions=np.zeros((count, 5, 14)), lengths=np.ones(count, dtype=int),
                          pot_pose=poses, cooktop_pose=poses)

    def test_recording_requires_matching_metadata(self):
        expected = {"pot": str(check_common.REPO_ROOT / "objects/Pot_eval/model")}
        assets = '{"pot":"Pot_eval/model"}'
        task = '{"env_name":"task","type":2}'
        invalid = check_common.CheckFailed
        cases = [(1, task, assets, None), (1, task, None, KeyError), (1, task, "invalid", ValueError),
                 (1, task, "{}", invalid), (1, task, '{"pot":"Pot_eval/other"}', invalid)]
        cases.extend((version, task, assets, invalid) for version in (None, 0, 2, 1.0))
        cases.extend((1, args, assets, invalid) for args in (None, "invalid", "[]", "{}", '{"env_name":"other"}'))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "replay.hdf5")
            for version, args, paths, error in cases:
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(path, "w") as file:
                    data = file.create_group("data")
                    for group, key, value in ((file, "format_version", version), (data, "env_args", args),
                                              (data, "ASSETS_INSTANCE_PATHS", paths)):
                        if value is not None:
                            group.attrs[key] = value
                with self.subTest(case=(version, args, paths)), self.assertRaises(error) if error else nullcontext():
                    check_common.assert_recording_metadata(path, expected, "task", read_asset_paths)

    def test_recording_requires_all_steps_of_each_sequence(self):
        path = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
        program = check_common.read_replay_program(path, 14)
        golden = check_common.GOLDEN_DIR / "yam_replay.hdf5"
        required = {"initial_state/articulation/left_arm/joint_velocity": 8, "states/rigid_object/pot/root_pose": 7,
                    "obs/right_gripper_state": 1}
        with check_common.golden_files(write=False), tempfile.TemporaryDirectory() as root:
            targets = check_common.read_arrays(check_common.GOLDEN_DIR / "yam_replay_targets.npz")
            program.assert_targets(targets, 2, 8)
            dt_s = 0.00833333333333
            for key, value in (("decimation", 3), ("decimation", np.int32(4)),
                               ("physics_dt_s", np.nextafter(dt_s, 1.0)), ("physics_dt_s", complex(dt_s))):
                with self.subTest(key=key), self.assertRaisesRegex(check_common.CheckFailed, key):
                    program.assert_targets(targets | {key: np.asarray(value)}, 2, 8)
            for shape in ((370, 2, 8), (371, 1, 8), (371, 2, 7)):
                with self.subTest(shape=shape), self.assertRaisesRegex(check_common.CheckFailed, "joint_targets_2"):
                    program.assert_targets(targets | {"joint_targets_2": np.zeros(shape)}, 2, 8)
            check_common.assert_recording(golden, program, required)
            arrays = check_common.read_arrays(golden)
            path = Path(root, "replay.hdf5")
            for group, key, expected in (("data", "total", 1219), ("data/demo_1", "num_samples", 411)):
                for value in (None, 0, expected + 1, float(expected), [expected]):
                    self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                    with h5py.File(golden, "r") as source, h5py.File(path, "w") as file:
                        source.copy("data", file)
                        del file[group].attrs[key]
                        if value is not None:
                            file[group].attrs[key] = value
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(check_common.CheckFailed, key):
                        check_common.assert_recording(path, program, required)
            faults = [(f"data/demo_0/{key}", axis) for key in (*required, "actions", "processed_actions")
                      for axis in (None, 0, 1)]
            for key, axis in faults + [("data/demo_2", None), ("data/demo_3", None)]:
                self.assertTrue(path.resolve().is_relative_to(Path(root).resolve()))
                with h5py.File(golden, "r") as source, h5py.File(path, "w") as file:
                    source.copy("data", file)
                    if key == "data/demo_3":
                        file.copy("data/demo_0", key)
                    else:
                        del file[key]
                        if axis is not None:
                            file[key] = np.delete(arrays[key], -1, axis=axis)
                with self.subTest(key=key, axis=axis), self.assertRaises(check_common.CheckFailed):
                    check_common.assert_recording(path, program, required)

    def test_bad_values_are_rejected(self):
        with self.assertRaises(ValueError):
            self.read(0, actions=np.zeros((3, 5, 0)))
        for name, value in [("actions", None), ("actions", np.zeros((3, 5, 7))), ("lengths", np.array([5, 4])),
                            ("actions", np.full((3, 5, 14), np.nan)), ("actions", np.zeros((3, 5, 14), complex)),
                            ("pot_pose", np.full((3, 4, 4), np.inf)), ("cooktop_pose", np.full((3, 4, 4), np.nan)),
                            ("pot_pose", np.zeros((3, 4, 3))), ("cooktop_pose", np.zeros((2, 4, 4))),
                            ("lengths", np.array([5, 4, 1.5])),
                            ("lengths", np.array([5, 4, 1], dtype="timedelta64[s]")),
                            ("lengths", np.array([5, 4, 0])), ("lengths", np.array([6, 4, 1]))]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.read(**{name: value})


class BaselineCommandsTest(unittest.TestCase):
    def test_replay_options_before_launch(self):
        command = [sys.executable, "scripts/checks/check_yam_replay.py"]
        help_text = subprocess.check_output([*command, "--help"], text=True)
        self.assertLessEqual({"--headless", "--device"}, set(help_text.split()))
        result = subprocess.run([*command, "--rep", "--device", "cuda:0"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --rep", result.stderr)

    def test_runner_selection(self):
        with tempfile.TemporaryDirectory() as root:
            runner = Path(root, "scripts/checks/run_yam_baseline.py")
            write = partial(write_fixture, Path(root).resolve())

            def run(*args):
                return subprocess.run([sys.executable, runner, *args], text=True, capture_output=True)

            def launches(*args):
                result = run(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                return [line for line in result.stdout.splitlines() if not line.startswith("[BASELINE]")]

            write(runner, Path("scripts/checks/run_yam_baseline.py").read_text())
            self.assertEqual(run().returncode, 2)
            checks = "replay lerobot demos mimic sysid viewports teleop policy overlays benchmark".split()
            replay, view = "check_yam_replay.py", "check_yam_viewports.py"
            for name in checks:
                write(runner.with_name(f"check_yam_{name}.py"), f"import sys\nprint('{name}', *sys.argv[1:])\n")
            for args in (("--on", replay), ("--rep",), ("--only", f"{replay},missing.py"),
                         ("--only", "missing.py", "--only", replay)):
                bad = run(*args)
                self.assertEqual((bad.returncode, bad.stdout), (2, ""), args)
                self.assertIn("missing.py" if args[0] == "--only" else args[0], bad.stderr)
            expected = [name if name == "viewports" else f"{name} --headless" for name in checks]
            self.assertEqual(launches(), expected)
            write(Path(root, "tests/test_no_fixed_robot_names.py"),
                  "import unittest\nclass Discovery(unittest.TestCase):\n    def test_run(self):\n        print('T11')\n")
            self.assertEqual(launches(), expected + ["T11"])
            self.assertEqual(launches("--only", replay), ["replay --headless"])
            for args in (("--only", replay, "--only", view), ("--only", f"{replay},{view}")):
                self.assertEqual(launches(*args, "--repeat"), ["replay --headless --repeat", "viewports --repeat"])


if __name__ == "__main__":
    unittest.main()

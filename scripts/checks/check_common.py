import argparse
import enum
import fcntl
import json
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import InitVar, dataclass, fields
from functools import partial
from pathlib import Path
from tokenize import TokenError
from zipfile import BadZipFile
from zlib import error as ZlibError

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
GOLDEN_CODE_COMMIT = "2daf695eba9ef1acfecf78ce163b55fe9bef2729"
GOLDEN_GIT = ("git", "--no-replace-objects")
ArrayValue = np.ndarray | np.generic | h5py.Empty


class CheckFailed(Exception):
    pass


class UpAxis(enum.Enum):
    Y = "Y"
    Z = "Z"


@dataclass(frozen=True)
class LayerUnits:
    meters_per_unit: float
    up_axis: UpAxis

    def __post_init__(self) -> None:
        if not np.isfinite(self.meters_per_unit) or self.meters_per_unit <= 0:
            raise ValueError(f"meters_per_unit must be finite and positive, found {self.meters_per_unit}")


GATE_BARS = ("gate_horizontal_bar.usd", "gate_vertical_bar.usd")
GATE_BAR_UNITS = LayerUnits(0.01, UpAxis.Y)
DEFAULT_LAYER_UNITS = LayerUnits(1.0, UpAxis.Z)


@dataclass(frozen=True)
class ReplayProgram:
    actions: np.ndarray
    lengths: np.ndarray
    pot_pose: np.ndarray
    cooktop_pose: np.ndarray
    expected_width: InitVar[int]

    def __post_init__(self, expected_width: int) -> None:
        if expected_width <= 0:
            raise ValueError(f"expected_width must be positive, found {expected_width}")
        if self.actions.ndim != 3 or self.actions.shape[0] != 3 or self.actions.shape[2] != expected_width:
            raise ValueError(f"actions has shape {self.actions.shape}, expected (3, steps, {expected_width})")
        sequences, steps, _ = self.actions.shape
        pose_shape = (sequences, 4, 4)
        for name, shape in (("lengths", (sequences,)), ("pot_pose", pose_shape), ("cooktop_pose", pose_shape)):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        for name in ("actions", "pot_pose", "cooktop_pose"):
            values = getattr(self, name)
            if values.dtype.kind not in "fiu":
                raise ValueError(f"{name} must be real, found {values.dtype}")
            finite = np.isfinite(values)
            if not finite.all():
                raise ValueError(f"{name} contains a nonfinite value: {values[~finite][0]}")
        rotation_atol = 1e-6
        for name, poses in (("pot_pose", self.pot_pose), ("cooktop_pose", self.cooktop_pose)):
            for index, pose in enumerate(poses):
                if np.abs(pose[:3, 3]).max() > np.finfo(np.float32).max:
                    raise ValueError(f"{name}[{index}] translation exceeds float32 range in meters: {pose[:3, 3]}")
                rotation = pose[:3, :3].astype(np.float64, copy=False)
                if (not np.array_equal(pose[3], [0, 0, 0, 1])
                        or np.abs(rotation).max() > 1 + rotation_atol
                        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=rotation_atol, rtol=0)
                        or not np.isclose(np.linalg.det(rotation), 1, atol=rotation_atol, rtol=0)):
                    raise ValueError(f"{name}[{index}] is not a rigid transform: {pose}")
        if self.lengths.dtype.kind not in ("i", "u"):
            raise ValueError(f"lengths must have an integer dtype, found {self.lengths.dtype}")
        if bad := [int(length) for length in self.lengths if not 1 <= length <= steps]:
            raise ValueError(f"lengths {bad} are not from 1 to {steps}")

    def sequence_actions(self, index: int) -> np.ndarray:
        return self.actions[index, :self.lengths[index]].copy()

    def assert_targets(self, arrays: dict[str, np.ndarray], arms: int, joints: int) -> None:
        shapes = {f"joint_targets_{i}": (int(n), arms, joints) for i, n in enumerate(self.lengths)}
        expected = shapes | {"physics_dt_s": (), "decimation": ()}
        actual = {key: value.shape for key, value in arrays.items()}
        if actual != expected:
            raise CheckFailed(f"Joint targets: expected {expected}, found {actual}")
        for key, value in (("physics_dt_s", np.float64(0.00833333333333)), ("decimation", np.int64(4))):
            if arrays[key].dtype != value.dtype or arrays[key] != value:
                raise CheckFailed(f"{key}: expected {value!r}, found {arrays[key]!r}")


def read_replay_program(path: Path, expected_width: int) -> ReplayProgram:
    keys = [field.name for field in fields(ReplayProgram)]
    with np.load(path) as data:
        if missing := sorted(set(keys) - set(data.files)):
            raise ValueError(f"{path} lacks the keys {missing}")
        return ReplayProgram(expected_width=expected_width, **{key: data[key] for key in keys})


def assert_integer_attribute(group: h5py.Group, name: str, expected: int) -> None:
    value = group.attrs.get(name)
    if not isinstance(value, np.integer) or int(value) != expected:
        raise CheckFailed(f"{group.file.filename}:{group.name}: expected {name} {expected}, found {value!r}")


def assert_recording_metadata(path: Path, expected: dict[str, str], task: str,
                              read_asset_paths: Callable[[Path, Path], dict[str, str]]) -> None:
    with h5py.File(path, "r") as file:
        assert_integer_attribute(file, "format_version", 1)
        raw = file["data"].attrs.get("env_args")
        try:
            args = json.loads(raw)
        except (TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise CheckFailed(f"{path}: invalid env_args {raw!r}") from error
        if not isinstance(args, dict) or args.get("env_name") != task:
            raise CheckFailed(f"{path}: expected env_name {task!r}, found env_args {args!r}")
    found = read_asset_paths(path, REPO_ROOT / "objects")
    if found != expected:
        raise CheckFailed(f"{path}: expected assets {expected}, found {found}")


def assert_recording(path: Path, program: ReplayProgram, widths: dict[str, int]) -> None:
    expected = {f"demo_{i}" for i in range(len(program.lengths))}
    required = widths | dict.fromkeys(("actions", "processed_actions"), program.actions.shape[2])
    with h5py.File(path, "r") as file:
        found = set(file.get("data", ()))
        if found != expected:
            raise CheckFailed(f"{path}: expected {sorted(expected)}, found {sorted(found)}")
        assert_integer_attribute(file["data"], "total", sum(map(int, program.lengths)))
        for index, steps in enumerate(program.lengths):
            demo = file[f"data/demo_{index}"]
            assert_integer_attribute(demo, "num_samples", int(steps))
            for key, width in required.items():
                rows = 1 if key.startswith("initial_state/") else steps
                item = demo.get(key)
                shape = item.shape if isinstance(item, h5py.Dataset) else None
                if shape != (rows, width):
                    raise CheckFailed(f"{demo.name}/{key}: expected {(rows, width)}, found {shape}")


def add_check_args(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeat", action="store_true", help="Run the check twice and compare the runs.")
    mode.add_argument("--write-golden", action="store_true", help="Write the golden files.")
    mode.add_argument("--output-dir", type=Path, help="Write outputs to a new folder without comparing them.")


def create_output_dir(parser: argparse.ArgumentParser, path: Path | None) -> Path | None:
    if path is None:
        return None
    output = path.parent.resolve() / path.name
    if output.is_relative_to(GOLDEN_DIR.resolve()):
        parser.error(f"--output-dir must be outside the golden directory, found {output}")
    output.mkdir(parents=True)
    return output


def assert_layer_units(stage, usd, usd_geom) -> None:
    layers = [layer for layer in stage.GetUsedLayers() if not layer.anonymous]
    for layer in layers:
        layer_stage = usd.Stage.Open(layer, usd.Stage.LoadNone)
        found = LayerUnits(usd_geom.GetStageMetersPerUnit(layer_stage), UpAxis(usd_geom.GetStageUpAxis(layer_stage)))
        expected = GATE_BAR_UNITS if Path(layer.realPath).name in GATE_BARS else DEFAULT_LAYER_UNITS
        if found != expected:
            raise CheckFailed(f"{layer.identifier}: expected {expected}, found {found}")
    print(f"[CHECK] {len(layers)} layers have the expected units")


def record_gaps(field: h5py.h5t.TypeID) -> np.ndarray:
    size = field.get_size()
    if isinstance(field, h5py.h5t.TypeArrayID):
        base = record_gaps(field.get_super())
        return np.tile(base, size // base.size)
    if not isinstance(field, h5py.h5t.TypeCompoundID) or not field.detect_class(h5py.h5t.REFERENCE):
        return np.zeros(size, dtype=bool)
    gaps = np.ones(size, dtype=bool)
    for index in range(field.get_nmembers()):
        start = field.get_member_offset(index)
        child = record_gaps(field.get_member_type(index))
        gaps[start:start + child.size] = child
    return gaps


def reference_padding(item: h5py.Dataset) -> bytes | None:
    source = item.id
    record = source.get_type()
    if (not item.size or not record.detect_class(h5py.h5t.REFERENCE)
            or record.detect_class(h5py.h5t.VLEN) or record.detect_class(h5py.h5t.STRING)):
        return None
    gaps = record_gaps(record)
    size = record.get_size()
    layout = source.get_create_plist()
    if not gaps.any() or layout.get_external_count() or layout.fill_value_defined() != h5py.h5d.FILL_VALUE_DEFAULT:
        return None
    if source.get_space_status() == h5py.h5d.SPACE_STATUS_NOT_ALLOCATED:
        return bytes(item.size * int(gaps.sum()))
    if layout.get_layout() == h5py.h5d.CONTIGUOUS and item.file.driver == "sec2" and source.get_offset() is not None:
        raw = np.empty(item.size * size, dtype=np.uint8)
        done = 0
        while done < raw.size:
            count = os.preadv(item.file.id.get_vfd_handle(), [raw[done:]], source.get_offset() + done)
            if not count:
                raise CheckFailed(f"{item.name}: incomplete records")
            done += count
    elif layout.get_layout() == h5py.h5d.CHUNKED:
        filters = {layout.get_filter(i)[0] for i in range(layout.get_nfilters())}
        if filters - {h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_LZF, h5py.h5z.FILTER_FLETCHER32}:
            return None
        # h5py converts reference records field by field. An opaque type keeps the bytes between fields.
        with h5py.File.in_memory() as memory:
            opaque = h5py.h5t.create(h5py.h5t.OPAQUE, size)
            records = h5py.Dataset(h5py.h5d.create(memory.id, b"records", opaque, source.get_space(), dcpl=layout))
            for index in range(source.get_num_chunks()):
                offset = source.get_chunk_info(index).chunk_offset
                mask, chunk = source.read_direct_chunk(offset)
                records.id.write_direct_chunk(offset, chunk, mask)
            raw = records[...].view(np.uint8)
    else:
        return None
    return raw.reshape(-1, size)[:, gaps].tobytes()


def reference_value(ref: h5py.Reference, file: h5py.File, paths: dict[int, dict[int, bytes]],
                    location: str) -> bytes | tuple[bytes, bytes] | None:
    if not ref:
        return None
    try:
        target = h5py.h5o.get_info(h5py.h5r.dereference(ref, file.id))
        if target.fileno not in paths:
            names = {h5py.h5o.get_info(file.id).addr: b"/"}
            h5py.h5o.visit(file.id, lambda path, info: names.update({info.addr: b"/" + path}), info=True)
            paths[target.fileno] = names
        name = paths[target.fileno][target.addr]
        if not isinstance(ref, h5py.RegionReference):
            return name
        region = h5py.h5r.get_region(ref, file.id)
        if region is None or not region.select_valid():
            raise CheckFailed(f"{location}: invalid HDF5 region selection for {name!r}")
        selection = h5py.h5s.create_simple(region.shape)
        selection.select_copy(region)
        return name, selection.encode()
    except (KeyError, RuntimeError, ValueError, OSError) as error:
        raise CheckFailed(f"{location}: invalid HDF5 reference: {error}") from error


def resolve_references(values: np.ndarray, file: h5py.File, paths: dict[int, dict[int, bytes]], location: str) -> None:
    if not values.dtype.hasobject or h5py.check_string_dtype(values.dtype):
        return
    if values.dtype.names:
        for name in values.dtype.names:
            resolve_references(values[name], file, paths, f"{location}.{name}")
        return
    row_type = h5py.check_vlen_dtype(values.dtype)
    if isinstance(row_type, np.dtype) and not row_type.hasobject:
        return
    for index, value in np.ndenumerate(values):
        if isinstance(value, np.ndarray):
            resolve_references(value, file, paths, f"{location}{list(index)}")
        elif isinstance(value, h5py.Reference):
            values[index] = reference_value(value, file, paths, f"{location}{list(index)}")


def require_finite(values: np.ndarray, location: str) -> None:
    if values.dtype.names:
        for name in values.dtype.names:
            require_finite(values[name], f"{location}.{name}")
    elif isinstance(h5py.check_vlen_dtype(values.dtype), np.dtype):
        for row in values.flat:
            require_finite(row, location)
    elif values.dtype.kind in "fc" and not (finite := np.isfinite(values)).all():
        raise CheckFailed(f"{location} contains a nonfinite value: {values[~finite][0]}")


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npz":
        arrays = {}
        try:
            data = np.load(path, allow_pickle=False)
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise ValueError("found a single array")
            with data:
                members = data.zip.infolist()
                start = min((member.header_offset for member in members), default=data.zip.start_dir)
                # A ZIP file ends with a 22-byte record and its comment. The record ends with the comment length.
                data.zip.fp.seek(-22 - len(data.zip.comment), os.SEEK_END)
                end = data.zip.fp.read(22)
                if start != 0 or (end[:4], end[20:]) != (b"PK\5\6", len(data.zip.comment).to_bytes(2, "little")):
                    raise ValueError("found data outside the archive")
                for member in members:
                    key = member.filename.removesuffix(".npy")
                    if key in arrays:
                        raise ValueError(f"duplicate array {key!r}")
                    with data.zip.open(member) as stream:
                        arrays[key] = np.lib.format.read_array(stream, allow_pickle=False)
                        value = arrays[key]
                        if value.dtype.names is not None and value.nbytes:
                            # NumPy copies fields from streams and leaves record padding uninitialized.
                            if has_record_padding(value.dtype):
                                stream.seek(-value.nbytes, os.SEEK_CUR)
                                if stream.readinto(value.ravel(order="K").view(np.uint8)) != value.nbytes:
                                    raise ValueError(f"{member.filename} has incomplete record data")
                            arrays[key] = value.view(np.dtype(value.dtype, metadata={"stored_record": True}))
                        if stream.read(1):
                            raise ValueError(f"{member.filename} contains data after the array")
        except (EOFError, ValueError, TokenError, BadZipFile, ZlibError) as error:
            raise CheckFailed(f"{path}: expected an NPZ archive: {error}") from error
    else:
        arrays = {}
        paths = {}
        with h5py.File(path, "r") as file:
            for item in datasets(file):
                value = item[...]
                if item.shape is not None and item.dtype.subdtype:
                    dtype = np.dtype(value.dtype, metadata={"hdf5_array_dtype": item.dtype})
                    value = np.asarray(value, dtype=dtype)
                if isinstance(value, np.ndarray) and value.dtype.hasobject:
                    resolve_references(value, item.file, paths, f"{path}:{item.name}")
                    if value.dtype.names and (padding := reference_padding(item)):
                        value = np.asarray(value, dtype=np.dtype(value.dtype, metadata={"record_padding": padding}))
                arrays[item.name.removeprefix("/")] = value
    for key, value in arrays.items():
        require_finite(np.asarray(value), f"{path}:{key}")
    return arrays


def datasets(group: h5py.Group):
    for item in group.values():
        if isinstance(item, h5py.Dataset):
            yield item
        else:
            yield from datasets(item)


@dataclass(frozen=True)
class Difference:
    message: str
    values: int | None = None

    def __post_init__(self) -> None:
        if self.values is not None and self.values < 1:
            raise ValueError(f"Expected a positive difference count, found {self.values}")


def has_record_padding(dtype: np.dtype) -> bool:
    if dtype.subdtype:
        return has_record_padding(dtype.subdtype[0])
    if dtype.names is None:
        return False
    offset = 0
    for name in dtype.names:
        field, start = dtype.fields[name][:2]
        if start != offset or has_record_padding(field):
            return True
        offset += field.itemsize
    return offset != dtype.itemsize


def same_dtype(a: np.dtype, b: np.dtype) -> bool:
    def metadata(dtype):
        return {k: v for k, v in (dtype.metadata or {}).items() if k != "record_padding"} or None

    if a != b or (a.metadata != b.metadata and metadata(a) != metadata(b)):
        return False
    if a.names:
        return all(same_dtype(a[name], b[name]) for name in a.names)
    if a.subdtype:
        return same_dtype(a.subdtype[0], b.subdtype[0])
    left, right = h5py.check_vlen_dtype(a), h5py.check_vlen_dtype(b)
    return not isinstance(left, np.dtype) or same_dtype(left, right)


def compare_arrays(name: str, a: Mapping[str, ArrayValue], b: Mapping[str, ArrayValue]) -> list[Difference]:
    hdf5_dataset = not name.endswith(".npz")
    found = [Difference(f"{name}: key {key} is in only one file") for key in sorted(a.keys() ^ b.keys())]

    def compare(key: str, x: np.ndarray | h5py.Empty, y: np.ndarray | h5py.Empty) -> None:
        changed = None
        if x.shape != y.shape or x.dtype != y.dtype:
            found.append(Difference(f"{name}:{key}: {x.dtype}{x.shape} != {y.dtype}{y.shape}"))
        elif not same_dtype(x.dtype, y.dtype):
            found.append(Difference(f"{name}:{key}: data type metadata differs"))
        elif x.shape is None:
            return
        elif (x.dtype.names is not None and not x.dtype.hasobject
              and (hdf5_dataset or (x.dtype.metadata or {}).get("stored_record"))):
            compare(key, x.view(np.void), y.view(np.void))
        elif x.dtype.names is not None:
            left, right = ((v.dtype.metadata or {}).get("record_padding") for v in (x, y))
            if left is not None and right is not None and left != right:
                def padding(data):
                    return np.frombuffer(data, f"V{len(data) // x.size}").reshape(x.shape)

                compare(f"{key}.padding", padding(left), padding(right))
            for field in x.dtype.names:
                compare(f"{key}.{field}", x[field], y[field])
        elif isinstance(h5py.check_vlen_dtype(x.dtype), np.dtype):
            for index in np.ndindex(x.shape):
                compare(f"{key}{list(index)}", x[index], y[index])
        elif x.dtype.hasobject:
            changed = x != y
        elif (left := x.tobytes()) != (right := y.tobytes()):
            x_bytes, y_bytes = (np.frombuffer(data, np.uint8).reshape(x.size, -1) for data in (left, right))
            changed = (x_bytes != y_bytes).any(axis=1)
        if changed is not None and changed.any():
            index = np.unravel_index(changed.argmax(), x.shape)
            message = f"{name}:{key}{[int(i) for i in index]}: {x[index]!r} != {y[index]!r}"
            found.append(Difference(message, np.count_nonzero(changed)))

    for key in sorted(a.keys() & b.keys()):
        x, y = (v if isinstance(v, h5py.Empty) else np.asarray(v) for v in (a[key], b[key]))
        compare(key, x, y)
    return found


def compare_dirs(names: Sequence[str], first: Path, second: Path) -> int:
    found = [diff for name in names
             for diff in compare_arrays(name, read_arrays(first / name), read_arrays(second / name))]
    for diff in found:
        print(f"[CHECK] differs {diff.message}")
    count = sum(diff.values for diff in found if diff.values is not None)
    structural = sum(diff.values is None for diff in found)
    summary = "1 value differs" if count == 1 else f"{count} values differ"
    summary += f", key/shape/dtype mismatches: {structural}" if structural else ""
    print(f"[CHECK] {'FAIL' if found else 'PASS'}: {summary}")
    return int(bool(found))


def assert_golden_code() -> None:
    paths = ["simscale", "scripts", ":(exclude)scripts/checks"]
    with tempfile.TemporaryDirectory() as folder:
        env = os.environ | {"GIT_INDEX_FILE": str(Path(folder, "index"))}
        git = partial(subprocess.check_output, cwd=REPO_ROOT, text=True)
        git([*GOLDEN_GIT, "read-tree", GOLDEN_CODE_COMMIT], env=env)
        diff = [*GOLDEN_GIT, "diff", "--name-only", GOLDEN_CODE_COMMIT, "--", *paths]
        changed = git(diff, env=env) or git(diff)
        untracked = git([*GOLDEN_GIT, "ls-files", "--others", "--exclude-standard", "--", *paths], env=env)
    if changed or untracked:
        raise CheckFailed(f"Code differs from {GOLDEN_CODE_COMMIT}:\n{changed}{untracked}")


def restore_golden(staged: Path, dest: Path, backup: Path | None) -> None:
    if staged.exists():
        return
    if backup is not None:
        backup.replace(dest)
    else:
        dest.unlink()


def write_golden(names: Sequence[str], output_dir: Path) -> None:
    stage = GOLDEN_DIR / ".pending"
    stage.mkdir()
    rollback = ExitStack()
    try:
        for name in names:
            dest = GOLDEN_DIR / name
            if dest.is_symlink() or (dest.exists() and not (
                    dest.is_file() and dest.stat().st_mode & 0o222 and os.access(dest, os.W_OK))):
                raise PermissionError(f"Cannot overwrite {dest}")
            shutil.copyfile(output_dir / name, stage / name)
            backup = stage / (name + ".old") if dest.exists() else None
            if backup is not None:
                backup.hardlink_to(dest)
                shutil.copymode(dest, stage / name)
            rollback.callback(restore_golden, stage / name, dest, backup)
        for name in names:
            (stage / name).replace(GOLDEN_DIR / name)
        assert_golden_code()
        rollback.pop_all()
    finally:
        try:
            rollback.close()
        except OSError as error:
            raise CheckFailed(f"Golden rollback failed: {error}. Staging directory: {stage}") from error
        shutil.rmtree(stage)


@contextmanager
def golden_files(write: bool):
    if write:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    directory = os.open(GOLDEN_DIR, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        if (pending := GOLDEN_DIR / ".pending").exists():
            raise CheckFailed(f"Unfinished golden update. Check the files in {pending}")
        yield
    finally:
        os.close(directory)


def finish_outputs(names: Sequence[str], output: Path, args: argparse.Namespace) -> int:
    if not args.write_golden and args.output_dir is None:
        return compare_dirs(names, output, GOLDEN_DIR)
    for name in names:
        read_arrays(output / name)
    if args.write_golden:
        write_golden(names, output)
        print(f"[CHECK] wrote {len(names)} golden files")
    return 0


def golden_camera_args() -> tuple[str, ...]:
    if os.getenv("_SIMSCALE_GOLDEN_ROOT") == str(REPO_ROOT):
        return ("--kit_args=--/exts/omni.kit.renderer.core/present/enabled=false",)
    return ()


def golden_site_source() -> str:
    return f"""import site
import sys
from functools import cache
from importlib.metadata import distributions
from pathlib import Path

projects = ("simscale", "simscale_teleop", "joylo", "simscale_control")
archive = Path(sys.prefix).resolve()

def live_source(entry):
    path = Path(entry).resolve()
    if path.is_relative_to(archive):
        return False
    for root in (path, *path.parents):
        if root.name in ("site-packages", "dist-packages"):
            return False
        for name in projects:
            package = root / name
            if (package / "__init__.py").is_file() and (
                path == root or path.is_relative_to(package) or path.is_relative_to(root / "scripts")
            ):
                return True
        if (root / "simscale/__init__.py").is_file() and path == root / "packages":
            return True
    return False

def exclude_live_source(entry):
    if live_source(entry):
        return None
    raise ImportError

@cache
def project_hooks(directory):
    owned = set()
    for project in projects:
        for dist in distributions(name=project, path=[directory]):
            files = dist.files
            if files is None:
                owned.add(f"__editable__.{{project}}-{{dist.version}}.pth")
            else:
                owned.update(str(item) for item in files if item.suffix == ".pth")
    return owned

addpackage = site.addpackage

def add_dependency(sitedir, name, known_paths):
    if name in project_hooks(sitedir):
        return known_paths
    return addpackage(sitedir, name, known_paths)

sys.path_hooks.insert(0, exclude_live_source)
for entry in tuple(sys.path_importer_cache):
    if live_source(entry):
        sys.path_importer_cache[entry] = None
site.addpackage = add_dependency
try:
    for directory in {site.getsitepackages()!r}:
        site.addsitedir(directory)
finally:
    site.addpackage = addpackage
    sys.path[:] = [entry for entry in sys.path if not live_source(entry)]
"""


def golden_python(root: Path) -> Path:
    python = root / "bin/python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    home = Path(sys.executable).resolve().parent
    (root / "pyvenv.cfg").write_text(f"home = {home}\ninclude-system-site-packages = false\n")
    paths = (sysconfig.get_path("stdlib"), sysconfig.get_config_var("DESTSHARED"), "..",
             "../packages/simscale_teleop", "../packages/joylo", "../packages/robot_control", "../scripts/checks")
    python.with_suffix("._pth").write_text("\n".join(paths) + "\nimport site\n")
    for name in ("python3", "python3.12"):
        python.with_name(name).symlink_to("python")
        python.with_name(name + "._pth").symlink_to("python._pth")
    runtime = Path(site.getsitepackages([str(root)])[0])
    runtime.mkdir(parents=True)
    (runtime / "_simscale_golden_site.py").write_text(golden_site_source())
    (runtime / "dependencies.pth").write_text("import _simscale_golden_site\n")
    return python


def run_golden(names: Sequence[str], argv: list[str], args: argparse.Namespace) -> int:
    with golden_files(write=True), tempfile.TemporaryDirectory() as temporary:
        assert_golden_code()
        root = Path(temporary)
        checks = subprocess.check_output([*GOLDEN_GIT, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                                          "--", "scripts/checks", ":(exclude)scripts/checks/data/golden"], cwd=REPO_ROOT)
        archive = root / "source.tar"
        subprocess.run([*GOLDEN_GIT, "archive", f"--output={archive}", GOLDEN_CODE_COMMIT,
                        "--", "simscale", "scripts", "objects", "packages", ":(exclude)scripts/checks"],
                       cwd=REPO_ROOT, check=True)
        with tarfile.open(archive) as source:
            source.extractall(root, filter="data")
        for name in os.fsdecode(checks).split("\0"):
            if (REPO_ROOT / name).is_file():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / name, root / name)
        script = Path("scripts/checks", Path(argv[0]).name)
        python = golden_python(root)
        output = root / "output"
        env = dict(os.environ, PYTHONPATH="", __PYVENV_LAUNCHER__=str(python),
                   _SIMSCALE_GOLDEN_ROOT=str(root.resolve()))
        env.pop("PYTHONEXECUTABLE", None)
        env.pop("PYTHONHOME", None)
        with ExitStack() as resources:
            bin_dir = str(python.parent)
            if os.pathsep in bin_dir:
                directory = os.open(root, os.O_RDONLY)
                resources.callback(os.close, directory)
                bin_dir = f"/proc/{os.getpid()}/fd/{directory}/bin"
            env["PATH"] = os.pathsep.join([bin_dir, *os.get_exec_path(env)])
            code = subprocess.run([sys.executable, str(script), *argv[1:], "--output-dir", str(output)],
                                  cwd=root, env=env).returncode
        if code:
            return code
        assert_golden_code()
        return finish_outputs(names, output, args)


def run_twice(names: Sequence[str], argv: list[str]) -> int:
    argv = [arg for arg in argv if arg != "--repeat"]
    with tempfile.TemporaryDirectory() as root:
        runs = [Path(root) / f"run_{index}" for index in range(2)]
        for run in runs:
            code = subprocess.run([sys.executable, *argv, "--output-dir", str(run)]).returncode
            if code:
                print(f"[CHECK] FAIL: run exited {code}")
                return code
        return compare_dirs(names, *runs)

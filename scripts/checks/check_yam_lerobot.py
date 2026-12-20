import argparse
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import check_common
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RECORDING = check_common.GOLDEN_DIR / "yam_replay.hdf5"
RECORDING_BLOB = "51ff33cc01f18611939bf5f74e061a9d4b9c8a86"
OUTPUT_NAMES = ("yam_lerobot.npz",)
SIDES = ("left", "right")
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "left_finger")
STATE_NAMES = tuple(f"{side}_{joint.removeprefix('left_')}.pos" for side in SIDES for joint in JOINTS)


@contextmanager
def rendered_frames():
    products = set()
    interface = _syntheticdata.acquire_syntheticdata_interface()
    context = omni.usd.get_context()
    start_s = Fraction(*interface.get_rational_time_of_simulation(context.get_stage_id(), 0))

    def on_frame(event):
        path, numerator, denominator = interface.parse_rendered_simulation_event(
            event["product_path_handle"], event["results"]
        )[:3]
        if denominator > 0 and Fraction(numerator, denominator) > start_s:
            products.add(path)

    observer = get_eventdispatcher().observe_event(
        observer_name="check_yam_lerobot",
        event_name=context.stage_rendering_event_name(omni.usd.StageRenderingEventType.NEW_FRAME),
        on_event=on_frame,
    )
    try:
        yield products
    finally:
        observer.reset()


def measure_replay(replay, actions_rad_m: np.ndarray) -> np.ndarray:
    import carb.settings

    present = carb.settings.get_settings().get("/exts/omni.kit.renderer.core/present/enabled")
    if present is not False:
        raise check_common.CheckFailed(f"Expected synchronous camera delivery with the present thread off, found {present}")
    positions_rad_m = []
    create_env = replay.create_task_environment

    def measured_environment(**kwargs):
        env = create_env(seed=replay.args.seed, **kwargs)
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        arms = [env.scene[f"{side}_arm"] for side in SIDES]
        indices = [[arm.joint_names.index(name) for name in JOINTS] for arm in arms]
        cameras = {name: sensor for name, sensor in env.scene.sensors.items()
                   if isinstance(sensor, replay.Camera)}
        if len(cameras) != 3:
            raise check_common.CheckFailed(f"Expected three YAM cameras, found {list(cameras)}")
        step = env.step

        def measured_step(actions):
            row = len(positions_rad_m)
            before = {name: camera.frame.torch.item() for name, camera in cameras.items()}
            if not env.lerobot_recorder.is_recording():
                raise check_common.CheckFailed(f"Row {row} is outside a recording")
            if row >= len(actions_rad_m) or not np.array_equal(actions[0].cpu().numpy(), actions_rad_m[row]):
                raise check_common.CheckFailed(f"Unexpected source action at row {row}: {actions[0]}")
            with rendered_frames() as rendered:
                positions_rad_m.append(np.concatenate([
                    arm.data.joint_pos.torch[0, ids].clone().cpu().numpy() for arm, ids in zip(arms, indices)
                ]))
                result = step(actions)
            for name, camera in cameras.items():
                if camera._render_data.render_product.path not in rendered:
                    raise check_common.CheckFailed(f"Row {row}: {name} did not render")
                after = camera.frame.torch.item()
                if after <= before[name]:
                    raise check_common.CheckFailed(f"Row {row}: {name} frame {before[name]} to {after}")
                if not result[0]["policy"][f"{name}_rgb"].any().item():
                    raise check_common.CheckFailed(f"Row {row}: {name} returned an empty RGB image")
            return result

        env.step = measured_step
        return env

    with patch.object(replay, "create_task_environment", measured_environment):
        replay.main()
    if len(positions_rad_m) != len(actions_rad_m):
        raise check_common.CheckFailed(f"Expected {len(actions_rad_m)} replay steps, found {len(positions_rad_m)}")
    return np.stack(positions_rad_m)


def check_export(export: Path, lengths: tuple[int, ...], live_rad_m: np.ndarray, output: Path) -> None:
    info = json.loads((export / "meta/info.json").read_text())
    try:
        paths = [export / info["data_path"].format(episode_index=i, episode_chunk=i // info["chunks_size"])
                 for i in range(len(lengths))]
        found = set((export / "data").rglob("*.parquet"))
        if found != set(paths):
            raise check_common.CheckFailed(f"Missing or unexpected Parquet files: {sorted(found ^ set(paths))}")
        tables = tuple(pq.read_table(path) for path in paths)
        arrays = export_arrays(info, tables, lengths, live_rad_m)
    except KeyError as error:
        raise check_common.CheckFailed(f"{export}: missing export field {error}") from error
    np.savez(output / OUTPUT_NAMES[0], **arrays)
    print(f"[CHECK] {sum(lengths)} exported states match all 14 live positions")


def export_arrays(info: dict, tables: tuple[pa.Table, ...], lengths: tuple[int, ...],
                  live_rad_m: np.ndarray) -> dict[str, np.ndarray]:
    features = info["features"]
    names = features["observation.state"]["names"]
    if not isinstance(names, list) or sorted(names) != sorted(STATE_NAMES):
        raise check_common.CheckFailed(f"Expected each of {STATE_NAMES} once, found {names}")
    ordered_rad_m = live_rad_m[:, [STATE_NAMES.index(name) for name in names]]
    if info["total_episodes"] != len(lengths) or info["total_frames"] != sum(lengths):
        raise check_common.CheckFailed(f"Expected episodes of lengths {lengths}, found "
                                       f"{info['total_episodes']} episodes and {info['total_frames']} frames")
    arrays = {"fps": np.asarray(info["fps"]), "lengths": np.asarray(lengths)}
    for key, feature in features.items():
        arrays[f"{key}.shape"] = np.asarray(feature["shape"])
        arrays[f"{key}.names"] = np.asarray(json.dumps(feature["names"]))
        if key.startswith("observation.images."):
            for field in ("video_info", "info"):
                video = feature[field]
                shape = [video["video.height"], video["video.width"], video["video.channels"]]
                if shape != feature["shape"] or video["video.fps"] != info["fps"]:
                    raise check_common.CheckFailed(f"{key}: {field} disagrees with the feature shape or fps: {video}")

    offset = 0
    for episode, (table, length) in enumerate(zip(tables, lengths, strict=True)):
        if not np.array_equal(table["episode_index"].to_numpy(), np.full(length, episode)):
            raise check_common.CheckFailed(f"Episode {episode}: expected {length} rows")
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(length)):
            raise check_common.CheckFailed(f"Episode {episode}: expected frame indices 0 through {length - 1}")
        for key in ("action", "observation.state"):
            if table.column_names.count(key) != 1:
                raise check_common.CheckFailed(f"Episode {episode}: expected one {key}, found {table.column_names}")
            values = np.stack(table[key].to_numpy())
            if values.shape != (length, len(STATE_NAMES)) or values.dtype != np.float32:
                raise check_common.CheckFailed(f"Episode {episode}: expected {key} float32[{length}, 14], "
                                               f"found {values.dtype}{values.shape}")
            arrays[f"episode_{episode}.{key}"] = values
        saved_rad_m = arrays[f"episode_{episode}.observation.state"]
        expected_rad_m = ordered_rad_m[offset:offset + length]
        if not np.array_equal(saved_rad_m, expected_rad_m):
            frame, column = np.argwhere(saved_rad_m != expected_rad_m)[0]
            raise check_common.CheckFailed(f"Episode {episode}, frame {frame}, {names[column]}: "
                                           f"exported {saved_rad_m[frame, column]!r}, "
                                           f"measured {expected_rad_m[frame, column]!r}")
        offset += length
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check the YAM LeRobot action replay export.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--recording", type=Path, default=RECORDING, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)

    script = check_common.REPO_ROOT / "scripts/replay_data.py"
    spec = importlib.util.spec_from_file_location("replay_data", script)
    replay = importlib.util.module_from_spec(spec)
    exit_code = 1
    try:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            recording = root / RECORDING.name
            shutil.copyfile(args.recording, recording)
            blob = subprocess.check_output(["git", "hash-object", "--no-filters", recording], text=True).strip()
            if blob != RECORDING_BLOB:
                raise check_common.CheckFailed(f"{args.recording}: expected blob {RECORDING_BLOB}, found {blob}")
            flags = ["--headless"] if args.headless else []
            if args.write_golden:
                argv = [sys.argv[0], *flags, "--recording", str(recording)]
                raise SystemExit(check_common.run_golden(OUTPUT_NAMES, argv, args))

            with h5py.File(recording, "r") as file:
                actions_rad_m = tuple(file[f"data/demo_{i}/actions"][()] for i in range(3))
            export = root / "export"
            argv = [
                str(script), *flags, "--dataset_file", str(recording), "--output_root", str(export),
                "--assets_root_path", str(check_common.REPO_ROOT / "objects"), "--replay_mode", "action",
                "--save_lerobot", "--enable_gripper_clamp", "--device", "cpu", "--seed", "0",
                "--enable_cameras", "--camera_renderer", "isaac_rtx", "--camera_width", "64", "--camera_height", "48",
                *check_common.golden_camera_args(),
                "--discard_first_n_frames", "0", "--discard_last_n_frames", "0",
            ]
            with patch.object(sys, "argv", argv):
                spec.loader.exec_module(replay)
                import omni.usd
                from carb.eventdispatcher import get_eventdispatcher
                from omni.syntheticdata import _syntheticdata
                from pxr import Usd, UsdGeom

                print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
                print(f"[CHECK] GPU {replay.torch.cuda.get_device_name(0)}")
                live_rad_m = measure_replay(replay, np.concatenate(actions_rad_m))
            output = args.output_dir or root
            check_export(export, tuple(map(len, actions_rad_m)), live_rad_m, output)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if hasattr(replay, "simulation_app"):
            if sys.exception() is not None:
                traceback.print_exc()
                exit_code = 1
            replay.simulation_app.close(exit_code)
    raise SystemExit(exit_code)

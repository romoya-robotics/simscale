import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import check_common
import check_yam_lerobot as lerobot
import h5py
import numpy as np

OUTPUT_NAMES = ("yam_demos.npz",)
CHECKS = Path(lerobot.__file__).resolve().parent


class Demo(Enum):
    PutPotOnCooktop = "pot_000000"
    HangMugOnTree = "mug_teacup_000000"
    PutChargerInDrawer = "cabinet_000000"

    @property
    def source(self) -> Path:
        return CHECKS / "data/demos" / self.name / "human_source"


def export_files(demo: Demo, folder: Path) -> dict[str, np.ndarray]:
    lengths = check_common.read_arrays(folder / lerobot.OUTPUT_NAMES[0])["lengths"]
    export = folder / "export"
    info = json.loads((export / "meta/info.json").read_text())
    cameras = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    if len(cameras) != 3:
        raise check_common.CheckFailed(f"{demo.name}: expected three video features, found {cameras}")
    expected = {
        info["video_path"].format(episode_chunk=i // info["chunks_size"], video_key=key, episode_index=i)
        for key in cameras for i in range(len(lengths))
    }
    videos = {path.relative_to(export).as_posix() for path in export.rglob("*.mp4")}
    if videos != expected:
        raise check_common.CheckFailed(f"{demo.name}: missing or unexpected videos: {sorted(videos ^ expected)}")
    arrays = {}
    for path in sorted(export.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            if not data:
                raise check_common.CheckFailed(f"Empty export file: {path}")
            arrays[f"{demo.name}/{path.relative_to(export).as_posix()}"] = np.frombuffer(data, dtype=np.uint8)
    return arrays


def run_demos(args: argparse.Namespace, flags: list[str]) -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        arrays = {}
        for demo in Demo:
            folder = root / demo.name
            command = [sys.executable, __file__, *flags, "--demo", demo.name, "--output-dir", str(folder)]
            if code := subprocess.run(command).returncode:
                print(f"[CHECK] {demo.name} exited {code}")
                return code
            arrays.update(export_files(demo, folder))
        output = args.output_dir or root
        np.savez(output / OUTPUT_NAMES[0], **arrays)
        print(f"[CHECK] {len(arrays)} export files across {len(Demo)} YAM tasks")
        with nullcontext() if args.output_dir else check_common.golden_files(write=False):
            return check_common.finish_outputs(OUTPUT_NAMES, output, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check all three YAM teleoperation exports.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--demo", choices=Demo.__members__, help=argparse.SUPPRESS)
    args = parser.parse_args()
    flags = ["--headless"] if args.headless else []
    if args.demo and args.output_dir is None:
        parser.error("--demo requires --output-dir")
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        with patch.dict(os.environ, PYTHONPATH=""):
            raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], *flags], args, helper=Path(lerobot.__file__)))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)
    if args.demo is None:
        raise SystemExit(run_demos(args, flags))

    demo = Demo[args.demo]
    recording = demo.source / "teleop" / f"{demo.value}.hdf5"
    with h5py.File(recording, "r") as file:
        actions_rad_m = tuple(file[f"data/demo_{i}/actions"][()] for i in range(3))
    export = args.output_dir / "export"
    script = check_common.REPO_ROOT / "scripts/replay_data.py"
    argv = [
        str(script), *flags, "--task", f"{demo.name}-v0", "--dataset_file", str(recording),
        "--output_root", str(export), "--assets_root_path", str(demo.source / "objects"),
        "--replay_mode", "action", "--save_lerobot", "--enable_gripper_clamp", "--device", "cpu", "--seed", "0",
        "--enable_cameras", "--camera_renderer", "isaac_rtx", "--camera_width", "64", "--camera_height", "48",
        *check_common.golden_camera_args(),
        "--deterministic", "--discard_first_n_frames", "0", "--discard_last_n_frames", "0",
    ]
    spec = importlib.util.spec_from_file_location("replay_data", script)
    replay = importlib.util.module_from_spec(spec)
    exit_code = 1
    try:
        with patch.object(sys, "argv", argv):
            spec.loader.exec_module(replay)
            import omni.usd
            from carb.eventdispatcher import get_eventdispatcher
            from omni.syntheticdata import _syntheticdata
            from pxr import Usd, UsdGeom

            print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
            print(f"[CHECK] GPU {replay.torch.cuda.get_device_name(0)}")
            with patch.multiple(lerobot, create=True, omni=omni, get_eventdispatcher=get_eventdispatcher,
                                _syntheticdata=_syntheticdata, Usd=Usd, UsdGeom=UsdGeom):
                live_rad_m = lerobot.measure_replay(replay, np.concatenate(actions_rad_m))
        lerobot.check_export(export, tuple(map(len, actions_rad_m)), live_rad_m, args.output_dir)
        exit_code = 0
    finally:
        if hasattr(replay, "simulation_app"):
            if sys.exception() is not None:
                traceback.print_exc()
                exit_code = 1
            replay.simulation_app.close(exit_code)
    raise SystemExit(exit_code)

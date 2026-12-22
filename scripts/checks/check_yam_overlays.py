import argparse
import importlib.metadata
import json
import sys
import tempfile
import traceback
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import check_common
import numpy as np
import torch
from isaaclab.utils.seed import configure_seed
from PIL import Image

OUTPUT_NAMES = ("yam_overlays.npz",)
ASSETS = MappingProxyType({
    "pot": check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000",
    "cooktop": check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000",
})


@dataclass(frozen=True)
class Capture:
    pixels: np.ndarray
    poses_xyz_m_xyzw: torch.Tensor

    def __post_init__(self) -> None:
        if self.pixels.shape != (64, 64, 3) or self.pixels.dtype != np.uint8:
            raise ValueError(f"Invalid RGB capture: {self.pixels.shape} {self.pixels.dtype}")
        if self.poses_xyz_m_xyzw.shape != (len(ASSETS), 7) or not torch.isfinite(self.poses_xyz_m_xyzw).all():
            raise ValueError(f"Invalid capture poses: {self.poses_xyz_m_xyzw}")


def check_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        np.testing.assert_equal((image.format, image.mode, image.size), ("PNG", "RGB", (64, 64)), err_msg=str(path))
        if image.getbbox() is None:
            raise check_common.CheckFailed(f"{path}: all pixels are black")
        return np.array(image)


def rendered_frames(patches: ExitStack):
    frame_times_s = {}
    interface = _syntheticdata.acquire_syntheticdata_interface()
    context = omni.usd.get_context()

    def now_s():
        return Fraction(*interface.get_rational_time_of_simulation(context.get_stage_id(), 0))

    def on_frame(event):
        path, num, den = interface.parse_rendered_simulation_event(event["product_path_handle"], event["results"])[:3]
        if den > 0:
            frame_times_s[path] = Fraction(num, den)

    observer = get_eventdispatcher().observe_event(
        observer_name="check_yam_overlays",
        event_name=context.stage_rendering_event_name(omni.usd.StageRenderingEventType.NEW_FRAME),
        on_event=on_frame,
    )
    patches.callback(observer.reset)
    return frame_times_s, now_s


@contextmanager
def checked_steps(expected_steps: int, *, captures: tuple[Path, ...], warmup_steps: int | None = None):
    print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
    print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
    configure_seed(0)
    create_env = task_creation.create_task_environment
    steps = 0
    saved: list[Capture] = []

    def checked_env(*, seed: int, **kwargs):
        np.testing.assert_equal(seed, 0, err_msg="Environment creation seed")
        env = create_env(seed=seed, **kwargs)
        np.testing.assert_equal(env.cfg.seed, 0, err_msg="Environment configuration seed")
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        cameras = {name: sensor for name, sensor in env.scene.sensors.items() if isinstance(sensor, Camera)}
        if len(cameras) != 3 or "top_camera" not in cameras:
            raise check_common.CheckFailed(f"Expected three YAM cameras including top_camera, found {list(cameras)}")
        step = env.step
        frame_times_s, now_s = rendered_frames(patches)
        top = cameras["top_camera"]

        def snapshot() -> Capture:
            pixels = top.data.output["rgb"].torch[0, ..., :3].cpu().numpy().copy()
            return Capture(pixels, torch.stack([env.scene[role].data.root_pose_w.torch[0] for role in ASSETS]))

        def checked_save(image, path, *args, **kwargs):
            index = len(saved)
            if index >= len(captures) or Path(path) != captures[index]:
                raise check_common.CheckFailed(f"Capture {index}: unexpected destination {path}")
            np.testing.assert_equal(frame_times_s.get(top._render_data.render_product.path), now_s(),
                                    err_msg=f"Capture {index}: top camera render time in seconds")
            capture = snapshot()
            np.testing.assert_array_equal(np.asarray(image), capture.pixels, err_msg=f"Top camera capture {index}")
            save(image, path, *args, **kwargs)
            saved.append(capture)
            frame_times_s.clear()

        def checked_step(actions):
            nonlocal steps
            before = {name: camera.frame.torch.item() for name, camera in cameras.items()}
            frame_times_s.clear()
            start_s = now_s()
            result = step(actions)
            for name, camera in cameras.items():
                if frame_times_s.get(camera._render_data.render_product.path, start_s) <= start_s:
                    raise check_common.CheckFailed(f"Step {steps}: {name} did not render")
                after = camera.frame.torch.item()
                if after <= before[name]:
                    raise check_common.CheckFailed(f"Step {steps}: {name} frame {before[name]} to {after}")
            steps += 1
            if steps == warmup_steps:
                reset.assert_called_once_with(seed=0)
                patches.callback(reset.assert_called_once)
                saved.append(snapshot())
            frame_times_s.clear()
            return result

        if warmup_steps is None:
            save = Image.Image.save
            patches.enter_context(patch.object(Image.Image, "save", checked_save))
        else:
            reset = patches.enter_context(patch.object(env, "reset", wraps=env.reset))
        patches.enter_context(patch.object(env, "step", checked_step))
        return env

    factory = partial(checked_env, seed=0) if warmup_steps is None else checked_env
    with ExitStack() as patches, patch.object(task_creation, "create_task_environment", factory):
        yield saved
    np.testing.assert_equal(steps, expected_steps, err_msg="Environment step count")
    np.testing.assert_equal(len(saved), len(captures), err_msg="Top camera capture count")
    for path, capture in zip(captures, saved, strict=True):
        np.testing.assert_array_equal(check_png(path), capture.pixels, err_msg=str(path))


def run(directory: Path, output: Path) -> None:
    cfg = PlacementCaptureCfg(num_episodes=50, base_seed=0, device="cpu", camera_width=64, camera_height=64,
                              camera_renderer="isaac_rtx")
    paths = tuple(directory / f"top_camera/episode_{i:03d}.png" for i in range(cfg.num_episodes))
    with checked_steps(cfg.num_episodes * cfg.stabilization_steps, captures=paths) as saved:
        capture_placements("PutPotOnCooktop-v0", ASSETS.copy(), directory, cfg)

    episodes = json.loads((directory / "manifest.json").read_text())["episodes"]
    np.testing.assert_equal(len(episodes), cfg.num_episodes, err_msg="Manifest episode count")
    for index, (episode, path, capture) in enumerate(zip(episodes, paths, saved, strict=True)):
        expected = index, cfg.base_seed + index, str(path.relative_to(directory))
        np.testing.assert_equal((episode["episode_index"], episode["seed"], episode["image"]), expected, str(path))
        for role, live in zip(ASSETS, capture.poses_xyz_m_xyzw, strict=True):
            pose = episode[f"{role}_pose"]
            label = f"Episode {index} {role} at image save"
            x, y, z, w = live[3:]
            yaw_rad = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)).item()
            np.testing.assert_equal(pose["position_world_m"], live[:3].tolist(), err_msg=label)
            np.testing.assert_equal(pose["quaternion_world_wxyz"], convert_quat(live[3:], to="wxyz").tolist(), err_msg=label)
            np.testing.assert_equal(pose["yaw_world_rad"], yaw_rad, err_msg=label)

    arrays = {}
    for role in ASSETS:
        poses = [episode[f"{role}_pose"] for episode in episodes]
        for field, shape in (("position_world_m", (3,)), ("quaternion_world_wxyz", (4,)), ("yaw_world_rad", ())):
            values = np.asarray([pose[field] for pose in poses])
            if values.shape != (cfg.num_episodes, *shape) or values.dtype != np.float64:
                raise check_common.CheckFailed(f"Invalid {role} {field}: {values.dtype} {values.shape}")
            arrays[f"{role}_{field}"] = values
    np.savez(output / OUTPUT_NAMES[0], **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM pot and cooktop placement captures.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], "--headless"], args))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)

    from simscale.envs.launcher import add_simulation_args, launch_app

    launcher = argparse.ArgumentParser()
    add_simulation_args(launcher)
    flags = ["--headless"] if args.headless else []
    exit_code = 1
    app = launch_app(launcher.parse_args([
        *flags, "--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx",
        *check_common.golden_camera_args(),
    ]))
try:
    import omni.usd
    from carb.eventdispatcher import get_eventdispatcher
    from isaaclab.sensors import Camera
    from isaaclab.utils.math import convert_quat
    from omni.syntheticdata import _syntheticdata
    from pxr import Usd, UsdGeom

    from simscale.evaluation.overlays import PlacementCaptureCfg, capture_placements
    from simscale.utils import task_creation

    if __name__ == "__main__":
        with tempfile.TemporaryDirectory() as folder:
            output = args.output_dir or Path(folder)
            run(Path(folder), output)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
finally:
    if __name__ == "__main__":
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)

if __name__ == "__main__":
    raise SystemExit(exit_code)

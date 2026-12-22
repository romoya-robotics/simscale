import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from contextlib import closing, contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path

import check_common
import numpy as np
import torch
from isaaclab.utils.math import quat_from_matrix
from isaaclab.utils.seed import configure_seed

OUTPUT_NAMES = ("yam_policy.npz",)
PROGRAM = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
TIMEOUT_STEPS = 540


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
        observer_name="check_yam_policy",
        event_name=context.stage_rendering_event_name(omni.usd.StageRenderingEventType.NEW_FRAME),
        on_event=on_frame,
    )
    try:
        yield products
    finally:
        observer.reset()


def episode(env, policy, cameras, program: check_common.ReplayProgram, sequence: int) -> np.ndarray:
    env.reset(seed=0)
    for name, poses in (("pot", program.pot_pose), ("cooktop", program.cooktop_pose)):
        pose = torch.as_tensor(poses[sequence:sequence + 1], device=env.device, dtype=torch.float32)
        root_pose = torch.cat((pose[:, :3, 3], quat_from_matrix(pose[:, :3, :3])), dim=-1)
        env.scene[name].write_root_pose_to_sim_index(root_pose=root_pose)
        env.scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    refresh_replay_observations(env, cameras.values(), torch.tensor([0], device=env.device), num_renders=4)
    observations = env.obs_buf
    actions_rad_m = []
    for step in range(env.max_episode_length):
        label = f"Sequence {sequence}, step {step}"
        action_rad_m = policy.act({**observations, "task_description": "put the pot on the cooktop"})
        if (variant := policy.model.variants.item()) != sequence:
            raise check_common.CheckFailed(f"{label}: PotProgram selected sequence {variant}")
        if action_rad_m.shape != (1, 14) or not action_rad_m.is_floating_point():
            raise check_common.CheckFailed(f"{label}: expected 14 floating-point targets, found {action_rad_m}")
        actions_rad_m.append(action_rad_m[0].cpu().numpy().copy())
        before = {name: camera.frame.torch.item() for name, camera in cameras.items()}
        with rendered_frames() as rendered:
            observations, _, terminated, truncated, _ = env.step(action_rad_m)
        done = terminated.item() or truncated.item()
        for name, camera in cameras.items():
            if camera._render_data.render_product.path not in rendered:
                raise check_common.CheckFailed(f"{label}: {name} did not render")
            after = camera.frame.torch.item()
            if after <= (0 if done else before[name]):
                raise check_common.CheckFailed(f"{label}: {name} frame {before[name]} to {after}")
            image = observations["policy"][f"{name}_rgb"]
            if image.shape != (1, 64, 64, 3) or not image.any().item():
                raise check_common.CheckFailed(f"{label}: {name} invalid RGB image of shape {image.shape}")
        if done:
            policy.on_episode_end(0)
            return np.stack(actions_rad_m)
    raise check_common.CheckFailed(f"Sequence {sequence} did not finish in {env.max_episode_length} steps")


def run(output: Path, program: check_common.ReplayProgram) -> None:
    assets = {
        "pot": str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000"),
        "cooktop": str(check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000"),
    }
    env = create_task_environment(
        task_name="PutPotOnCooktop-v0", assets_instance_paths=assets, mode="evaluation",
        num_envs=1, device="cpu", seed=0, init_joint_pos_randomization=0.0, timeout_steps=TIMEOUT_STEPS,
        observation_modalities=["rgb", "proprioception"], enable_camera_rendering=True,
        camera_width=64, camera_height=64, camera_renderer="isaac_rtx",
    )
    with closing(env):
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        cameras = {name: sensor for name, sensor in env.scene.sensors.items() if isinstance(sensor, Camera)}
        if len(cameras) != 3:
            raise check_common.CheckFailed(f"Expected three YAM cameras, found {list(cameras)}")
        model = PotProgram(env, index=0, config={})
        with closing(YamActionChunkPolicy(model, num_envs=env.num_envs, device=env.device)) as policy:
            actions_rad_m = {
                f"actions_rad_m_{i}": episode(env, policy, cameras, program, i) for i in range(len(program.lengths))
            }
            np.savez(output / OUTPUT_NAMES[0], **actions_rad_m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check the three closed-loop YAM pot episodes.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], "--headless"], args))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)

    from simscale.envs.launcher import add_simulation_args, launch_app

    program = check_common.read_replay_program(PROGRAM, expected_width=14)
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
        from omni.syntheticdata import _syntheticdata
        from pxr import Usd, UsdGeom

        from simscale.evaluation.programs.scripted_policy import PotProgram
        from simscale.evaluation.yam_policy_wrapper import YamActionChunkPolicy
        from simscale.utils.replay import refresh_replay_observations
        from simscale.utils.task_creation import create_task_environment

        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
        print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
        configure_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            output = args.output_dir or Path(folder)
            run(output, program)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)
    raise SystemExit(exit_code)

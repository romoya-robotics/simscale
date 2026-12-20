import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

import check_common
import numpy as np

TASK = "PutPotOnCooktop-v0"
OUTPUT_NAMES = ("yam_replay.hdf5", "yam_replay_targets.npz")
HDF5_NAME, TARGETS_NAME = OUTPUT_NAMES
PROGRAM = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
ARMS = ("left_arm", "right_arm")
ASSETS = (("pot", str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000")),
          ("cooktop", str(check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000")))


def assert_replay_recording(folder: Path, program: check_common.ReplayProgram) -> None:
    root = {"root_pose": 7, "root_velocity": 6}
    joints = root | {"joint_position": 8, "joint_velocity": 8}
    states = {f"articulation/{arm}/{key}": size for arm in ARMS for key, size in joints.items()}
    states.update({f"rigid_object/{name}/{key}": size for name, _ in ASSETS for key, size in root.items()})
    widths = {f"{group}/{key}": size for group in ("initial_state", "states") for key, size in states.items()}
    for side in ("left", "right"):
        widths[f"obs/{side}_arm_joint_pos"], widths[f"obs/{side}_gripper_state"] = 6, 1
    check_common.assert_recording_metadata(folder / HDF5_NAME, dict(ASSETS), TASK, read_asset_paths)
    check_common.assert_recording(folder / HDF5_NAME, program, widths)
    program.assert_targets(check_common.read_arrays(folder / TARGETS_NAME), len(ARMS), joints["joint_position"])


@contextmanager
def checked_output(parser: argparse.ArgumentParser) -> Iterator[tuple[Path, check_common.ReplayProgram]]:
    args = parser.parse_args()
    if args.device != "cpu":
        parser.error(f"YAM replay requires --device cpu, found {args.device}")
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    program = check_common.read_replay_program(PROGRAM, expected_width=14)
    with nullcontext() if args.output_dir else check_common.golden_files(write=False):
        args.output_dir = check_common.create_output_dir(parser, args.output_dir)
        if args.output_dir is None:
            assert_replay_recording(check_common.GOLDEN_DIR, program)
        exit_code = 1
        app = launch_app(args)
        try:
            print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
            print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
            with tempfile.TemporaryDirectory() as temporary:
                output = args.output_dir or Path(temporary)
                yield output, program
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
        finally:
            if sys.exception() is not None:
                traceback.print_exc()
                exit_code = 1
            app.close(exit_code)


def place_object(env, name: str, pose_m: np.ndarray) -> None:
    matrix = torch.as_tensor(pose_m.astype(np.float32, copy=False), device=env.device)[None]
    root_pose = torch.cat((matrix[:, :3, 3], pose_math.quat_from_matrix(matrix[:, :3, :3])), dim=-1)
    env.scene[name].write_root_pose_to_sim_index(root_pose=root_pose)
    env.scene[name].write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))


def replay(output_dir: Path, program: check_common.ReplayProgram, create_task_environment, recorder_type,
           usd, usd_geom) -> None:
    assets = dict(ASSETS)
    env = create_task_environment(task_name=TASK, assets_instance_paths=assets, init_joint_pos_randomization=0.0,
                                  mode="teleoperation", device="cpu", seed=0, enable_gripper_grasp_clamp=True,
                                  enable_grasp_ray_viz=False, disable_default_recorder=True)
    with closing(env):
        env.cfg.env_name = TASK
        check_common.assert_layer_units(env.sim.stage, usd, usd_geom)
        env.cfg.recorders = type(env.cfg)().recorders
        recorder = recorder_type(env, output_dir=str(output_dir), output_filename=Path(HDF5_NAME).stem,
                                 demos_per_asset=len(program.lengths), flush_every_n_steps=100)
        with closing(recorder):
            recorder.set_recording_assets(assets)
            env.reset(seed=0)
            outputs = {"physics_dt_s": np.float64(env.physics_dt), "decimation": np.int64(env.cfg.decimation)}
            for sequence in range(len(program.lengths)):
                place_object(env, "pot", program.pot_pose[sequence])
                place_object(env, "cooktop", program.cooktop_pose[sequence])
                if not recorder.start_recording():
                    raise check_common.CheckFailed(f"Sequence {sequence}: recording did not start")
                targets = []
                for action in program.sequence_actions(sequence):
                    recorder.step(torch.as_tensor(action[None], device=env.device))
                    targets.append([env.scene[arm].actuators.target_command.position.torch[0].cpu().numpy().copy()
                                    for arm in ARMS])
                if not recorder.save_trajectory():
                    raise check_common.CheckFailed(f"Sequence {sequence}: recording was not saved")
                targets = np.asarray(targets)
                if len(np.unique(targets.reshape(len(targets), -1), axis=0)) < 2:
                    raise check_common.CheckFailed(f"Sequence {sequence}: the joint targets do not change")
                outputs[f"joint_targets_{sequence}"] = targets
        np.savez(output_dir / TARGETS_NAME, **outputs)
        assert_replay_recording(output_dir, program)
        print(f"[CHECK] physics dt {env.physics_dt!r} s, decimation {env.cfg.decimation}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check three YAM pot replays against the baseline.")
    check_common.add_check_args(parser)
    if "--write-golden" in sys.argv[1:]:
        parser.epilog = "Use --help alone to see all simulator options."
        mode, flags = parser.parse_known_args()
        if mode.write_golden:
            raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], *flags], mode))

    import isaaclab.utils.math as pose_math
    import torch

    from simscale.datasets.metadata import read_asset_paths
    from simscale.envs.launcher import add_simulation_args, launch_app

    add_simulation_args(parser)
    parser.set_defaults(device="cpu", camera_renderer="isaac_rtx")
    with checked_output(parser) as (output_dir, program):
        from pxr import Usd, UsdGeom

        from simscale.teleoperation.teleop_server import TeleopManagerWrapper
        from simscale.utils.task_creation import create_task_environment

        replay(output_dir, program, create_task_environment, TeleopManagerWrapper, Usd, UsdGeom)

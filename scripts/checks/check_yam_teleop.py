import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from pathlib import Path

import check_common
import numpy as np
import portal
import torch
from isaaclab.utils.math import quat_from_matrix
from isaaclab.utils.seed import configure_seed

TASK = "PutPotOnCooktop-v0"
OUTPUT_NAMES = ("yam_teleop.npz",)
PROGRAM = check_common.REPO_ROOT / "simscale/evaluation/programs/data/pot_000000.npz"
ASSETS = (
    ("pot", "objects/Pot_eval/cooking_pot_000000"),
    ("cooktop", "objects/Cooktop_eval/induction_cooktop_000000"),
)
ARMS = ("left_arm", "right_arm")


def capture(output: Path) -> None:
    program = check_common.read_replay_program(PROGRAM, expected_width=14)
    assets = {name: str(check_common.REPO_ROOT / path) for name, path in ASSETS}
    portal.setup(host="127.0.0.1")
    env = create_task_environment(
        task_name=TASK, assets_instance_paths=assets, mode="teleoperation", device="cpu", seed=0,
        init_joint_pos_randomization=0.0, enable_grasp_ray_viz=False, disable_default_recorder=True,
    )
    with closing(env):
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        env.reset(seed=0)
        for name, poses in (("pot", program.pot_pose), ("cooktop", program.cooktop_pose)):
            matrix = torch.as_tensor(poses[0], dtype=torch.float32, device=env.device)[None]
            root_pose = torch.cat((matrix[:, :3, 3], quat_from_matrix(matrix[:, :3, :3])), dim=-1)
            body = env.scene[name]
            body.write_root_pose_to_sim_index(root_pose=root_pose)
            body.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))

        rpc = BimanualRPCServer(env)
        portal_server = PortalSimServer(rpc, port=0)
        targets_rad_m, positions_rad_m = [], []
        with portal_server._server as server, ThreadPoolExecutor(max_workers=2) as clients:
            command = server.methods["command_bimanual_joint_pos"].workfn
            read_positions = server.methods["get_joint_pos"].workfn
            read_observations = server.methods["get_observations"].workfn
            env.cfg.from_dict({"_robot_spec": {"raw": {"gripper": {"left_finger_open_pos": -0.03}}}})
            np.testing.assert_equal(env.cfg._robot_spec.finger_open("left"), -0.03)
            limits = clients.submit(server.methods["get_gripper_limits"].workfn)
            while wait([limits], timeout=0.001).not_done:
                portal_server.process_pending_requests()
            np.testing.assert_equal(limits.result(), {"left": [0.0, -0.0475], "right": [0.0, -0.0475]})
            for step, action_rad_m in enumerate(program.sequence_actions(0)):
                command(action_rad_m)
                if portal_server.process_pending_requests():
                    raise check_common.CheckFailed(f"Teleoperation step {step} was interrupted")
                np.testing.assert_array_equal(
                    rpc.get_combined_action().cpu().numpy(), action_rad_m[None], err_msg=f"RPC command at step {step}",
                )
                rpc.step_with_commands()
                targets_rad_m.append(np.stack([
                    env.scene[name].actuators.target_command.position.torch[0].cpu().numpy().copy() for name in ARMS
                ]))
                reads = (clients.submit(read_positions), clients.submit(read_observations))
                while wait(reads, timeout=0.001).not_done:
                    portal_server.process_pending_requests()
                position_rad_m = reads[0].result().copy()
                observations = reads[1].result()
                np.testing.assert_array_equal(
                    position_rad_m, observations["joint_pos"], err_msg=f"RPC positions at step {step}",
                )
                for side, arm_rad_m in zip(("left", "right"), np.split(position_rad_m, 2), strict=True):
                    np.testing.assert_array_equal(
                        arm_rad_m, observations[f"{side}_joint_pos"], err_msg=f"{side} RPC positions at step {step}",
                    )
                positions_rad_m.append(position_rad_m)

    np.savez(
        output / OUTPUT_NAMES[0],
        joint_targets_rad_m=np.stack(targets_rad_m),
        joint_positions_rad_m=np.stack(positions_rad_m),
    )
    print(f"[CHECK] {len(positions_rad_m)} teleoperation steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM teleoperation against the baseline.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], "--headless"], args))
    if args.output_dir is not None:
        args.output_dir = args.output_dir.parent.resolve() / args.output_dir.name
        if args.output_dir.is_relative_to(check_common.GOLDEN_DIR.resolve()):
            parser.error(f"--output-dir must be outside the golden directory, found {args.output_dir}")
        args.output_dir.mkdir(parents=True)

    from simscale.envs.launcher import add_simulation_args, launch_app
    from simscale.teleoperation.portal_server import PortalSimServer

    launcher = argparse.ArgumentParser()
    add_simulation_args(launcher)
    flags = ["--headless"] if args.headless else []
    exit_code = 1
    app = launch_app(launcher.parse_args([*flags, "--device", "cpu", "--camera_renderer", "isaac_rtx"]))
    try:
        from pxr import Usd, UsdGeom

        from simscale.teleoperation.teleop_server import BimanualRPCServer
        from simscale.utils.task_creation import create_task_environment

        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
        print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
        configure_seed(0)
        with tempfile.TemporaryDirectory() as temporary:
            output = args.output_dir or Path(temporary)
            capture(output)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)
    raise SystemExit(exit_code)

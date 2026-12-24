import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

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


def check_gripper_reset() -> None:
    root = check_common.REPO_ROOT / "scripts/checks/data/demos/PutChargerInDrawer/human_source/objects"
    assets = {"charger": str(root / "Charger/charger_000000"), "cabinet": str(root / "Cabinet/two_drawer_cabinet_000000")}
    robot = {"gripper": {"left_finger_open_pos": 0.0, "left_finger_closed_pos": -0.0475, "right_finger_open_pos": -0.03}}

    def task(overrides, noise=0.0):
        return make_task_env(PutChargerInDrawerManagerEnvCfg, lambda cfg, **kw: cfg, env_name="PutChargerInDrawer-v0",
                             assets_instance_paths=assets, mode="replay", device="cpu", seed=0, num_envs=2, config_overrides=overrides,
                             init_joint_pos_randomization=noise, disable_default_recorder=True, observation_modalities=["proprioception"])

    patched = task({"robot": {"gripper": {"right_finger_open_pos": -0.04}}})
    patched.from_dict(migrate_robot_config({"_robot_spec": {"raw": robot}}))
    np.testing.assert_equal(build_yam_articulation(patched._robot_spec).init_state.joint_pos["left_finger"], 0.0)
    restored = task({"robot": {"gripper": {"right_finger_open_pos": -0.035}}})
    saved = patched.to_dict()
    del saved["cabinet_descriptor"]
    restored.from_dict(migrate_robot_config(saved))
    randomized = task({"robot": robot}, noise=0.01)
    patched.scene.left_arm.init_state.joint_pos.update(left_finger=-0.02, right_finger=-0.02)
    explicit = task({"robot": robot})
    explicit.scene.left_arm.init_state.joint_pos.update(left_finger=-0.0475, right_finger=-0.0475)
    explicit.scene.right_arm.init_state.joint_pos.update(left_finger=-0.01, right_finger=-0.01)
    edited = task({})
    edited.from_dict(migrate_robot_config({"_robot_spec": {"raw": robot}}))
    edited.scene.left_arm.init_state.joint_pos.update(left_finger=-0.0475, right_finger=-0.0475)
    edited.scene.right_arm.init_state.joint_pos["left_finger"] = -0.03
    edited_saved = edited.to_dict()
    del edited_saved["cabinet_descriptor"]
    reloaded = task({})
    post_start, consecutive = task({"robot": robot}), task({"robot": robot})
    reloaded.from_dict(migrate_robot_config(edited_saved))
    legacy, override = task({"robot": robot}), task({"robot": robot})
    del saved["_gripper_defaults_m"]
    for name in ARMS:
        saved["scene"][name]["init_state"]["joint_pos"].update(left_finger=-0.0475, right_finger=-0.0475)
    legacy.from_dict(migrate_robot_config(saved))
    override.from_dict(migrate_robot_config(saved))
    override.scene.left_arm.init_state.joint_pos.update(left_finger=-0.0475, right_finger=-0.0475)
    for cfg, left_m, right_m in (
        (task({"robot": robot}), 0.0, -0.03), (patched, -0.02, -0.03), (restored, 0.0, -0.03),
        (randomized, None, None), (legacy, 0.0, -0.03), (explicit, -0.0475, -0.01),
        (edited, -0.0475, -0.03), (reloaded, -0.0475, -0.03), (override, -0.0475, -0.03), (post_start, 0.0, -0.03),
        (consecutive, 0.0, -0.03),
    ):
        with closing(PutChargerInDrawerManager(cfg)) as env:
            check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
            if cfg is edited:
                saved = env.cfg.to_dict()
                arm = {"init_state": saved["scene"]["right_arm"]["init_state"]}
                imported = migrate_robot_config({"_gripper_defaults_m": saved["_gripper_defaults_m"], "scene": {"right_arm": arm}})
                consecutive.from_dict({"scene": {"right_arm": {"init_state": {"joint_pos": {"right_finger": -0.01}}}}})
                consecutive.from_dict(imported)
                post_start.from_dict(imported)
                post_start.scene.right_arm.init_state.joint_pos["right_finger"] = -0.03
                post_start.from_dict({"_robot_spec": {"raw": {"gripper": {"right_finger_open_pos": -0.035}}}})
            env.reset(seed=0, warm_up=cfg is not randomized)
            if cfg is not randomized:
                for name, initial_m in zip(ARMS, (left_m, right_m), strict=True):
                    arm = env.scene[name]
                    ids = [arm.joint_names.index(joint) for joint in ("left_finger", "right_finger")]
                    np.testing.assert_array_equal(arm.data.joint_pos.torch[0, ids].tolist(), [np.float32(initial_m)] * 2)
            hold = YamActionLayout.hold_position(env)
            close = hold.clone()
            close[:, YamActionLayout.RIGHT_GRIPPER] = 0.0
            contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            with patch.object(env.robot, "is_grasping", return_value=(~contact, contact)), patch.object(
                env.robot.right_arm, "grasped_body_index", return_value=torch.zeros_like(contact, dtype=torch.long)
            ):
                for action, engage in ((hold, True), (close, True), (hold, False), (close, True), (hold, False)):
                    env.step(action)
                    np.testing.assert_equal(env.grasp_assists["right_handle"].engaged.tolist(), [engage, engage])
                env.reset(seed=0, env_ids=torch.tensor([0]))
                hold[0] = YamActionLayout.hold_position(env)[0]
                env.step(hold)
                np.testing.assert_equal(env.grasp_assists["right_handle"].engaged.tolist(), [True, False])
                if cfg is explicit:
                    env.reset(seed=0, warm_up=False)
                    state = deepcopy(env.scene.get_state(is_relative=False))
                    positions = state["articulation"]["right_arm"]["joint_position"]
                    for joint in ("left_finger", "right_finger"):
                        positions[:, env.scene["right_arm"].joint_names.index(joint)] = -0.02
                    env_ids = torch.arange(env.num_envs, device=env.device)
                    restore_action_initial_state(env.scene, state, env_ids)
                    refresh_replay_observations(env, [], env_ids)
                    action = YamActionLayout.hold_position(env)
                    np.testing.assert_array_equal(action[:, YamActionLayout.RIGHT_GRIPPER].tolist(), [np.float32(-0.02)] * 2)
                    action[1, YamActionLayout.RIGHT_GRIPPER] = -0.025
                    env.step(action)
                    np.testing.assert_equal(env.grasp_assists["right_handle"].engaged.tolist(), [True, False])
                    env.reset_to(state, env_ids=env_ids)
                    action = YamActionLayout.hold_position(env)
                    action[0, YamActionLayout.RIGHT_GRIPPER] = -0.025
                    env.step(action)
                    np.testing.assert_equal(env.grasp_assists["right_handle"].engaged.tolist(), [False, True])


def capture(output: Path) -> None:
    program = check_common.read_replay_program(PROGRAM, expected_width=14)
    assets = {name: str(check_common.REPO_ROOT / path) for name, path in ASSETS}
    portal.setup(host="127.0.0.1")
    env = create_task_environment(
        task_name=TASK, assets_instance_paths=assets, mode="teleoperation", device="cpu", seed=0,
        config_overrides={"robot": {"gripper": {"left_finger_closed_pos": np.int64(0)}}},
        init_joint_pos_randomization=0.0, enable_grasp_ray_viz=False, disable_default_recorder=True,
    )
    with closing(env):
        np.testing.assert_equal(type(env.cfg._resolved_config["robot"]["gripper"]["left_finger_closed_pos"]), float)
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
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)

    from simscale.envs.launcher import add_simulation_args, launch_app
    from simscale.teleoperation.portal_server import PortalSimServer

    launcher = argparse.ArgumentParser()
    add_simulation_args(launcher)
    flags = ["--headless"] if args.headless else []
    exit_code = 1
    app = launch_app(launcher.parse_args([*flags, "--device", "cpu", "--camera_renderer", "isaac_rtx"]))
    try:
        from pxr import Usd, UsdGeom

        from simscale.envs.tasks.put_charger_in_drawer_manager import PutChargerInDrawerManager
        from simscale.envs.tasks.put_charger_in_drawer_manager_cfg import PutChargerInDrawerManagerEnvCfg
        from simscale.envs.tasks.yam_bimanual_env import make_task_env
        from simscale.robot.spec import migrate_robot_config
        from simscale.robot.yam import YamActionLayout, build_yam_articulation
        from simscale.teleoperation.teleop_server import BimanualRPCServer
        from simscale.utils.replay import refresh_replay_observations, restore_action_initial_state
        from simscale.utils.task_creation import create_task_environment

        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
        print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}")
        configure_seed(0)
        with tempfile.TemporaryDirectory() as temporary:
            output = args.output_dir or Path(temporary)
            capture(output)
            check_gripper_reset()
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if sys.exception() is not None:
            traceback.print_exc()
            exit_code = 1
        app.close(exit_code)
    raise SystemExit(exit_code)

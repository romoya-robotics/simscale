import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import check_common
import check_yam_lerobot as lerobot
import numpy as np
import torch
from isaaclab.utils.math import quat_apply

OUTPUT_NAMES = ("yam_viewports.npz",)
SCENE = "/World/envs/env_0"
ROOTS = (f"{SCENE}/LeftArm", f"{SCENE}/RightArm")
CAMERAS = (f"{SCENE}/TopCamera", *(f"{root}/arm/link_6/wrist_camera" for root in ROOTS))
YAW_STEP_RAD = 0.02
TIPS_M = (("left_finger", (-0.0908, 0.025, -0.045)), ("right_finger", (-0.025, -0.0907, -0.045)))


def pot_assets():
    return {"pot": str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000"),
            "cooktop": str(check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000")}


def pot_environment(mode: str, **kwargs):
    return create_task_environment(task_name="PutPotOnCooktop-v0", assets_instance_paths=pot_assets(), mode=mode, device="cpu",
                                   seed=0, init_joint_pos_randomization=0.0, disable_default_recorder=True, **kwargs)


def gripper_beams_m(arms) -> np.ndarray:
    def tip_m(arm, name, local_m):
        pose = arm.data.body_link_pose_w.torch[0, arm.data.body_names.index(name)].clone()
        return pose[:3] + quat_apply(pose[3:], pose.new_tensor(local_m))
    left, right = (torch.stack([tip_m(arm, *tip) for arm in arms]) for tip in TIPS_M)
    return torch.column_stack(((left + right) * 0.5, torch.linalg.norm(right - left, dim=1), right - left)).numpy()


def check_beams(env, expected_m: np.ndarray) -> None:
    def scalar(port):
        sources = port.GetValueProducingAttributes()
        if (len(sources) != 1 or not UsdShade.Input.IsInput(sources[0]) or sources[0].GetConnections()
                or sources[0].GetNumTimeSamples() or not isinstance(value := sources[0].Get(time), float)):
            raise check_common.CheckFailed(f"Expected one constant float for {port}, found {sources}")
        return value
    def one_visible(images, description):
        visible = [image for image in images if image and image.ComputePurpose() in ("default", "render")
                   and image.ComputeEffectiveVisibility("render", time) != "invisible"]
        if len(visible) != 1:
            raise check_common.CheckFailed(f"Expected one visible {description}, found {len(visible)}: {visible}")
        return visible[0]
    time = Usd.TimeCode(omni.usd.get_context().get_timeline().get_current_time() * env.sim.stage.GetTimeCodesPerSecond())
    beams = one_visible((UsdGeom.PointInstancer(p) for p in env.sim.stage.Traverse() if p.GetName().startswith("GraspBeam")), "grasp beam group")
    indices, targets = beams.GetProtoIndicesAttr().Get(time), beams.GetPrototypesRel().GetTargets()
    if indices is None or len(indices) != 2 or not all(0 <= i < len(targets) for i in indices):
        raise check_common.CheckFailed(f"Invalid beam prototypes: {indices=}, {targets=}")
    scales, mask = np.array(beams.GetScalesAttr().Get(time), copy=True), beams.ComputeMaskAtTime(time)
    transforms = beams.ComputeInstanceTransformsAtTime(time, time, beams.ExcludeProtoXform)
    if ((shape := np.shape(beams.GetPositionsAttr().Get(time))) != (2, 3) or scales.shape != (2, 3)
            or len(transforms) != 2 or not (np.isfinite(scales) & (scales > 0)).all() or not all(mask)):
        raise check_common.CheckFailed(f"Invalid beams: {shape=}, {indices=}, {scales=}, {len(transforms)=}, {mask=}")
    actual_m = np.empty_like(expected_m, dtype=float)
    for row_m, i, transform, scale in zip(actual_m, indices, transforms, scales, strict=True):
        root = env.sim.stage.GetPrimAtPath(targets[i])
        rotation = np.asarray(transform)[:3, :3] / scale[:, None]
        if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=4 * np.finfo(np.float16).eps):
            raise check_common.CheckFailed(f"{root}: distorted grasp beam orientation: {rotation=}")
        cylinder = one_visible(map(UsdGeom.Cylinder, Usd.PrimRange(root)), f"cylinder under {root}")
        local, _ = UsdGeom.XformCache(time).ComputeRelativeTransform(cylinder.GetPrim(), root.GetParent())
        matrix = (posed := local * transform) * beams.ComputeLocalToWorldTransform(time)
        shader = UsdShade.MaterialBindingAPI(cylinder.GetPrim()).ComputeBoundMaterial()[0].ComputeSurfaceSource()[0]
        opacity = scalar(shader.GetInput("opacity"))
        cutoff = scalar(threshold) if (threshold := shader.GetInput("opacityThreshold")) else 0.0
        height_m, radius_m, axis = cylinder.GetHeightAttr().Get(time), cylinder.GetRadiusAttr().Get(time), cylinder.GetAxisAttr().Get(time)
        sizes = np.linalg.norm(np.asarray(local)[:3, :3] * scale, axis=1)
        sx, sy, sz = (sizes[j] * (matrix.GetRow3(j).GetLength() / n if (n := posed.GetRow3(j).GetLength()) else 0) for j in range(3))
        if (not all(0 < value < np.inf for value in (height_m, radius_m, abs(matrix.GetDeterminant())))
                or axis != "Z" or sx != sy or not 0 < opacity <= 1 or not 0 <= cutoff <= opacity):
            raise check_common.CheckFailed(f"{root}: {axis=}, {sx=}, {sy=}, {matrix=}, {height_m=}, {radius_m=}, {opacity=}, {cutoff=}")
        row_m[:] = (*matrix.ExtractTranslation(), length_m := height_m * sz, *(matrix.GetRow3(2).GetNormalized(0.0) * length_m))
    cross_limit_m2 = 2 * np.finfo(np.float16).eps * np.square(expected_m[:, 3], dtype=float)
    if not any(np.array_equal(order_m[:, :4], expected_m[:, :4])
               and np.all(np.linalg.norm(np.cross(order_m[:, 4:], expected_m[:, 4:]), axis=1) <= cross_limit_m2)
               for order_m in (actual_m, actual_m[::-1])):
        raise check_common.CheckFailed(f"Beam centers, lengths and vectors (m): {actual_m=}, {expected_m=}, {cross_limit_m2=}")


def check_arm_routing() -> None:
    rows = {"left_arm": {"articulation": "right_arm"}, "right_arm": {"articulation": "left_arm"}}
    arms = {side: {"controller": {"joint1": {"damping": d}}} for side, d in (("left", 7), ("right", 9))}
    arms["left"]["quaternion"] = [0, 1, 0, 0]
    spec = get_robot(overrides={"manipulators": rows, "arms": arms})
    cfg = PutPotOnCooktopManagerEnvCfg()
    cfg.configure_assets_instance_paths({"pot": str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000")})
    cfg.configure_contact_sensors({name: ["pot"] for name in rows}, spec)
    cfg.scene.build_from_spec(spec)
    for arm, path, y_m, damping in (("left_arm", "RightArm", -0.305, 9), ("right_arm", "LeftArm", 0.305, 7)):
        root = f"{{ENV_REGEX_NS}}/{path}"
        actual = getattr(cfg.scene, arm)
        expected_rot = (0, 0, 0, 1) if arm == "left_arm" else (1, 0, 0, 0)
        state = (actual.prim_path, actual.init_state.pos, actual.init_state.rot, actual.actuators["yam_joints"].damping["joint1"])
        if state != (root, (0.2525, y_m, 0.76), expected_rot, damping):
            raise check_common.CheckFailed(f"Wrong root, pose or damping for {arm}: {state}")
        for key, link in (("lf", "left_finger"), ("rf", "right_finger")):
            sensor = getattr(cfg.scene, f"{arm}_{key}_contact")
            if sensor.prim_path != f"{root}/arm/{link}":
                raise check_common.CheckFailed(f"Wrong contact path for {arm} {key}: {sensor.prim_path}")
    cfg.from_dict({"scene": {"left_arm_rf_contact": None}})
    with np.testing.assert_raises_regex(ValueError, "left_arm_rf_contact"):
        cfg.restore_robot_config(spec)
    swapped = {"left_arm": {"side": "right"}, "right_arm": {"side": "left"}}
    for invalid, pattern in (({"left_arm": rows["left_arm"]}, "RightArm"), (swapped, "left_arm.*right")):
        with np.testing.assert_raises_regex(ValueError, pattern):
            cfg.scene.build_from_spec(get_robot(overrides={"manipulators": invalid}))
    data = get_robot().raw
    data["manipulators"]["other_arm"] = data["manipulators"].pop("left_arm")
    with np.testing.assert_raises_regex(ValueError, "other_arm"):
        cfg.scene.build_from_spec(RobotSpec("yam", data))


def check_restored_calibration() -> None:
    def fingers(keys):
        return {arm: {"fingers": keys} for arm in ("left_arm", "right_arm")}

    position_m = [0.12, 0.04, 1.66]
    scene = {"left_arm": {"init_state": {"pos": [0.27, 0.305, 0.76]},
                          "actuators": {"yam_joints": {"damping": {"joint1": 11.0}}}}}
    keys = ["lf", "rf"]
    for initial, final, separate in ((2, 2, False), (1, 2, False), (2, 1, False), (2, 1, True)):
        robot = {"manipulators": fingers(keys[:final]), "grasp": {"check_pad": True},
                 "arms": {"left": {"prim_root": "West", "position": [0.26, 0.305, 0.76]}, "right": {"prim_root": "East"}},
                 "controller": {"joint1": {"damping": 5.0}, "joint2": {"damping": 8.0}},
                 "controller_randomization": {"enabled": True, "kp_scale": [1.0, 1.0], "kd_scale": [0.9, 1.1]},
                 "physics": {"disable_gravity": False}, "gripper": {"finger_friction": 1.5},
                 "cameras": {"top": {"position": position_m, "intrinsics": {"fx": 480.0, "fy": 480.0}}}}
        fresh = initial == final
        override = robot if fresh else {"manipulators": fingers(keys[:initial]), "controller_randomization": {"enabled": final == 2}}
        if final == 1:
            override["arms"] = {"left": {"position": [0.27, 0.305, 0.76]}}
            override["controller"] = {"joint1": {"damping": 11.0}}
        cfg = make_task_env(PutPotOnCooktopManagerEnvCfg, lambda cfg, **kw: cfg, env_name="PutPotOnCooktop-v0",
                            assets_instance_paths=pot_assets(), mode="replay", device="cpu", seed=0,
                            init_joint_pos_randomization=0.0, disable_default_recorder=True,
                            observation_modalities=["proprioception"], config_overrides={"robot": override})
        if "__robot_defaults__" in cfg.to_dict():
            raise check_common.CheckFailed("Task export includes the original robot calibration")
        events = {"reset_left_arm_controller_gains": None}
        if final == 2:
            events["reset_right_arm_controller_gains"] = {"params": {"damping_distribution_params": [1.0, 1.0]}}
        if initial == 1:
            cfg.from_dict(migrate_robot_config({"scene": {"left_arm_lf_contact": {"max_contact_data_count_per_prim": 512}}}))
        saved = {"scene": scene, "events": events}
        if not fresh:
            saved["_robot_spec"] = {"raw": robot}
        if separate:
            cfg.from_dict(migrate_robot_config({"_robot_spec": saved.pop("_robot_spec")}))
        cfg.from_dict(migrate_robot_config(saved))
        with closing(PutPotOnCooktopManager(cfg)) as env:
            env.reset(seed=0)
            if initial == 1:
                limits = [env.scene[f"left_arm_{key}_contact"].cfg.max_contact_data_count_per_prim for key in keys]
                np.testing.assert_equal(limits, [512, 256])
            if cfg.events.reset_left_arm_controller_gains is not None:
                raise check_common.CheckFailed("Restore re-enabled the left gain event")
            params = cfg.events.reset_right_arm_controller_gains.params
            np.testing.assert_equal(params["stiffness_distribution_params"], (1.0, 1.0))
            np.testing.assert_equal(params["damping_distribution_params"], (1.0, 1.0) if final == 2 else (0.9, 1.1))
            arm = env.scene["left_arm"]
            np.testing.assert_array_equal(arm.data.root_link_pose_w.torch[0, :3].tolist(), np.float32([0.27, 0.305, 0.76]))
            np.testing.assert_array_equal(arm.actuators["yam_joints"].damping[0, :2].tolist(), [11.0, 8.0])
            stage = env.sim.stage
            check_common.assert_layer_units(stage, Usd, UsdGeom)
            camera = UsdGeom.Camera(stage.GetPrimAtPath(CAMERAS[0]))
            np.testing.assert_equal(640 * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get(), 480)
            actual_m = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            np.testing.assert_array_equal(np.float32(actual_m), np.float32(position_m))
            for side, root in (("left", "West"), ("right", "East")):
                friction = getattr(cfg.events, f"reset_{side}_arm_finger_friction").params
                np.testing.assert_equal((friction["static_friction"], friction["dynamic_friction"]), (1.5, 1.5))
                bodies = Usd.PrimRange(stage.GetPrimAtPath(f"{SCENE}/{root}"))
                gravity = [attr.Get() for body in bodies if (attr := body.GetAttribute("physxRigidBody:disableGravity"))]
                if not gravity or any(value is not False for value in gravity):
                    raise check_common.CheckFailed(f"Expected gravity on {root}, got disableGravity={gravity}")
                for key in keys:
                    name = f"{side}_arm_{key}_contact"
                    if (name in env.scene.sensors) != (key in keys[:final]):
                        raise check_common.CheckFailed(f"Unexpected sensors for {name}: {list(env.scene.sensors)}")
                    if key in keys[:final] and env.scene[name].data.contact_pos_w is None:
                        raise check_common.CheckFailed(f"Missing pad contact points on {name}")


def check_restored_paths(robot, roots, *, swapped=False) -> None:
    arms = {side: {"controller": {"joint1": {"stiffness": k, "damping": d}}}
            for side, k, d in (("left", 60.0, 7.0), ("right", 80.0, 9.0))}
    arms["left"]["quaternion"] = [0.0, 0.0, 0.0, 1.0]
    cfg = make_task_env(PutPotOnCooktopManagerEnvCfg, lambda cfg, **kw: cfg, env_name="PutPotOnCooktop-v0",
                        assets_instance_paths=pot_assets(), mode="replay", device="cpu", seed=0,
                        init_joint_pos_randomization=0.0, disable_default_recorder=True,
                        enable_camera_rendering=True, observation_modalities=["rgb"], camera_width=64, camera_height=48,
                        config_overrides={"robot": {"arms": arms}})
    top_m = [0.125, 0.05, 1.625]
    robot = {**robot, "cameras": {"top": {"position": top_m}}}
    cfg.from_dict(migrate_robot_config({"_robot_spec": {"raw": robot}}))
    with closing(PutPotOnCooktopManager(cfg)) as env:
        env.reset(seed=0)
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        cameras = [env.scene[f"{name}_camera"] for name in ("top", "left_wrist", "right_wrist")]
        top = UsdGeom.Camera(env.sim.stage.GetPrimAtPath(CAMERAS[0]))
        np.testing.assert_array_equal(tuple(top.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()), np.float32(top_m))
        before = [camera.frame.torch.item() for camera in cameras]
        targets = torch.cat([env.scene[arm].data.joint_pos.torch[:, :7] for arm in ("left_arm", "right_arm")], dim=1)
        with (patch.multiple(lerobot, create=True, omni=omni, get_eventdispatcher=get_eventdispatcher,
                             _syntheticdata=_syntheticdata), lerobot.rendered_frames() as rendered):
            env.step(targets)
        for camera, frame in zip(cameras, before, strict=True):
            if camera._render_data.render_product.path not in rendered or camera.frame.torch.item() <= frame:
                raise check_common.CheckFailed(f"Restored camera did not render: {camera.cfg.prim_path}")
            np.testing.assert_equal(camera.data.output["rgb"].torch.shape[1:3], (48, 64))
        sides = ("right", "left") if swapped else ("left", "right")
        physical = (("left", 0.305, 60.0, 7.0, (0, 0, 1, 0)), ("right", -0.305, 80.0, 9.0, (0, 0, 0, 1)))
        for side, root, (mount, y_m, stiffness, damping, rotation) in zip(sides, roots, physical, strict=True):
            arm = env.scene[f"{side}_arm"]
            np.testing.assert_array_equal(arm.data.root_link_pose_w.torch[0, :3].tolist(), np.float32([0.2525, y_m, 0.76]))
            np.testing.assert_equal(tuple(arm.cfg.init_state.rot), rotation)
            drive = arm.actuators["yam_joints"]
            np.testing.assert_equal(drive.stiffness[0, 0].item(), stiffness)
            np.testing.assert_equal(drive.damping[0, 0].item(), damping)
            paths = {f"{side}_arm": root, f"{mount}_wrist_camera": f"{root}/arm/link_6/wrist_camera",
                     f"{side}_arm_lf_contact": f"{root}/arm/left_finger", f"{side}_arm_rf_contact": f"{root}/arm/right_finger"}
            for name, expected in paths.items():
                actual = env.scene[name].cfg.prim_path.replace(env.scene.env_regex_ns, SCENE, 1)
                if actual != expected or not env.sim.stage.GetPrimAtPath(expected).IsValid():
                    raise check_common.CheckFailed(f"Restored {name} expected at {expected}, found {actual}")


def check_viewports(cameras=CAMERAS, **kwargs) -> None:
    with closing(pot_environment("teleoperation", enable_grasp_ray_viz=True, **kwargs)) as env, ExitStack() as stack:
        windows = setup_real_camera_viewports_from_scene(env.scene)
        for window in windows:
            if window is None:
                raise check_common.CheckFailed("Missing teleoperation viewport")
            stack.callback(window.destroy)
        env.reset(seed=0)
        apply_teleop_render_optimizations(env)
        for _ in range(10):
            env.sim.render()
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        arms = (env.scene["left_arm"], env.scene["right_arm"])
        targets_rad_m = torch.stack([arm.data.joint_pos.torch[:, :7].clone() for arm in arms], dim=1)
        beams_m = [gripper_beams_m(arms)]
        env.sim.add_render_callback("gripper_beams", lambda _: beams_m.append(gripper_beams_m(arms)), order=1)
        stack.callback(env.sim.remove_render_callback, "gripper_beams")
        for step in range(3):
            targets_rad_m[:, :, 0] += YAW_STEP_RAD
            previous_m, beams_m = beams_m[-1], []
            before = [window.viewport_api.frame_info["frame_number"] for window in windows]
            env.step(targets_rad_m.flatten(1).clone())
            for camera, api, frame in zip(cameras, (w.viewport_api for w in windows), before, strict=True):
                if str(api.camera_path) != camera or not UsdGeom.Camera.Get(env.sim.stage, camera):
                    raise check_common.CheckFailed(f"Expected camera {camera}, found {api.camera_path}")
                if (after := api.frame_info["frame_number"]) <= frame:
                    raise check_common.CheckFailed(f"Step {step}: {camera} frame {frame} to {after}")
            if not beams_m or (beams_m[-1][:, :3] == previous_m[:, :3]).all(axis=1).any():
                raise check_common.CheckFailed(f"Step {step}: expected new positions for both grippers, got {beams_m}")
            check_beams(env, beams_m[-1])
        print("[CHECK] Three camera viewports advanced and each gripper had one beam in all three steps")


def changed_prims(roots=ROOTS, **overrides) -> dict[str, np.ndarray]:
    def material_state():
        return {prop.GetPath(): prop.GetTargets() if isinstance(prop, Usd.Relationship) else
                (prop.Get(), tuple(prop.GetConnections()), tuple((time, prop.Get(time)) for time in prop.GetTimeSamples()))
                for root in roots for prim in Usd.PrimRange(env.sim.stage.GetPrimAtPath(root))
                for prop in prim.GetAuthoredProperties() if prop.GetName().startswith(("inputs:", "outputs:", "material:binding"))}
    def measure(paths, owner, name):
        operation = getattr(owner, name)
        def measured(*args):
            before = material_state()
            result = operation(*args)
            after = material_state()
            paths.update(str(p.GetPrimPath()) for p in before.keys() | after.keys() if before.get(p) != after.get(p))
            return result
        return patch.object(owner, name, measured)

    property_paths, tint_paths = set(), set()
    materials = {"randomize_robot_arms": True, "tint_workstation_and_robots": {"enabled": True}}
    with closing(pot_environment("replay", enable_domain_randomization=True, material_replacement=False, material_properties=True,
                                config_overrides={"domain_randomization": {"materials": materials}, **overrides})) as env:
        with measure(property_paths, events.MaterialPropertyRandomizer, "apply"), \
                measure(tint_paths, events, "_apply_color_tint_recursive"):
            env.reset(seed=0)
        check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
        manager = env._domain_rand_manager
        properties = manager._material_properties
        left = roots[0].rsplit("/", 1)[-1]
        for labels, both in ((["LeftArm"], False), ([left], True), ([left, "LeftArm"], False)):
            label = labels[0]
            selections = {name: {"include": ["Wood"]} for name in labels}
            settings = {"per_object": selections, "randomize_robot_arms": both,
                        "randomize_workstation": False, "tint_workstation_and_robots": {"enabled": False}}
            manager.cfg.materials = build_domain_randomization_cfg({"materials": settings}, enabled=True).materials
            with (patch.object(properties, "apply", wraps=properties.apply) as calls,
                  patch.object(events, "_apply_color_tint_recursive") as tint,
                  patch.object(manager, "_material_library", object()),
                  patch.object(events, "_bind_random_material_for_asset") as bindings):
                manager.apply_randomization(torch.tensor([0]))
            tint.assert_not_called()
            paths = tuple(str(call.args[0].GetPath()) for call in calls.call_args_list)
            if paths != (roots if both else roots[:1]):
                raise check_common.CheckFailed(f"Wrong material targets for {label}, {both=}: {paths}")
            selected = [(str(c.args[1].GetPath()), c.kwargs["object_name"]) for c in bindings.call_args_list]
            if selected != list(zip(paths, (label, "RightArm"))):
                raise check_common.CheckFailed(f"Wrong material filters for {label}, {both=}: {selected}")
    changes = dict(properties=np.asarray(sorted(property_paths)), tint=np.asarray(sorted(tint_paths)))
    for kind, paths in changes.items():
        for root in roots:
            if not any(path.startswith(root + "/") for path in paths):
                raise check_common.CheckFailed(f"{kind} changed no material under {root}")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM camera viewports and arm materials.")
    check_common.add_check_args(parser)
    args = parser.parse_args()
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0]], args))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)
    from simscale.envs.launcher import add_simulation_args, launch_app
    from simscale.teleoperation.portal_server import apply_teleop_render_optimizations
    from simscale.utils.perception import setup_real_camera_viewports_from_scene
    add_simulation_args(parser)
    app = launch_app(parser.parse_args(["--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx"]))
    try:
        import omni.usd
        from carb.eventdispatcher import get_eventdispatcher
        from omni.syntheticdata import _syntheticdata
        from pxr import Usd, UsdGeom, UsdShade
        from simscale.domain_randomization import events
        from simscale.domain_randomization.builder import build_domain_randomization_cfg
        from simscale.envs.tasks.put_pot_on_cooktop_manager import PutPotOnCooktopManager
        from simscale.envs.tasks.put_pot_on_cooktop_manager_cfg import PutPotOnCooktopManagerEnvCfg
        from simscale.envs.tasks.yam_bimanual_env import make_task_env
        from simscale.robot.spec import RobotSpec, get_robot, migrate_robot_config
        from simscale.utils.task_creation import create_task_environment
        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}\n[CHECK] GPU {torch.cuda.get_device_name(0)}")
        check_arm_routing()
        check_restored_calibration()
        robot = {"arms": {"left": {"prim_root": "West"}, "right": {"prim_root": "East"}}}
        roots = (f"{SCENE}/West", f"{SCENE}/East")
        check_restored_paths(robot, roots)
        rows = {"left_arm": {"articulation": "right_arm"}, "right_arm": {"articulation": "left_arm"}}
        check_restored_paths({**robot, "manipulators": rows}, roots, swapped=True)
        check_viewports()
        with tempfile.TemporaryDirectory() as temporary:
            output = args.output_dir or Path(temporary)
            np.savez(output / OUTPUT_NAMES[0], **changed_prims())
            cameras = (CAMERAS[0], *(f"{root}/arm/link_6/wrist_camera" for root in roots))
            check_viewports(cameras, config_overrides={"robot": robot})
            changed_prims(roots, robot=robot)
            with nullcontext() if args.output_dir else check_common.golden_files(write=False):
                exit_code = check_common.finish_outputs(OUTPUT_NAMES, output, args)
    finally:
        if sys.exception() is not None:
            exit_code = 1
            traceback.print_exc()
        app.close(exit_code)
    raise SystemExit(exit_code)

import argparse
import importlib.metadata
import sys
import tempfile
import traceback
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from unittest.mock import patch

import check_common
import numpy as np
import torch
from isaaclab.utils.math import quat_apply

OUTPUT_NAMES = ("yam_viewports.npz",)
SCENE = "/World/envs/env_0"
ROOTS = (f"{SCENE}/LeftArm", f"{SCENE}/RightArm")
CAMERAS = (f"{SCENE}/TopCamera", *(f"{root}/arm/link_6/wrist_camera" for root in ROOTS))
YAW_STEP_RAD = 0.02
TIPS_M = (("left_finger", (-0.0908, 0.025, -0.045)), ("right_finger", (-0.025, -0.0907, -0.045)))


def pot_environment(mode: str, **kwargs):
    assets = {"pot": str(check_common.REPO_ROOT / "objects/Pot_eval/cooking_pot_000000"),
              "cooktop": str(check_common.REPO_ROOT / "objects/Cooktop_eval/induction_cooktop_000000")}
    return create_task_environment(task_name="PutPotOnCooktop-v0", assets_instance_paths=assets, mode=mode, device="cpu",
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
    swapped = {"left_arm": {"side": "right"}, "right_arm": {"side": "left"}}
    for invalid, pattern in (({"left_arm": rows["left_arm"]}, "RightArm"), (swapped, "left_arm.*right")):
        with np.testing.assert_raises_regex(ValueError, pattern):
            cfg.scene.build_from_spec(get_robot(overrides={"manipulators": invalid}))
    data = get_robot().raw
    data["manipulators"]["other_arm"] = data["manipulators"].pop("left_arm")
    with np.testing.assert_raises_regex(ValueError, "other_arm"):
        cfg.scene.build_from_spec(RobotSpec("yam", data))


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
    if args.output_dir:
        args.output_dir = args.output_dir.parent.resolve() / args.output_dir.name
        if args.output_dir.is_relative_to(check_common.GOLDEN_DIR.resolve()):
            parser.error(f"--output-dir must be outside the golden directory, found {args.output_dir}")
        args.output_dir.mkdir(parents=True)
    from simscale.envs.launcher import add_simulation_args, launch_app
    from simscale.teleoperation.portal_server import apply_teleop_render_optimizations
    from simscale.utils.perception import setup_real_camera_viewports_from_scene
    add_simulation_args(parser)
    app = launch_app(parser.parse_args(["--device", "cpu", "--enable_cameras", "--camera_renderer", "isaac_rtx"]))
    try:
        import omni.usd
        from pxr import Usd, UsdGeom, UsdShade
        from simscale.domain_randomization import events
        from simscale.envs.tasks.put_pot_on_cooktop_manager_cfg import PutPotOnCooktopManagerEnvCfg
        from simscale.robot.spec import RobotSpec, get_robot
        from simscale.utils.task_creation import create_task_environment
        print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}\n[CHECK] GPU {torch.cuda.get_device_name(0)}")
        check_arm_routing()
        check_viewports()
        with tempfile.TemporaryDirectory() as temporary:
            output = args.output_dir or Path(temporary)
            np.savez(output / OUTPUT_NAMES[0], **changed_prims())
            robot = {"arms": {"left": {"prim_root": "West"}, "right": {"prim_root": "East"}}}
            roots = (f"{SCENE}/West", f"{SCENE}/East")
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

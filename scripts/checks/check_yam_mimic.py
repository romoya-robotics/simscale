import argparse
import asyncio
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import closing, nullcontext
from enum import Enum
from pathlib import Path
from unittest.mock import NonCallableMock, patch

import check_common
import h5py
import numpy as np
from check_yam_demos import CHECKS, Demo
from simscale.datasets.metadata import read_asset_paths

OUTPUT_NAMES = ("yam_mimic.npz",)


class Operation(Enum):
    ANNOTATE = "annotate"
    GENERATE = "generate"
    IK = "ik"


def annotated_source(demo: Demo) -> Path:
    return demo.source / "annotated" / f"annotated_{demo.value}.hdf5"


def check_metadata(file: h5py.File, source: Path) -> None:
    check_common.assert_recording_metadata(
        Path(file.filename), read_asset_paths(source), task="", read_asset_paths=lambda dataset, _: read_asset_paths(dataset)
    )
    data = file["data"]
    env_type = json.loads(data.attrs["env_args"]).get("type")
    if not isinstance(env_type, int) or env_type != 2:
        raise check_common.CheckFailed(f"{file.filename}: expected integer environment type 2, found {env_type!r}")
    total = 0
    for name, episode in data.items():
        if not isinstance(episode, h5py.Group):
            raise check_common.CheckFailed(f"{file.filename}:{data.name}/{name}: expected an episode group, found {episode}")
        actions = episode.get("actions")
        shape = actions.shape if isinstance(actions, h5py.Dataset) else None
        if not shape or len(shape) != 2 or not shape[0] or shape[1] != 14:
            raise check_common.CheckFailed(f"{file.filename}:{episode.name}/actions: expected nonempty (N, 14), found {shape}")
        processed = episode.get("processed_actions")
        if not isinstance(processed, h5py.Dataset) or processed.shape != shape:
            raise check_common.CheckFailed(f"{file.filename}:{episode.name}/processed_actions: expected {shape}, found {processed}")
        check_common.assert_integer_attribute(episode, "num_samples", shape[0])
        check_common.assert_integer_attribute(episode, "seed", 0)
        success = episode.attrs.get("success")
        if not isinstance(success, np.bool_) or not success:
            raise check_common.CheckFailed(f"{file.filename}:{episode.name}: expected success True, found {success!r}")
        total += shape[0]
    check_common.assert_integer_attribute(data, "total", total)


def annotation_inputs(episode: h5py.Group) -> dict[str, h5py.Dataset]:
    inputs = (episode["actions"], episode["processed_actions"], *check_common.datasets(episode["obs"]))
    return {item.name: item for item in inputs}


def annotation_signals(path: Path, source: Path) -> dict[str, np.ndarray]:
    arrays = {}
    with h5py.File(path, "r") as file, h5py.File(source, "r") as reference:
        if set(file["data"]) != {"demo_0", "demo_1", "demo_2"}:
            raise check_common.CheckFailed(f"{path}: expected all three annotated episodes, found {list(file['data'])}")
        check_metadata(file, source)
        for episode in file["data"].values():
            steps = len(episode["actions"])
            expected = annotation_inputs(reference[episode.name])
            found = annotation_inputs(episode)
            if found.keys() != expected.keys():
                raise check_common.CheckFailed(f"{path}: mismatched annotation inputs {sorted(found.keys() ^ expected.keys())}")
            for key, item in found.items():
                sample = expected[key]
                shape = (steps, *sample.shape[1:])
                if item.shape != shape or item.dtype != sample.dtype:
                    raise check_common.CheckFailed(f"{path}:{key}: expected {sample.dtype} {shape}, found {item}")
                values = item[()]
                if not (finite := np.isfinite(values)).all():
                    raise check_common.CheckFailed(f"{path}:{key}: nonfinite value {values[~finite][0]}")
                if item.parent.name.endswith("/datagen_info/subtask_term_signals"):
                    arrays[key.lstrip("/")] = values
    return arrays


def generated_episode(path: Path, source: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as file:
        if set(file["data"]) != {"demo_0"}:
            raise check_common.CheckFailed(f"{path}: expected only demo_0, found {list(file['data'])}")
        check_metadata(file, source)
        episode = file["data/demo_0"]
        steps = len(episode["actions"])
        for key, rows in (("initial_state", 1), ("states", steps)):
            states = list(check_common.datasets(episode[key]))
            if not states or any(len(dataset) != rows for dataset in states):
                raise check_common.CheckFailed(f"{path}: invalid {key} lengths {[len(d) for d in states]}")
    return check_common.read_arrays(path)


def run_mimic(args: argparse.Namespace, flags: list[str]) -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        arrays = {}
        for demo in Demo:
            for operation in Operation:
                if operation is Operation.IK and demo is not Demo.PutPotOnCooktop:
                    continue
                folder = root / demo.name / operation.value
                command = [sys.executable, __file__, *flags, "--demo", demo.name,
                           "--operation", operation.value, "--output-dir", str(folder)]
                if code := subprocess.run(command).returncode:
                    print(f"[CHECK] {demo.name} {operation.value} exited {code}")
                    return code
                if operation is Operation.ANNOTATE:
                    values = annotation_signals(folder / "annotated.hdf5", annotated_source(demo))
                elif operation is Operation.GENERATE:
                    values = generated_episode(folder / "mimic_state_generate.hdf5", annotated_source(demo))
                else:
                    values = check_common.read_arrays(folder / "actions.npz")
                arrays.update({f"{demo.name}/{operation.value}/{key}": value for key, value in values.items()})
        output = args.output_dir or root
        np.savez(output / OUTPUT_NAMES[0], **arrays)
        print(f"[CHECK] {len(arrays)} Mimic arrays across {len(Demo)} YAM tasks")
        with nullcontext() if args.output_dir else check_common.golden_files(write=False):
            return check_common.finish_outputs(OUTPUT_NAMES, output, args)


def check_ik(env, output_dir: Path) -> None:
    env.reset(seed=0)
    requests: list[ActionRequest] = []
    scalar_rad_m = []
    for env_id, offset_m in enumerate((0.005, -0.008)):
        targets = {}
        grippers_m = {}
        for side, name in enumerate(("left_arm", "right_arm")):
            pose = env.get_robot_eef_pose(name, [env_id])[0].clone()
            pose[side, 3] += offset_m
            targets[name] = pose
            grippers_m[name] = pose.new_tensor([-0.01 * (2 * env_id + side + 1)])
        requests.append(NonCallableMock(spec_set=list(ActionRequest.__annotations__), env_id=env_id,
                                        target_eef_pose_dict=targets, gripper_action_dict=grippers_m,
                                        action_noise_dict=None, error=None))
        action = env.target_eef_pose_to_action(targets, grippers_m, env_id=env_id).clone()
        if action.shape != (14,):
            raise check_common.CheckFailed(f"Environment {env_id}: unexpected IK action shape {action.shape}")
        scalar_rad_m.append(action.cpu().numpy())
    batch_rad_m = env.target_eef_pose_to_action_batch(requests[::-1]).clone()
    for request in requests:
        if request.error is not None:
            raise request.error
    if batch_rad_m.shape != (2, 14):
        raise check_common.CheckFailed(f"Unexpected batched IK shape {batch_rad_m.shape}")
    np.savez(output_dir / "actions.npz", scalar=np.stack(scalar_rad_m), batch=batch_rad_m.cpu().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Check YAM Mimic annotations, generation and IK.")
    check_common.add_check_args(parser)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--demo", choices=Demo.__members__, help=argparse.SUPPRESS)
    parser.add_argument("--operation", type=Operation, help=argparse.SUPPRESS)
    args = parser.parse_args()
    flags = ["--headless"] if args.headless else []
    if (args.demo or args.operation) and not (args.demo and args.operation and args.output_dir):
        parser.error("Workers require --demo, --operation and --output-dir")
    if args.repeat:
        raise SystemExit(check_common.run_twice(OUTPUT_NAMES, sys.argv))
    if args.write_golden:
        with patch.dict(os.environ, PYTHONPATH=str(CHECKS)):
            raise SystemExit(check_common.run_golden(OUTPUT_NAMES, [sys.argv[0], *flags], args))
    args.output_dir = check_common.create_output_dir(parser, args.output_dir)
    if args.demo is None:
        raise SystemExit(run_mimic(args, flags))

    demo = Demo[args.demo]
    if args.operation is Operation.ANNOTATE:
        script = check_common.REPO_ROOT / "scripts/mimic/annotate_demos.py"
        source = demo.source / "teleop" / f"{demo.value}.hdf5"
        options = ["--auto", "--output_file", str(args.output_dir / "annotated.hdf5")]
    else:
        script = check_common.REPO_ROOT / "scripts/mimic/generate_dataset.py"
        source = annotated_source(demo)
        options = ["--output_root", str(args.output_dir)]
        if args.operation is Operation.GENERATE:
            options += ["--generation_num_trials", "1", "--num_envs", "1", "--enable_gripper_clamp"]
    argv = [
        str(script), *flags, "--task", f"{demo.name}-Mimic-v0", "--input_file", str(source),
        "--assets_root_path", str(demo.source / "objects"), "--device", "cpu", "--seed", "0",
        "--camera_renderer", "isaac_rtx", "--deterministic", *options,
    ]
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    exit_code = 1
    try:
        with patch.object(sys, "argv", argv):
            spec.loader.exec_module(module)
            from pxr import Usd, UsdGeom
            from simscale.envs.mimic.yam_mimic_env import ActionRequest

            print(f"[CHECK] Isaac Sim {importlib.metadata.version('isaacsim')}")
            print(f"[CHECK] GPU {module.torch.cuda.get_device_name(0)}")
            create_env = module.create_task_environment

            def checked_environment(**kwargs):
                if args.operation in (Operation.GENERATE, Operation.IK):
                    kwargs.setdefault("seed", module.args.seed)
                env = create_env(disable_default_recorder=args.operation is not Operation.GENERATE, **kwargs)
                if args.operation is Operation.GENERATE:
                    env.cfg.datagen_config.max_num_failures = 11
                check_common.assert_layer_units(env.sim.stage, Usd, UsdGeom)
                return env

            if args.operation is Operation.IK:
                assets = module.load_assets_instance_paths_from_dataset(module.args.input_file, module.args.assets_root_path)
                with closing(checked_environment(task_name=module.args.task, assets_instance_paths=assets,
                                                 mode="mimicgen", device=module.args.device, num_envs=2)) as env:
                    check_ik(env, args.output_dir)
            elif args.operation is Operation.ANNOTATE:
                with patch.object(module, "create_task_environment", checked_environment):
                    count = module.main()
                    if count != 3:
                        raise check_common.CheckFailed(f"{demo.name}: {script.name} returned {count}, expected 3")
            else:
                from isaaclab_mimic.datagen import generation

                generate = generation.DataGenerator.generate

                async def checked_generate(generator, **kwargs):
                    # Isaac Lab checks the failure limit only after env.step. Rejected attempts can skip every step.
                    config = generator.env_cfg.datagen_config
                    if generation.num_success >= config.generation_num_trials:
                        raise asyncio.CancelledError
                    limit = config.max_num_failures
                    if generation.num_failures >= limit:
                        raise check_common.CheckFailed(f"{demo.name}: reached {limit} generation failures")
                    return await generate(generator, **kwargs)

                with (
                    patch.object(module, "create_task_environment", checked_environment),
                    patch.object(generation.DataGenerator, "generate", checked_generate),
                ):
                    module.main()
        exit_code = 0
    finally:
        if hasattr(module, "simulation_app"):
            if sys.exception() is not None:
                traceback.print_exc()
            module.simulation_app.close(exit_code)
    raise SystemExit(exit_code)

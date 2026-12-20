import argparse
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "8f1e6d2d6d7bda829a343d7e8283f4ec3fe75be5"
PRODUCTION = "2daf695eba9ef1acfecf78ce163b55fe9bef2729"
CONTROL = Path("packages/robot_control")
HARDWARE = "run_yam_hardware.py"
SUBCOMMANDS = ("inspect", "leader", "gravity-comp", "record-sinusoid")
BASELINE = "checks/run_yam_baseline.py"
BENCHMARK = "checks/check_yam_benchmark.py"
REPLAY = "checks/check_yam_replay.py"
EVALUATE = "eval/evaluate.py"
EVALUATION = "--task PutPotOnCooktop-v0 --policy m:f --asset-category pot=Pot_eval --asset-category cooktop=Cooktop_eval"
DEMOS = ("PutPotOnCooktop", "HangMugOnTree", "PutChargerInDrawer")
PROFILES = ("original", "balanced", "quality")
SIM = ("--headless --device cpu --enable_cameras --camera_renderer isaac_rtx --ovrtx_profile original "
       "--newton_profile quality --render_profile balanced --ovrtx_product_layout separate --ovrtx_antialiasing FXAA "
       "--visualizer kit --livestream 1 --xr --experience sim.kit --kit_args debug --verbose --info --deterministic "
       "--anim_recording_enabled --anim_recording_start_time 1.5 --anim_recording_stop_time 3.5 --max_visible_envs 4")
IMAGES = "--camera_width 64 --camera_height 48 --image_downsample_factor 2 --observation_modalities rgb"
APPEARANCE = ("--discard_first_n_frames 9 --discard_last_n_frames 8 --enable_domain_randomization "
              "--hdris_path sky --materials_path surfaces --enable_material_replacement --disable_material_properties "
              "--save_lerobot --remove_stats --resume --task_profile profile.json --seed 7 --asset pot=one "
              "--assets_root_path objects --enable_gripper_clamp --task_description sample")
OTHER_MATERIALS = "--disable_material_replacement --enable_material_properties"
GENERATION = "--task pot --input_file in.hdf5 --output_root out"
ANNOTATION = "--task pot --input_file in.hdf5 --output_file out.hdf5"


@dataclass(frozen=True)
class Command:
    script: str
    required: str
    options: tuple[str, ...]


OUTPUT_CHECKS = (
    (REPLAY, SIM),
    ("checks/check_yam_demos.py", *(f"--headless --demo {demo}" for demo in DEMOS)),
    ("checks/check_yam_lerobot.py", "--headless --recording in.hdf5"),
    ("checks/check_yam_mimic.py", *(f"--headless --demo {demo} --operation {operation}"
                                    for demo in DEMOS for operation in ("annotate", "generate", "ik"))),
    ("checks/check_yam_sysid.py", *(f"--headless --side {side} --recording in.hdf5" for side in ("left", "right"))),
    ("checks/check_yam_viewports.py", ""),
    *((f"checks/check_yam_{name}.py", "--headless") for name in ("teleop", "overlays", "policy")),
)
CASES = (
    *(Command(script, "", ("--repeat", "--write-golden", *(f"--output-dir out {flags}" for flags in options)))
      for script, *options in OUTPUT_CHECKS),
    Command(BENCHMARK, "", ("--headless --repeat",)),
    Command(BASELINE, "", ("--only check_yam_replay.py,check_yam_sysid.py --only check_yam_policy.py --repeat",)),
    Command(HARDWARE, "inspect", ("leader", "gravity-comp", "record-sinusoid --output out.npz",
        "--debug --config a --mjcf b inspect --json", "inspect --config c --mjcf d",
        "leader --address localhost:9000 --hz 20 --left-channel a --right-channel b --execute",
        "gravity-comp --channel can0 --config a --mjcf b --execute",
        "record-sinusoid --output out.npz --side left --joints 1 3 --duration 5 --config a --mjcf b --execute "
        "--channel can0 --hz 80 --max-error 0.1 --countdown 1 --center 0 1 2 3 4 5 --raise-duration 4 "
        "--amplitude 0.2 --start-hz 0.4 --end-hz 2.5 --ramp 2 --max-velocity 1.5")),
    Command("download_data.py", "", ("--all", "--task PutPotOnCooktop --source human_source --parts objects --local-dir out "
        "--revision test --repo example/test --domain_randomization --hdris --materials", "--demo input.hdf5")),
    Command("eval/benchmark_eval_throughput.py", "", (f"{SIM} {IMAGES} --num_steps 2 --warmup_steps 1 --capture_frame img.png "
        "--task pot --asset pot=one --num_envs 3 --init_joint_pos_randomization 0.2 --seed 3 --capture_camera_grid grid.png "
        "--static_camera_samples 2 --enable_domain_randomization --hdris_path sky --materials_path wall --use_unseen_materials",)),
    Command(EVALUATE, "--task pot --policy m:f", ("--task pot --policy m:f --devices cpu --episodes 3 --dry-run "
        "--asset-category pot=Pot_eval --assets-root objects --pairing cartesian --policy-config p --task-description pick "
        "--task-overrides t --output-root out --num-envs 3 --timeout-steps 20 --seed 3 --observations rgb "
        "--camera-width 64 --camera-height 48 --image-downsample-factor 2 --enable-domain-randomization --hdris-path sky "
        "--materials-path wall --use-unseen-materials --record-video --video-camera wrist --headless --resume",)),
    Command("fit_sim_gains_isaaclab.py", "--output_dir out --physics_hz 120 --test", (
        f"--output_dir out {SIM.replace('--enable_cameras', '')} --task pot --arm_side left "
        "--task_mode evaluation --task_profile cfg --control_hz 60 --trim_start 2 --trim_end 3 "
        "--max_seconds 3 --lm_iters 5 --evaluate_dir fits --real_npzs a b",)),
    Command("launch_follower.py", "", (f"{SIM} --port 12345 --asset pot=one --asset cooktop=two --task pot --demos_per_asset 4 "
        "--init_joint_pos_randomization 0.1 --data_output_dir out --data_output_filename file --enable_pose_schedule "
        "--enable_gripper_clamp --disable_grasp_ray_viz",)),
    Command("mimic/annotate_demos.py", ANNOTATION, (f"{ANNOTATION} {SIM} --auto --seed 12 --assets_root_path obj --task_profile p",)),
    Command("mimic/generate_dataset.py", GENERATION, (f"{GENERATION} {SIM} {IMAGES} {APPEARANCE} --lerobot_disk_buffer "
        "--generation_num_trials 2 --num_envs 4 --pause_subtask --enable_live_grasp_correction "
        "--live_grasp_correction_max_translation_m 0.1 --live_grasp_correction_max_rotation_deg 8",
        f"{GENERATION} {OTHER_MATERIALS}")),
    Command("precompute_asset_sizes.py", "", ("--dir objects", "--usd asset.usd")),
    Command("replay_data.py", "", (f"{SIM} {IMAGES} {APPEARANCE} --num_envs 3 --episode_ids 0 2 --task pot --dataset_file data "
        "--output_root out --fps 24 --replay_mode action --diagnostics_dir logs --max_steps 10 "
        "--replay_max_pending_images 20 --replay_max_pending_video_encodes 3",
        f"{OTHER_MATERIALS} --batch_size 4 --state_render_only --diagnostics_only")),
)


class Probe(Enum):
    ARGUMENTS, GOLDEN, EXISTING = range(3)
    FAILED_WORKER, BOTH_SUCCEED, FIRST_FAILS, SECOND_FAILS = (7,), (0, 0), (7, 0), (0, 7)


def offline(root):
    excluded = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_WORKING_DIR", "SIMSCALE_ROBOT_CONFIG")
    env = {k: v for k, v in os.environ.items() if k not in excluded and not k.startswith(("GIT_", "UV_PROJECT"))}
    return dict(env, UV_OFFLINE="1", HF_HUB_OFFLINE="1", TMPDIR=str(root), PYTHONHASHSEED="0", PYTHONNOUSERSITE="1",
                COLUMNS="80", GIT_ALLOW_PROTOCOL="", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")


def probe():
    _, name, script, *args = sys.argv
    mode = Probe[name]
    checkout = Path.cwd()
    if checkout == ROOT or not Path(script).resolve().is_relative_to(checkout / "scripts"):
        raise ValueError(f"Expected a script in a temporary checkout, found {checkout / script}")
    sys.path[0] = str(Path(script).resolve().parent)
    sys.argv = [script] if mode is Probe.ARGUMENTS else [script, *args]
    if mode in (Probe.ARGUMENTS, Probe.GOLDEN):
        method = "parse_known_args" if mode is Probe.GOLDEN else "parse_args"
        parse = getattr(argparse.ArgumentParser, method)

        def record(parser):
            for case in [args] if mode is Probe.GOLDEN else map(str.split, args):
                result = parse(parser, case)
                values, flags = result if mode is Probe.GOLDEN else (result, [])
                print("PARSED", sorted(vars(values).items()), flags)
            raise SystemExit(0)

        with patch.object(argparse.ArgumentParser, method, record):
            runpy.run_path(script, run_name="__main__")
    elif mode is Probe.EXISTING:
        def reject_worker(event, details):
            if event == "subprocess.Popen" and any(str(arg).endswith(".py") for arg in details[1]):
                raise SystemExit(99)

        def guard(frame, event, arg):
            if event == "call" and frame.f_code.co_name in ("launch_app", "launch_simulation"):
                raise SystemExit(99)

        sys.addaudithook(reject_worker)
        sys.setprofile(guard)
        runpy.run_path(script, run_name="__main__")
    else:
        run = subprocess.run
        statuses = iter(mode.value)

        def child(command, **kwargs):
            if command[0] == sys.executable and str(command[1]).endswith(".py"):
                expected = [script] if script == f"scripts/{BENCHMARK}" else [script, "--output-dir", command[-1]]
                if args == ["--repeat"] and (command[1:] != expected or str(command[-1]).startswith("-")):
                    raise ValueError(f"Invalid repeat worker arguments for {script}: {command[1:]}")
                print("CHILD", Path(command[1]).name, *command[2:])
                status = next(statuses)
                if status == 0 and "--output-dir" in command:
                    output = Path(command[command.index("--output-dir") + 1])
                    output.resolve().relative_to(checkout)
                    shutil.copytree("scripts/checks/data/golden", output)
                command = [sys.executable, "-c", f"raise SystemExit({status})"]
            return run(command, **kwargs)

        with patch.object(subprocess, "run", child):
            runpy.run_path(script, run_name="__main__")


@contextmanager
def checkouts():
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        folder = Path(temporary).resolve()
        reference, candidate = folder / "before", folder / "actual"
        env = offline(folder)
        for path, commit in ((reference, REFERENCE), (reference / "pinned", PRODUCTION), (candidate / "pinned", PRODUCTION)):
            path.resolve().relative_to(folder)
            subprocess.run(["git", "clone", "-qn", "--shared", ROOT, path], env=dict(env, GIT_ALLOW_PROTOCOL="file"), check=True)
            path.resolve().relative_to(folder)
            subprocess.run(["git", "checkout", "--quiet", "--detach", commit], cwd=path, env=env, check=True)
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, env=env, text=True)
        for name in files.rstrip("\0").split("\0"):
            target = candidate / name
            (folder / target.parent.resolve().relative_to(folder)).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, folder / target.resolve().relative_to(folder))
        for root in reference, candidate:
            for project in (root, root / CONTROL):
                (project / ".venv").resolve().relative_to(folder)
                subprocess.run(["uv", "sync", "--locked", "--offline", "-q"], cwd=project, env=offline(root), check=True)
        yield reference, candidate


class ScriptCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roots = cls.enterClassContext(checkouts())

    def test_pinned_commits(self):
        for commit in (REFERENCE, PRODUCTION):
            subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, env=offline(ROOT), check=True)

    def test_offline_projects(self):
        for root in self.roots:
            for project, package in ((root, "simscale"), (root / CONTROL, "simscale_control")):
                for name, path in ((package, project), ("simscale_teleop", root / "packages/simscale_teleop")):
                    code = f"import {name} as module\nprint(module.__file__)"
                    found = subprocess.check_output([project / ".venv/bin/python", "-I", "-c", code],
                                                    cwd=project, env=offline(root), text=True)
                    self.assertEqual(Path(found.strip()).resolve(), path / name / "__init__.py")

    def invoke(self, root, script, *args, mode: Probe | None = None, status=0):
        project = root / CONTROL if script == HARDWARE else root
        probe_args = (__file__, mode.name) if mode is not None else ()
        cwd = root / "pinned" if args == ("--write-golden",) else root
        result = subprocess.run([project / ".venv/bin/python", *probe_args, f"scripts/{script}", *args], cwd=cwd,
                                env=offline(root), text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=120)
        self.assertEqual(result.returncode, status, (result.args, result.stdout, result.stderr))
        if mode is Probe.EXISTING:
            self.assertIn("FileExistsError", result.stderr)
        return result.stdout.replace(str(root), "<checkout>")

    def test_help(self):
        for form in (*((cmd.script,) for cmd in CASES), (REPLAY, "--write-golden"),
                     *((HARDWARE, subcommand) for subcommand in SUBCOMMANDS)):
            with self.subTest(form=form):
                before, after = (self.invoke(root, *form, "--help") for root in self.roots)
                self.assertIn("usage:", before)
                self.assertEqual(before, after)

    def test_arguments(self):
        before, after = (self.invoke(root, REPLAY, "--headless", "--write-golden", "--device", "cpu", mode=Probe.GOLDEN)
                         for root in self.roots)
        self.assertIn("PARSED ", before)
        self.assertEqual(before, after)
        for cmd in CASES:
            with self.subTest(script=cmd.script):
                cases = [cmd.required, *cmd.options]
                if any("--ovrtx_profile" in case for case in cases):
                    cases.extend(f"{cases[0]} --viz kit --ovrtx_profile {p} --newton_profile {p}" for p in PROFILES)
                before, after = (self.invoke(root, cmd.script, *cases, mode=Probe.ARGUMENTS) for root in self.roots)
                self.assertEqual(before.count("PARSED "), len(cases))
                self.assertEqual(before, after)

    def test_status(self):
        dry_runs = []
        for root in self.roots:
            self.invoke(root, HARDWARE, "inspect", "--json")
            self.invoke(root, "precompute_asset_sizes.py", status=1)
            self.invoke(root, "fit_sim_gains_isaaclab.py", "--output_dir", "out", status=2)
            dataset = (root / "scripts/checks/data/golden/yam_replay.hdf5").resolve(strict=True)
            for flags in ("--num_envs 3 --replay_mode action", "--batch_size 4 --state_render_only --diagnostics_only"):
                self.invoke(root, "replay_data.py", "--dataset_file", dataset, *flags.split(), status=2)
            (root / "results/PutPotOnCooktop").resolve().relative_to(root)
            dry_runs.append(self.invoke(root, EVALUATE, *EVALUATION.split(), "--dry-run"))
            target = (root / "pinned/scripts/checks").resolve().relative_to(root)
            shutil.copytree(root / "scripts/checks", root / target)
            self.assertIn("CHILD", self.invoke(root, REPLAY, "--write-golden", mode=Probe.FAILED_WORKER, status=7))
            for command, status in (("demos", 7), ("mimic", 7), ("sysid", 1)):
                script = f"checks/check_yam_{command}.py"
                flags = ("--side", "left") if command == "sysid" else ("--demo", "PutPotOnCooktop")
                self.invoke(root, script, *flags, status=2)
                self.assertIn("CHILD", self.invoke(root, script, mode=Probe.FAILED_WORKER, status=status))
            output_dir = (root / "eval-output").resolve().relative_to(root)
            self.assertIn("CHILD", self.invoke(root, EVALUATE, *EVALUATION.split(), "--output-root", str(output_dir),
                                               mode=Probe.FAILED_WORKER, status=1))
            for cmd in CASES:
                with self.subTest(root=root, script=cmd.script):
                    self.invoke(root, cmd.script, *cmd.required.split(), "--unknown-option", status=2)
            for script, *_ in OUTPUT_CHECKS:
                with self.subTest(root=root, existing=script):
                    self.invoke(root, script, "--output-dir", "scripts", mode=Probe.EXISTING, status=1)
            for script, failure in (*((name, 7) for name, *_ in OUTPUT_CHECKS), (BENCHMARK, 1), (BASELINE, 1)):
                flags = ("--only", "check_yam_policy.py,check_yam_replay.py") if script == BASELINE else ("--repeat",)
                for codes in (Probe.BOTH_SUCCEED, Probe.FIRST_FAILS, Probe.SECOND_FAILS):
                    with self.subTest(root=root, script=script, codes=codes):
                        status = 0 if codes is Probe.BOTH_SUCCEED else failure
                        output = self.invoke(root, script, *flags, mode=codes, status=status)
                        if script == BASELINE:
                            self.assertIn("CHILD check_yam_policy.py --headless\nCHILD check_yam_replay.py --headless", output)
                        self.assertEqual(output.count("CHILD"), 1 if codes is Probe.FIRST_FAILS and script != BASELINE else 2)
        self.assertIn("results/PutPotOnCooktop/", dry_runs[0])
        self.assertEqual(*dry_runs)


if __name__ == "__main__":
    probe()

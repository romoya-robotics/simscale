import ast
import unittest
from copy import deepcopy
from dataclasses import MISSING
from pathlib import Path

import numpy as np
import torch
import yaml
from isaaclab.utils import configclass
from isaaclab.utils.dict import update_class_from_dict

from simscale.robot.manipulator import GripperSpec, Side
from simscale.robot.spec import RobotSpec, get_robot, migrate_robot_config


@configclass
class TaskCfg:
    _robot_spec: RobotSpec = MISSING


class GripperTest(unittest.TestCase):
    def test_legacy_yam_document(self):
        raw = get_robot(overrides={"gripper": {"left_finger_open_pos": -0.03}}).raw
        raw.pop("manipulators", None)
        raw.pop("usd_dir", None)
        for arm in raw["arms"].values():
            arm.pop("name", None)
        raw["cameras"]["left_wrist"]["prim_path"] = "{ENV_REGEX_NS}/Custom"
        saved = {"_robot_spec": {"name": "yam", "raw": raw}}
        del raw["gripper"]["command_joint"]
        with self.assertRaisesRegex(ValueError, "joint"):
            RobotSpec("yam", raw)
        with self.assertRaisesRegex(ValueError, "joint"):
            migrate_robot_config(saved)
        del raw["gripper"]["mirror_joints"]
        spec = RobotSpec("yam", raw)
        self.assertEqual(migrate_robot_config(saved)["_robot_spec"]["raw"], spec.raw)
        self.assertEqual(spec.gripper_for(Side.LEFT), GripperSpec("left_finger", ("right_finger",), -0.03, 0.0))
        self.assertEqual(spec.camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/Custom")
        self.assertNotIn("command_joint", raw["gripper"])

    def test_robot_spec_config_reload(self):
        source = get_robot(overrides={"gripper": {"left_finger_open_pos": -0.03}})
        config = TaskCfg(source).to_dict()
        raw = yaml.safe_load(yaml.safe_dump(source.raw))
        self.assertEqual(config["_robot_spec"], {"name": "yam", "raw": raw})
        target = TaskCfg(get_robot())
        target.from_dict(config)
        self.assertEqual(target._robot_spec.finger_open("left"), -0.03)
        self.assertEqual(target._robot_spec.finger_open("right"), -0.0475)

    def test_saved_finger_defaults(self):
        positions = {"left_finger": -0.03, "right_finger": -0.03}
        saved = {"scene": {"right_arm": {"init_state": {"joint_pos": positions}}},
                 "_gripper_defaults_m": [[None, None], [None, -0.03]]}
        migrated = migrate_robot_config(saved)
        self.assertEqual(migrated["scene"]["right_arm"]["init_state"]["joint_pos"],
                         {"left_finger": -0.03, "right_finger": None})
        self.assertEqual(positions["right_finger"], -0.03)
        self.assertEqual(migrate_robot_config(migrated), migrated)
        positions["right_finger"] = False
        with self.assertRaisesRegex(ValueError, "False"):
            migrate_robot_config({**saved, "_gripper_defaults_m": (None, 0.0)})

    def test_invalid_finger_defaults(self):
        for value in (None, (0.0,), (None, (0.0,)), ("bad", None), (None, (False, None)), (None, float("nan"))):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as raised:
                    migrate_robot_config({"_gripper_defaults_m": value})
                self.assertIn(repr(value), str(raised.exception))

    def test_saved_gripper_cache(self):
        target = TaskCfg(get_robot())
        target.from_dict(migrate_robot_config({"_robot_spec": {"_grippers": {}}}))
        self.assertEqual(target._robot_spec.finger_open("left"), -0.0475)
        robot = {"raw": {"gripper": {"left_finger_open_pos": -0.03}}, "_grippers": {"left": {"open_m": -0.04}}}
        saved = {"_robot_spec": robot}
        target.from_dict(migrate_robot_config(saved))
        self.assertEqual(target._robot_spec.finger_open("left"), -0.03)
        self.assertIn("_grippers", robot)
        robot["_griper"] = {}
        with self.assertRaisesRegex(KeyError, "_griper"):
            target.from_dict(migrate_robot_config(saved))

    def test_invalid_robot_mapping(self):
        for value in (None, []):
            with self.assertRaisesRegex(ValueError, "robot mapping"):
                RobotSpec("yam", value)
            target = TaskCfg(get_robot())
            target.from_dict({"_robot_spec": {"raw": value}})
            with self.assertRaisesRegex(ValueError, "robot mapping"):
                target._robot_spec.finger_open("left")

    def test_integer_endpoint_reload(self):
        for config in (TaskCfg(get_robot()), TaskCfg(get_robot(overrides={"gripper": {"left_finger_closed_pos": 0}}))):
            saved = {"_robot_spec": {"raw": {"gripper": {"left_finger_closed_pos": -1}}}}
            config.from_dict(migrate_robot_config(saved))
            target = TaskCfg(get_robot())
            target.from_dict(config.to_dict())
            self.assertEqual(target._robot_spec.finger_closed("left"), -1.0)

    def test_partial_gripper_in_full_task(self):
        target = TaskCfg(get_robot(overrides={"gripper": {"right_finger_open_pos": -0.04, "command_joint": "jaw"}}))
        patch = TaskCfg(get_robot()).to_dict()
        patch["_robot_spec"]["raw"]["gripper"] = {"left_finger_open_pos": np.float64(-0.03)}
        target.from_dict(migrate_robot_config(patch))
        self.assertEqual(target._robot_spec.finger_open("left"), -0.03)
        self.assertEqual(target._robot_spec.finger_open("right"), -0.04)
        self.assertEqual(target._robot_spec.gripper_for(Side.LEFT).command_joint, "jaw")

    def test_partial_reload(self):
        target = get_robot()
        update_class_from_dict(target, {"raw": {"gripper": {"left_finger_open_pos": -0.03}}})
        self.assertEqual(target.finger_open("left"), -0.03)

    def test_reload_swaps_endpoints(self):
        target = get_robot()
        swap = {"left_finger_open_pos": 0.0, "left_finger_closed_pos": -0.0475}
        update_class_from_dict(target, {"raw": {"gripper": swap}})
        self.assertTrue(target.gripper_for(Side.LEFT).closes(0.0, -0.01, 0.0))
        update_class_from_dict(target, {"raw": {"gripper": {"left_finger_open_pos": -0.0475}}})
        with self.assertRaisesRegex(ValueError, "travel"):
            target.gripper_for(Side.LEFT)

    def test_direction_comparisons(self):
        envs = Path(__file__).resolve().parents[1] / "simscale/envs"
        violations = []
        for path in (
            "tasks/yam_bimanual_env.py",
            "tasks/hang_mug_on_tree_manager.py",
            "tasks/put_charger_in_drawer_manager.py",
            "mimic/put_charger_in_drawer_mimic_env.py",
        ):
            source = (envs / path).read_text()
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.Compare):
                    continue
                operands = [node.left, *node.comparators]
                for left, op, right in zip(operands, node.ops, node.comparators):
                    if isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
                        text = " ".join(ast.get_source_segment(source, x) for x in (left, right))
                        if "_command" in text or "gripper_idx" in text:
                            violations.append(f"{path}:{node.lineno}")
        self.assertFalse(violations, violations)

    def test_invalid_overrides_fail_at_load(self):
        for override in (
            None, {"command_joint": " "}, {"command_joint": 1},
            {"mirror_joints": "joint"}, {"mirror_joints": [""]},
            {"mirror_joints": ["a", "a"]}, {"mirror_joints": ["left_finger"]},
            {"left_finger_open_pos": 0.0}, {"right_finger_closed_pos": True},
            {"left_finger_closed_pos": float("nan")}, {"right_finger_open_pos": float("inf")},
            {"left_finger_open_pos": "-0.05"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                get_robot(overrides={"gripper": override})

    def test_invalid_endpoints_name_the_value(self):
        with self.assertRaisesRegex(ValueError, str(10**309)):
            get_robot(overrides={"gripper": {"left_finger_closed_pos": 10**309}})
        with self.assertRaisesRegex(ValueError, "nan"):
            migrate_robot_config({"_resolved_config": {"robot": {"gripper": {"left_finger_open_pos": np.float64("nan")}}}})

    def test_float32_travel_must_be_finite_and_nonzero(self):
        for start, end in ((0.04, 0.0400000001), (0.0, 1e39), (-3e38, 3e38), (0, 3.40282355e38)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "travel"):
                GripperSpec("finger", (), start, end)

    def test_travel_must_fit_tensor_precision(self):
        for dtype in (torch.float16, torch.bfloat16):
            for end in (0.040001, 3.4e38):
                gripper = GripperSpec("finger", (), 0.04, end)
                with self.subTest(dtype=dtype, end=end), self.assertRaisesRegex(ValueError, "travel"):
                    gripper.closure(torch.tensor([0.04, end], dtype=dtype))

    def test_integer_bounds_outside_int64(self):
        for sign in (1, -1):
            gripper = GripperSpec("finger", (), 0, sign * 10**20)
            self.assertEqual(gripper.grasp_limit_m(torch.tensor(0.0), 0.001), torch.tensor(sign * 0.001))

    def test_tensor_closure_at_nonzero_endpoints(self):
        self.assertEqual(GripperSpec("jaw", (), 0.99999996, 1).closure(torch.tensor([1])).item(), 1.0)
        for sign in (1, -1):
            gripper = GripperSpec("finger", (), sign * 0.0475, sign * 0.04)
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64):
                with self.subTest(sign=sign, dtype=dtype):
                    endpoints = torch.tensor([gripper.open_m, gripper.closed_m], dtype=dtype)
                    self.assertEqual(gripper.closure(endpoints).tolist(), [0.0, 1.0])

    def test_complex_closure_preserves_components(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for dtype, start_m in ((torch.complex64, -0.028), (torch.complex128, 0.013)):
                positions = torch.tensor([start_m, 0, start_m * (1 - 1j)], dtype=dtype, device=device)
                closure = GripperSpec("jaw", (), start_m, 0).closure(positions)
                torch.testing.assert_close(closure, positions.new_tensor([0, 1, 1j]), rtol=0, atol=0)

    def test_task_overrides_are_per_side(self):
        for value in (np.float16(-0.045), np.float32(-0.045), np.float64(-0.045),
                      np.longdouble(-0.045), np.int64(-1), np.uint64(1)):
            overrides = {"gripper": {"left_finger_open_pos": value}}
            spec = get_robot(overrides=overrides)
            self.assertEqual(spec.finger_open("left"), float(value))
            target = TaskCfg(get_robot())
            target.from_dict(yaml.safe_load(yaml.safe_dump(TaskCfg(spec).to_dict())))
            self.assertEqual(target._robot_spec.finger_open("left"), float(value))
            sparse = {"_robot_spec": {"raw": overrides}, "_resolved_config": {"robot": deepcopy(overrides)}}
            target = TaskCfg(get_robot())
            target._resolved_config = {"robot": {"gripper": {"left_finger_open_pos": -0.03}}}
            target.from_dict(migrate_robot_config(sparse))
            self.assertEqual(target._resolved_config["robot"]["gripper"]["left_finger_open_pos"], float(value))
            self.assertEqual(target._robot_spec.finger_open("left"), float(value))
            self.assertIs(overrides["gripper"]["left_finger_open_pos"], value)
        spec = get_robot(overrides={"gripper": {
            "finger_friction": 0.5, "right_finger_open_pos": 0.05, "right_finger_closed_pos": 0.01,
        }})
        self.assertEqual(spec.finger_friction, 0.5)
        self.assertEqual(spec.gripper_for(Side.LEFT).open_m, -0.0475)
        right = spec.gripper_for(Side.RIGHT)
        self.assertEqual((right.open_m, right.closed_m), (0.05, 0.01))
        self.assertEqual((spec.finger_open("right"), spec.finger_closed("right")), (0.05, 0.01))
        self.assertTrue(right.opens(0.03, 0.04, 1e-6))
        self.assertEqual(right.grasp_limit_m(torch.tensor(0.012), 0.005), torch.tensor(0.01))

    def test_mirrored_directions(self):
        yam = get_robot().gripper_for(Side.LEFT)
        self.assertEqual(yam, GripperSpec("left_finger", ("right_finger",), -0.0475, 0.0))
        mirror = GripperSpec("left_finger", ("right_finger",), 0.0475, 0.0)
        for gripper, sign in ((yam, 1), (mirror, -1)):
            with self.subTest(gripper=gripper):
                self.assertEqual(gripper.closure(gripper.open_m), 0.0)
                self.assertEqual(gripper.closure(gripper.closed_m), 1.0)
                self.assertEqual(gripper.closure(gripper.open_m / 2), 0.5)
                step = 1 / 128
                prev = sign * torch.full((5,), -2 * step)
                cmd = sign * torch.arange(-4, 1) * step
                self.assertEqual(gripper.opens(prev, cmd, step).tolist(), [True, False, False, False, False])
                self.assertEqual(gripper.closes(prev, cmd, step).tolist(), [False, False, False, False, True])
                self.assertEqual(gripper.opened_by(prev, cmd, step).tolist(), [True, True, False, False, False])
                limit = gripper.grasp_limit_m(cmd, step)
                self.assertEqual(limit.tolist(), [sign * x * step for x in (-3, -2, -1, 0, 0)])
                self.assertEqual(gripper.past_limit(prev, limit).tolist(), [True, False, False, False, False])
                p = torch.tensor(-0.02 * sign, dtype=torch.float32)
                self.assertFalse(gripper.opens(p, p - sign * 1e-6, 1e-6))
                self.assertFalse(gripper.closes(p, p + sign * 1e-6, 1e-6))

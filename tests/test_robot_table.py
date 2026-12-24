import unittest

import numpy as np
from isaaclab.utils.dict import to_dict, update_class_from_dict

from simscale.robot.manipulator import GripperSpec, Side
from simscale.robot.robot import Finger, Gripper
from simscale.robot.spec import RobotSpec, get_robot, migrate_robot_config


class RobotTableTest(unittest.TestCase):
    def test_side_counts(self):
        raw = get_robot().raw
        left, right = raw["manipulators"].values()
        for rows, missing, repeated in (
            ((), ["left", "right"], []), ((left,), ["right"], []), ((right,), ["left"], []),
            ((left, left), ["right"], ["left"]), ((right, right), ["left"], ["right"]),
            ((left, left, right), [], ["left"]), ((right, right, left), [], ["right"]),
            ((left, left, right, right), [], ["left", "right"]),
        ):
            with self.subTest(missing=missing, repeated=repeated):
                raw["manipulators"] = {f"arm{i}": row for i, row in enumerate(rows)}
                with self.assertRaises(ValueError) as error:
                    RobotSpec("yam", raw)
                self.assertEqual(str(error.exception), f"Manipulator sides: missing={missing}, repeated={repeated}")

    def test_table_order(self):
        raw = get_robot().raw
        left, right = raw["manipulators"].values()
        for rows in ({"b": left, "a": right}, {"a": right, "b": left}):
            spec = RobotSpec("yam", {**raw, "manipulators": rows})
            self.assertEqual([arm.name for arm in spec.manipulators], list(rows))
            self.assertEqual(spec.manipulator_for(Side.LEFT).name, "b")
            self.assertEqual(spec.manipulator_for(Side.RIGHT).name, "a")

    def test_omitted_cameras(self):
        raw = get_robot().raw
        del raw["cameras"]
        self.assertEqual(RobotSpec("yam", raw).camera_names, [])
        self.assertNotIn("cameras", raw)
        patch = {"_robot_spec": {"raw": {"usd_dir": "robot"}}}
        self.assertEqual(migrate_robot_config(patch), patch)

    def test_invalid_scene(self):
        for scene in (None, {"right_arm": None}, {"left_arm": {"init_state": None}},
                      {"right_arm": {"init_state": {"joint_pos": None}}}):
            with self.subTest(scene=scene), self.assertRaisesRegex(ValueError, "scene.*None"):
                migrate_robot_config({"_gripper_defaults_m": (None, None), "scene": scene})

    def test_pre_table_document(self):
        raw = get_robot(overrides={"gripper": {"command_joint": "custom"}}).raw
        del raw["usd_dir"], raw["manipulators"]
        with self.assertRaisesRegex(ValueError, "usd_dir"):
            RobotSpec("yam", raw)
        for arm in raw["arms"].values():
            del arm["name"]
        spec = RobotSpec("yam", raw)
        self.assertEqual(spec.manipulator_for(Side.RIGHT).gripper.command_joint, "custom")
        self.assertNotIn("manipulators", raw)

    def test_independent_arm_lists(self):
        rows = get_robot().raw["manipulators"]
        patch = {"manipulators": dict.fromkeys(rows, rows["left_arm"])}
        saved = migrate_robot_config({"_robot_spec": {"raw": patch}})
        for arms in (rows, saved["_robot_spec"]["raw"]["manipulators"]):
            left, right = arms["left_arm"], arms["right_arm"]
            left["arm_joints"][0], left["home_rad"][0] = "new_joint", 1
            left["fingers"].reverse()
            actual = right["arm_joints"][0], right["home_rad"][0], right["fingers"]
            self.assertEqual(actual, ("joint1", 0, ["lf", "rf"]))

    def test_partial_rows_in_full_task(self):
        patch = to_dict(get_robot())
        patch["raw"]["manipulators"] = {"left_arm": {"articulation": "right_arm"}, "right_arm": {"articulation": "left_arm"}}
        spec = get_robot()
        update_class_from_dict({"_robot_spec": spec}, migrate_robot_config({"_robot_spec": patch}))
        self.assertEqual(spec.arm_position("left"), (0.2525, -0.305, 0.76))
        self.assertEqual(spec.arm_position("right"), (0.2525, 0.305, 0.76))

    def test_cache_only_patch(self):
        saved = {"_robot_spec": {"_camera_paths": {}, "manipulators": [], "typo": 1}}
        self.assertEqual(migrate_robot_config(saved), {"_robot_spec": {"typo": 1}})

    def test_reloaded_arm_and_camera(self):
        spec = get_robot()
        arm = {"prim_root": "West", "position": [0.27, 0.31, 0.76]}
        update_class_from_dict(spec, {"raw": {"arms": {"left": arm}}})
        self.assertEqual(spec.arm_position("left"), (0.27, 0.31, 0.76))
        self.assertEqual(spec.arm_prim_root("left_arm"), "West")
        self.assertEqual(spec.camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/West/arm/link_6/wrist_camera")

    def test_restore_wrist_paths(self):
        spec = get_robot()
        original = to_dict(spec)
        for path in ("{ENV_REGEX_NS}/LeftArm/arm/link_6/wrist_camera", "{ENV_REGEX_NS}/CustomCamera"):
            update_class_from_dict(spec, {"raw": {"cameras": {"left_wrist": {"prim_path": path}}}})
            self.assertEqual(spec.camera_prim_path("left_wrist"), path)
        update_class_from_dict(spec, original)
        update_class_from_dict(spec, {"raw": {"arms": {"left": {"prim_root": "West"}}}})
        self.assertEqual(spec.camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/West/arm/link_6/wrist_camera")

    def test_saved_manipulator_cache(self):
        mount = {"arm": "left", "path": "arm/link_6/lens"}
        raw = {"cameras": {"left_wrist": {"prim_path": mount}}, "arms": {"left": {"prim_root": "West"}}}
        saved = {"_robot_spec": {"raw": raw, "_camera_paths": {"left_wrist": "stale"}, "manipulators": []}}
        spec = get_robot()
        update_class_from_dict({"_robot_spec": spec}, migrate_robot_config(saved))
        self.assertEqual(spec.camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/West/arm/link_6/lens")
        self.assertEqual(raw["cameras"]["left_wrist"]["prim_path"], mount)

    def test_yam(self):
        spec = get_robot()
        self.assertEqual([m.side for m in spec.manipulators], [Side.LEFT, Side.RIGHT])
        for side, name in ((Side.LEFT, "left_arm"), (Side.RIGHT, "right_arm")):
            arm = spec.manipulator_for(side)
            self.assertEqual((arm.name, arm.articulation), (name, name))
            self.assertEqual(arm.arm_joints, tuple(f"joint{i}" for i in range(1, 7)))
            self.assertEqual(arm.gripper, GripperSpec("left_finger", ("right_finger",), -0.0475, 0.0))
            self.assertEqual((arm.eef_body, arm.attach_body), ("link_6", "link_6"))
            self.assertEqual([f.path for f in arm.fingers], ["arm/left_finger", "arm/right_finger"])
            self.assertEqual(arm.home_rad, (0.0,) * 6)
            self.assertEqual(spec.articulations[name].usd_path, "simscale/robot/yam/arm/yam.usd")

    def test_wrist_cameras_follow_physical_arms(self):
        spec = get_robot(overrides={
            "arms": {"left": {"prim_root": "West"}, "right": {"prim_root": "East"}},
            "manipulators": {"left_arm": {"articulation": "right_arm"}, "right_arm": {"articulation": "left_arm"}},
        })
        self.assertEqual(spec.camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/West/arm/link_6/wrist_camera")
        self.assertEqual(spec.camera_prim_path("right_wrist"), "{ENV_REGEX_NS}/East/arm/link_6/wrist_camera")
        self.assertEqual(spec.camera_prim_path("top"), "{ENV_REGEX_NS}/TopCamera")
        override = {"cameras": {"left_wrist": {"prim_path": "{ENV_REGEX_NS}/CustomCamera"}}}
        self.assertEqual(get_robot(overrides=override).camera_prim_path("left_wrist"), "{ENV_REGEX_NS}/CustomCamera")
        with self.assertRaisesRegex(ValueError, "middle"):
            get_robot(overrides={"cameras": {"left_wrist": {"prim_path": {"arm": "middle"}}}})

    def test_calibration_overrides(self):
        points = [[0, 0, 1], [0, 1, 0], [0, -1, 0]]
        model = {"usd_file": "other.usd", "finger_keypoints": {"lf": points}}
        spec = get_robot(overrides={
            "gripper": {"models": {"other": model}, "right_finger_open_pos": 0.04, "attach_link": "arm/link_5"},
            "arms": {"left": {"quaternion": [0, 1, 0, 0], "controller": {"joint1": {"damping": 7}}}},
        }).with_gripper_model("other")
        self.assertEqual(spec.fingers["lf"]["keypoints"], points)
        self.assertEqual(spec.attach_link_name, "link_5")
        self.assertEqual(spec.manipulator_for(Side.RIGHT).attach_body, "link_5")
        self.assertEqual(spec.manipulator_for(Side.RIGHT).gripper.open_m, 0.04)
        self.assertEqual(spec.articulations["left_arm"].quaternion_wxyz, (0, 1, 0, 0))
        self.assertEqual(spec.arm_quaternion("left"), (1, 0, 0, 0))
        self.assertEqual(spec.controller_gains("left")["joint1"]["damping"], 7)

    def test_tuple_pose_override(self):
        for dtype in (int, np.int64, np.uint64, np.float16, np.float32, np.float64, np.longdouble):
            pose = {"position": tuple(map(dtype, (1, 2, 3))), "quaternion": tuple(map(dtype, (0, 0, 1, 0)))}
            spec = get_robot(overrides={"arms": {"left": pose}})
            self.assertEqual((spec.arm_position("left"), spec.arm_quaternion("left")), (pose["position"], (0, 1, 0, 0)))

    def test_array_overrides(self):
        points = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0]], dtype=np.float32)
        pose = {"position": np.array([1, 2, 3]), "quaternion": np.array([0., 0., 1., 0.])}
        spec = get_robot(overrides={"arms": {"left": pose}, "fingers": {"lf": {"keypoints": points}}})
        self.assertEqual((spec.arm_position("left"), spec.arm_quaternion("left")), ((1, 2, 3), (0, 1, 0, 0)))
        self.assertEqual(spec.finger_keypoints["lf"], points.tolist())

    def test_float32_rotation(self):
        for w, z in ((0.7071067690849304,) * 2, (1 + 2**-23, 0)):
            spec = get_robot(overrides={"arms": {"left": {"quaternion": [w, 0, 0, z]}}})
            self.assertEqual(spec.arm_quaternion("left"), (0, 0, z, w))
        with self.assertRaisesRegex(ValueError, "quaternion"):
            get_robot(overrides={"arms": {"left": {"quaternion": [1 + 2**-23 + 2**-48, 0, 0, 0]}}})

    def test_arm_overrides(self):
        right = {"fingers": ["rf", "lf"], "attach_body": "wrist"}
        spec = get_robot(overrides={"gripper": {"attach_link": "arm/tool"}, "manipulators": {"right_arm": right}})
        self.assertEqual([m.attach_body for m in spec.manipulators], ["tool", "wrist"])
        self.assertEqual(spec.attach_link_name, "tool")
        self.assertEqual(spec.contact_sensor_topology()["right_arm"][0][1], "RightArm/arm/right_finger")
        self.assertEqual(set(spec.fingers), {"lf", "rf"})
        finger = Finger({}, spec, "right_arm", finger_key="rf")
        self.assertEqual((finger.link, finger.sensor_name), ("right_finger", "right_arm_rf_contact"))
        for arm, body, keys in (("left_arm", "tool", ["lf", "rf"]), ("right_arm", "wrist", ["rf", "lf"])):
            gripper = Gripper({}, spec, arm, spec.grasp_detection, "target")
            self.assertEqual(gripper.attach_link_name, body)
            self.assertEqual([f.finger_key for f in gripper.fingers], keys)
        with self.assertRaisesRegex(KeyError, "unknown"):
            spec.arm_prim_root("unknown")

    def test_nested_legacy_patches_preserve_task_defaults(self):
        raw = get_robot().raw
        del raw["usd_dir"], raw["manipulators"], raw["gripper"]["command_joint"], raw["gripper"]["mirror_joints"]
        for arm in raw["arms"].values():
            del arm["name"]
        arm = {"init_state": {"joint_pos": {"left_finger": -0.0475, "right_finger": -0.0475}}}
        scene = dict.fromkeys(("left_arm", "right_arm"), arm)
        restored = migrate_robot_config({"scene": scene, "_gripper_defaults_m": (-0.0475, None)})["scene"]
        self.assertEqual(restored["right_arm"], arm)
        self.assertIsNone(restored["left_arm"]["init_state"]["joint_pos"]["left_finger"])
        for section, key, field, value in (
            ("arms", "left", "position", [0.27, 0.305, 0.76]),
            ("cameras", "top", "position", [0.12, 0.04, 1.66]),
            ("fingers", "lf", "keypoints", [[0, 0, 1], [0, 1, 0], [0, -1, 0]]),
        ):
            with self.subTest(section=section):
                patch = {**raw, section: {key: {field: value}}}
                spec = get_robot(overrides={"gripper": {"command_joint": "jaw"}})
                saved = {"_robot_spec": {"name": "yam", "raw": patch}}
                self.assertEqual(migrate_robot_config({**saved, "scene": scene})["scene"], scene)
                update_class_from_dict({"_robot_spec": spec}, migrate_robot_config(saved))
                self.assertEqual(spec.raw[section][key][field], value)
                self.assertEqual(spec.manipulator_for(Side.LEFT).gripper.command_joint, "jaw")

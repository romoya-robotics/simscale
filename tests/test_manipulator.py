import unittest

from simscale.robot.spec import RobotSpec, get_robot


class ManipulatorTest(unittest.TestCase):
    def test_required_fields(self):
        for field in ("side", "articulation", "arm_joints", "gripper", "eef_body",
                      "attach_body", "fingers", "home_rad", "command_joint", "mirror_joints"):
            data = get_robot().raw
            row = data["gripper"] if field in ("command_joint", "mirror_joints") else data["manipulators"]["left_arm"]
            del row[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                RobotSpec("yam", data)

    def test_invalid_values(self):
        for field, value in (
            ("side", "right"), ("side", "top"), ("articulation", "unknown"), ("eef_bodyy", "ignored"),
            ("arm_joints", ["joint1"] * 6), ("arm_joints", ["left_finger"] + list("abcde")),
            ("fingers", []), ("fingers", ["unknown"]), ("fingers", ["lf", "lf"]), ("home_rad", [0.0] * 5),
            ("home_rad", [10**309] * 6), ("home_rad", [0.0] * 7), ("home_rad", [float("nan")] * 6),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, field):
                get_robot(overrides={"manipulators": {"left_arm": {field: value}}})

    def test_bad_geometry(self):
        for path in ("arm/left_finger", "other/left_finger"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "fingers"):
                get_robot(overrides={"fingers": {"rf": {"path": path}}})
        for xs in ((0, 0, 0), (0.15, 0.1, 0.2)):
            with self.subTest(xs=xs), self.assertRaisesRegex(ValueError, "keypoints"):
                get_robot(overrides={"fingers": {"lf": {"keypoints": [[x, 0, 0] for x in xs]}}})
        with self.assertRaisesRegex(ValueError, "quaternion"):
            get_robot(overrides={"arms": {"right": {"quaternion": [2, 0, 0, 0]}}})

    def test_invalid_prim_paths(self):
        for bad in ("Left Arm", "1stArm", "Left.Arm"):
            for patch in (
                {"arms": {"left": {"prim_root": bad}}},
                {"fingers": {"lf": {"path": f"arm/{bad}"}}},
                {"cameras": {"left_wrist": {"prim_path": {"arm": "left", "path": f"arm/{bad}"}}}},
                {"cameras": {"top": {"prim_path": f"{{ENV_REGEX_NS}}/{bad}"}}},
                {"gripper": {"attach_link": f"arm/{bad}"}},
                {"manipulators": {"left_arm": {"attach_body": bad}}},
                {"manipulators": {"right_arm": {"eef_body": bad}}},
            ):
                with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, bad):
                    get_robot(overrides=patch)

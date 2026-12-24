import ast
import unittest
from dataclasses import dataclass
from typing import ClassVar, Literal

from t11_sites import Reason, Site, shared, sites


def scan(path, source, *, tracked=()):
    def nodes():
        yield from ast.walk(ast.parse(source, filename=path))

    return sites(path, source, nodes(), tracked=tracked)


@dataclass(frozen=True)
class PublishedScope:
    path: str
    tracked: frozenset[str] = frozenset({"simscale/configs/robot/yam.yaml"})
    method: ClassVar[str] = "test_scope"
    operation: ClassVar[str] = "shared"


@dataclass(frozen=True)
class PublishedScan:
    method: Literal["test_fixed_lookups", "test_allowed_lookups"]
    path: str
    source: str
    operation: ClassVar[str] = "scan"


SCOPE_CASES = (
    (PublishedScope("scripts/run_yam_hardware.py"), False),
    (PublishedScope("scripts/checks/check_yam_a.py"), False),
    (PublishedScope("simscale/robot/yam/arm/model.py"), False),
    (PublishedScope("packages/check.py"), False),
    (PublishedScope("scripts/checks/check_common.py"), True),
    (PublishedScope("scripts/checks/run_yam_baseline.py"), True),
    (PublishedScope("scripts/checks/check_robot_timing.py"), True),
    (PublishedScope("scripts/checks/sub/check_yam_a.py"), True),
    (PublishedScope("simscale/robot/new/model.py"), True),
)

SCRIPT = "scripts/test.py"
SCAN_CASES = (
    (PublishedScan("test_fixed_lookups", SCRIPT, "r.right_arm"),
     (Site(SCRIPT, 1, 0, "r.right_arm", Reason.ATTRIBUTE),)),
    (PublishedScan("test_fixed_lookups", SCRIPT, 'f"LeftArm/{key}"'),
     (Site(SCRIPT, 1, 2, "LeftArm/", Reason.NAME),)),
    (PublishedScan("test_fixed_lookups", SCRIPT, '"abc_joint1"'),
     (Site(SCRIPT, 1, 0, '"abc_joint1"', Reason.NAME),)),
    (PublishedScan("test_allowed_lookups", SCRIPT, '"arm"'), ()),
    (PublishedScan("test_allowed_lookups", SCRIPT, '"xjoint1"'), ()),
)


class PublishedSitesTest(unittest.TestCase):
    def test_scope(self):
        for case, expected in SCOPE_CASES:
            with self.subTest(method=case.method, operation=case.operation, case=case):
                self.assertEqual(shared(case.path, set(case.tracked)), expected)

    def test_lookups(self):
        for case, expected in SCAN_CASES:
            with self.subTest(method=case.method, operation=case.operation, case=case):
                self.assertEqual(scan(case.path, case.source), expected)


class SiteTest(unittest.TestCase):
    def test_shared_files_only(self):
        tracked = {"simscale/configs/robot/other.yaml"}
        source = 'r.left_arm = "joint3"'
        for path in (
            "scripts/run_yam_hardware.py",
            "scripts/checks/check_yam_a.py", "scripts/checks/check_yam_.py",
            "simscale/robot/other/model.py",
            "simscale/robot/other/parts/model.py",
            "packages/check.py",
            "scripts/checks/readme.md",
            "simscale_extra/run.py",
        ):
            self.assertEqual(scan(path, source, tracked=tracked), (), path)
        for path in (
            "scripts/checks/sub/check_yam_a.py", "scripts/checks/check_yam_tools/helper.py",
            "scripts/checks/check_robot_timing.py",
            "scripts/checks/check_common.py",
            "scripts/checks/run_yam_baseline.py",
            "scripts/tools/run_yam_hardware.py",
            "simscale/robot/others/model.py",
            "simscale/robot/other.py",
            "simscale/robot/manipulator.py",
        ):
            self.assertEqual(
                scan(path, source, tracked=tracked),
                (Site(path, 1, 0, "r.left_arm", Reason.ATTRIBUTE), Site(path, 1, 13, '"joint3"', Reason.NAME)),
                path,
            )

    def test_yam_names_in_docstrings(self):
        path = "simscale/robot/spec.py"
        for name in (
            *(f"joint{i}" for i in range(1, 7)),
            *(f"link_{i}" for i in range(1, 7)),
            "rootJoint_arm", "left_finger", "right_finger", "camera_mount", "camera_frame",
            "camera_d405", "left_arm", "right_arm", "LeftArm", "RightArm", "joint[1-6]",
        ):
            expression = f'"""Use /{name}_here."""'
            source = f"def configure():\n    {expression}"
            self.assertEqual(scan(path, source), (Site(path, 2, 4, expression, Reason.NAME),), name)

    def test_allowed_text_and_attributes(self):
        for source in (
            '"joint7"', '"link_0"', '"joint[1-7]"', '"camera_d406"',
            '"joint10"', '"link_7"', '"joint0"', '"LeftArms"', '"1right_arm"', '"joint1é"',
            '"αlink_5"', '"joint1²"', 'b"joint1"', "left_arm = 1", "r.left_arm_cfg", "r.right_arms",
            "r.LeftArm", "# r.left_arm and joint1",
        ):
            self.assertEqual(scan("scripts/test.py", source), (), source)

    def test_only_shared_source_must_parse(self):
        self.assertEqual(scan("scripts/checks/check_yam_a.py", "def"), ())
        with self.assertRaises(SyntaxError) as error:
            scan("scripts/checks/check_common.py", "def")
        self.assertEqual(error.exception.filename, "scripts/checks/check_common.py")

    def test_non_digit_numbers_are_boundaries(self):
        for source in ('"joint1½"', '"½joint1"', '"joint10/joint1"'):
            self.assertEqual(scan(SCRIPT, source), (Site(SCRIPT, 1, 0, source, Reason.NAME),))

    def test_from_import_reads_attributes(self):
        self.assertEqual(scan(SCRIPT, "from robot import left_arm"), (Site(SCRIPT, 1, 18, "left_arm", Reason.ATTRIBUTE),))
        self.assertEqual(scan(SCRIPT, "from robot import left_arm as l, right_arm"), (
            Site(SCRIPT, 1, 18, "left_arm", Reason.ATTRIBUTE), Site(SCRIPT, 1, 33, "right_arm", Reason.ATTRIBUTE),
        ))
        self.assertEqual(scan(SCRIPT, "from robot import other as left_arm\nimport right_arm"), ())
        name = "\N{FULLWIDTH LATIN SMALL LETTER L}eft_arm"
        source = f"from robot import ({name}\\\n as l, right_arm# comment\n as r)"
        self.assertEqual(scan(SCRIPT, source), (
            Site(SCRIPT, 1, 19, name, Reason.ATTRIBUTE), Site(SCRIPT, 2, 7, "right_arm", Reason.ATTRIBUTE),
        ))

    def test_aliased_dotted_import_reads_attributes(self):
        name = "\N{FULLWIDTH LATIN SMALL LETTER L}eft_arm"
        for newline in ("\n", "\r", "\r\n"):
            self.assertEqual(scan(SCRIPT, f"import Ω.{name}.\\{newline} Ω.right_arm as r"), (
                Site(SCRIPT, 1, 10, name, Reason.ATTRIBUTE), Site(SCRIPT, 2, 4, "right_arm", Reason.ATTRIBUTE),
            ))
        self.assertEqual(scan(SCRIPT, "import left_arm.other as right_arm, robot.left_arm"), ())
        self.assertEqual(scan(SCRIPT, "import robot.left_arm, robot.right_arm as arm"), (
            Site(SCRIPT, 1, 29, "right_arm", Reason.ATTRIBUTE),
        ))

    def test_class_patterns_read_attributes(self):
        source = (
            "match robot:\n"
            "    case Robot(left_arm=x, part=Part(right_arm=_)): pass\n"
            "    case Robot(  # right_arm=ignored\n"
            "        left_arm = (y), right_arm_size=_): pass"
        )
        expected = (
            Site(SCRIPT, 2, 15, "left_arm", Reason.ATTRIBUTE),
            Site(SCRIPT, 2, 37, "right_arm", Reason.ATTRIBUTE),
            Site(SCRIPT, 4, 8, "left_arm", Reason.ATTRIBUTE),
        )
        for newline in ("\n", "\r", "\r\n"):
            self.assertEqual(scan(SCRIPT, source.replace("\n", newline)), expected, repr(newline))
        self.assertEqual(scan(SCRIPT, "Robot(left_arm=x, right_arm=y)"), ())

    def test_class_pattern_at_python_nesting_limit(self):
        nested = "[" * 199 + "_" + "]" * 199
        source = f"match v:\n    case R(left_arm={nested}): pass"
        self.assertEqual(scan(SCRIPT, source), (Site(SCRIPT, 2, 11, "left_arm", Reason.ATTRIBUTE),))
        self.assertEqual(scan(SCRIPT, source.replace("left_arm", "other")), ())

    def test_pattern_preserves_keyword_spelling_and_byte_column(self):
        keyword = "\N{FULLWIDTH LATIN SMALL LETTER L}eft_arm"
        source = f"match v:\n    case Ω(α=0, {keyword}  # ignored =\n           = (x)): pass"
        self.assertEqual(scan(SCRIPT, source), (Site(SCRIPT, 2, 18, keyword, Reason.ATTRIBUTE),))

    def test_nested_class_continuation(self):
        source = (
            "match value:\n"
            "    case Wrapper(\n"
            "        pkg\n"
            "            .models\n"
            "        .Robot(left_arm=_)\n"
            "    ): pass"
        )
        self.assertEqual(scan(SCRIPT, source), (Site(SCRIPT, 5, 15, "left_arm", Reason.ATTRIBUTE),))

    def test_invalid_site(self):
        for fields in (
            (" ", 1, 0, "r.left_arm", Reason.ATTRIBUTE),
            (SCRIPT, 0, 0, "r.left_arm", Reason.ATTRIBUTE),
            (SCRIPT, 1, -1, "r.left_arm", Reason.ATTRIBUTE),
            (SCRIPT, 1, 0, " ", Reason.NAME),
            (SCRIPT, 1, 0, "r.left_arm", "attribute"),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Site(*fields)

    def test_repeated_names_use_utf8_byte_offsets(self):
        source = 'emit("é", "joint1", "joint1")'
        self.assertEqual(scan(SCRIPT, source), (
            Site(SCRIPT, 1, 11, '"joint1"', Reason.NAME),
            Site(SCRIPT, 1, 21, '"joint1"', Reason.NAME),
        ))

    def test_each_site_in_source_order(self):
        path = "scripts/test.py"
        source = 'print(self.robot.right_arm, "link_3")\ndel r.left_arm'
        self.assertEqual(
            scan(path, source),
            (
                Site(path, 1, 6, "self.robot.right_arm", Reason.ATTRIBUTE),
                Site(path, 1, 28, '"link_3"', Reason.NAME),
                Site(path, 2, 4, "r.left_arm", Reason.ATTRIBUTE),
            ),
        )

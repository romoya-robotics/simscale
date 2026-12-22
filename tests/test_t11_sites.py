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
    method: Literal["test_scope", "test_fixed_lookups", "test_allowed_lookups"]
    path: str
    source: str
    reviews: tuple[()] | None = None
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
    (PublishedScan("test_scope", "simscale/robot/manipulator.py", 'f"{side}_arm"'), ()),
    (PublishedScan("test_scope", "simscale/sysid/numerics.py", "DAMPING_RETRIES = 6", ()), ()),
    (PublishedScan("test_scope", "simscale/sysid/numerics.py", "def f(): DAMPING_RETRIES = 6", ()),
     (Site("simscale/sysid/numerics.py", 1, 27, "6", Reason.WIDTH),)),
    (PublishedScan("test_fixed_lookups", SCRIPT, "values[6:7]"),
     (Site(SCRIPT, 1, 7, "6", Reason.WIDTH), Site(SCRIPT, 1, 9, "7", Reason.WIDTH))),
    *((PublishedScan("test_fixed_lookups", SCRIPT, source), (Site(SCRIPT, 1, column, expression, reason),))
      for source, column, expression, reason in (
          ("size = 6", 7, "6", Reason.WIDTH),
          ("actions[7]", 8, "7", Reason.WIDTH),
          ("np.r_[1, 2, -3, 4, 5, 0]", 0, "np.r_[1, 2, -3, 4, 5, 0]", Reason.LITERAL),
          ('f"{prefix}/joint" + str(i)', 10, "/joint", Reason.BUILT),
          ('f"{prefix}/link_" + str(i)', 10, "/link_", Reason.BUILT),
          ('"joint" + f"1{suffix}"', 0, '"joint"', Reason.BUILT),
          ('"joint" + ("" + str(i))', 0, '"joint"', Reason.BUILT),
          ('side + "_arm"', 7, '"_arm"', Reason.BUILT),
          ('f"link_{i}"', 2, "link_", Reason.BUILT),
          ('("a" + ("b" + "joint")) + str(i)', 14, '"joint"', Reason.BUILT),
          ('prefix + "joint" + str(i)', 9, '"joint"', Reason.BUILT),
      )),
    *((PublishedScan("test_allowed_lookups", SCRIPT, source), ()) for source in (
        'f"{prefix}/sensor" + str(i)', "f(num_envs=2 if n == 6 else 1)", "f(num_envs=sum(n for n in range(6)))",
        "fn(num_envs=(n := 6))", "f(num_envs=6, figsize=(12, 7))", "v[3:7]", "body_pose_w[:, i, 3:7]",
    )),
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
    def test_one_shot_nodes_in_reverse_order(self):
        path = "simscale/sysid/numerics.py"
        source = 'DAMPING_RETRIES = 6\nf(num_envs=7)\nx[3:7]\n"joint" + key\n[1, 2, 3, 4, 5, 6]'
        nodes = reversed(tuple(ast.walk(ast.parse(source))))
        self.assertEqual(sites(path, source, nodes, tracked=()), (
            Site(path, 4, 0, '"joint"', Reason.BUILT),
            Site(path, 5, 0, "[1, 2, 3, 4, 5, 6]", Reason.LITERAL),
            Site(path, 5, 16, "6", Reason.WIDTH),
        ))

    def test_deep_addition(self):
        path = "scripts/test.py"
        source = "x+" * 1100 + "x"
        self.assertEqual(scan(path, source), ())
        built = '"joint"+' + source
        self.assertEqual(scan(path, built), (Site(path, 1, 0, '"joint"', Reason.BUILT),))

    def test_deep_guard_with_selected_construction_nodes(self):
        source = '(("joint" or fallback) if ' + "not " * 1100 + 'True else x) + key'
        nodes = (node for node in ast.walk(ast.parse(source)) if isinstance(node, (ast.BinOp, ast.Constant)))
        self.assertEqual(sites(SCRIPT, source, nodes, tracked=()), (Site(SCRIPT, 1, 2, '"joint"', Reason.BUILT),))

    def test_skipped_construction_with_reversed_selected_nodes(self):
        source = "f\"{False and ('joint' + key, 'joint1', 6)}{'link_' + key}\"\nlookup('joint' + key, f'link_{i}')"
        nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Call, ast.Constant))
                 or (isinstance(n, (ast.JoinedStr, ast.BinOp)) and n.lineno == 1)]
        self.assertEqual(sites(SCRIPT, source, reversed(nodes), tracked=()), (
            Site(SCRIPT, 1, 29, "'joint1'", Reason.NAME), Site(SCRIPT, 1, 39, "6", Reason.WIDTH),
            Site(SCRIPT, 1, 43, "'link_'", Reason.BUILT),
        ))

    def test_deep_slice_bound(self):
        path = "scripts/test.py"
        source = "x[" + "i*" * 400 + "i:7]"
        self.assertEqual(scan(path, source), (Site(path, 1, 804, "7", Reason.WIDTH),))

    def test_built_names(self):
        path = "scripts/test.py"
        for source, column, fragment in (
            ('f"joint{i}"', 2, "joint"), ('f"{side}_arm/x"', 8, "_arm/x"),
            ('"_arm" + suffix', 0, '"_arm"'), ('side + "_arm_" + name', 7, '"_arm_"'),
            ('prefix + ("/link_" + str(i)) + suffix', 10, '"/link_"'), ('f"link_{i}" + suffix', 2, "link_"),
            ('side + "_arm" + "s"', 7, '"_arm"'), ('side + ("_arm" + "/path")', 8, '"_arm"'),
            ('"joint" + ("s" + str(i))', 0, '"joint"'),
            ('side + "_arm½"', 7, '"_arm½"'),
            ("f\"{side}{'_arm'}\"", 9, "'_arm'"),
            ("f\"{'joint'}{i}\"", 3, "'joint'"), ("f\"{'link_'}{i}\"", 3, "'link_'"),
            ("f\"{f'joint'}{i}\"", 5, "joint"), ("f\"{prefix + 'link_'}{i}\"", 12, "'link_'"),
            ("f\"{'joint' if ok else other}{i}\"", 3, "'joint'"),
            ('(prefix := "link_") + str(i)', 11, '"link_"'),
            ('side + (x if ok else "_arm")', 21, '"_arm"'),
            ("f\"{(s := '_arm')}\"", 9, "'_arm'"),
            ('(prefix or "joint") + str(i)', 11, '"joint"'), ("f\"{prefix or 'link_'}{i}\"", 13, "'link_'"),
            ('side + (enabled and "_arm")', 20, '"_arm"'), ('("" or "joint" or "link_") + key', 7, '"joint"'),
            ('(("joint" if ok else "fixed") or "link_") + key', 2, '"joint"'),
            ('(ok and True and (s := "link_") or other) + key', 23, '"link_"'),
            ('([*xs] or {**d} or f"{x}" or "joint") + key', 29, '"joint"'),
            ("f\"{ok and ('joint' + str(i))}\"", 11, "'joint'"), ("f\"{'joint' + k and x}\"", 3, "'joint'"),
            ("f\"{x if 'joint' + k else y}\"", 8, "'joint'"), ("f\"{lookup('joint' + k)}\"", 10, "'joint'"),
            ("f\"{x:{'joint' + k}}\"", 6, "'joint'"),
            ('f"joint{i=}"', 2, "joint"),
            ('f"link_{i=}"', 2, "link_"),
            ('f"{side}_arm{ label=}"', 8, "_arm"),
            ('f"{side}_arm{label=}"', 8, "_arm"),
            ('f"é/joint{λ = !s}"', 2, "é/joint"),
            (r'f"jo\x69nt{i=}"', 2, r"jo\x69nt"),
            ('f"jo" f"int{i=}"', 2, 'jo" f"int'),
            ('"joint" f"{i=}"', 0, '"joint"'),
            ('f"joint" f"{i=}"', 2, "joint"),
            ('f"joint" f"\\\n{i=}"', 2, "joint"),
            ('f"_arm" rf"\\\n{i=}"', 2, '_arm" rf"\\\n'),
            ('f"joint{lookup(\'#\')=}"', 2, "joint"),
            ('é = f"""joint{i=\\\n}"""', 9, "joint"),
            ('fr"""link_{i=\\\n!r}"""', 5, "link_"),
            ('f"""joint{i= # after\n}"""', 4, "joint"),
            (r"""f"joint{'\x69'=}" """, 2, "joint"),
            ("f\"{'joint'}{i=}\"", 3, "'joint'"),
            ("f\"{f'joint'}{i=}\"", 5, "joint"),
            ("f\"{x and 'link_'}{i=}\"", 9, "'link_'"),
        ):
            with self.subTest(source=source):
                self.assertEqual(scan(path, source), (Site(path, 1, column, fragment, Reason.BUILT),))

    def test_each_name_fragment_and_reason(self):
        path = "scripts/test.py"
        self.assertEqual(scan(path, '((flag and "joint") or "link_") + key'), (
            Site(path, 1, 11, '"joint"', Reason.BUILT), Site(path, 1, 23, '"link_"', Reason.BUILT),
        ))
        self.assertEqual(scan(path, 'v = (f"joint{i}"\n     + f"link_{j}")'), (
            Site(path, 1, 7, "joint", Reason.BUILT), Site(path, 2, 9, "link_", Reason.BUILT),
        ))
        self.assertEqual(scan(path, 'side + "_arm/joint1"\n6'), (
            Site(path, 1, 7, '"_arm/joint1"', Reason.NAME),
            Site(path, 1, 7, '"_arm/joint1"', Reason.BUILT),
            Site(path, 2, 0, "6", Reason.WIDTH),
        ))

    def test_literal_name_before_debug_field(self):
        for path in (SCRIPT, "simscale/robot/manipulator.py"):
            self.assertEqual(scan(path, 'f"{joint1=}left_arm{label=}"'), (Site(path, 1, 11, "left_arm", Reason.NAME),))

    def test_debug_fields_in_format_specs(self):
        for source, expected in (
            ('f"{x:link_{i=}}"', (Site(SCRIPT, 1, 5, "link_", Reason.BUILT),)),
            ('f"{x:{j}joint{i=}}"', (Site(SCRIPT, 1, 8, "joint", Reason.BUILT),)),
            ('f"{x:{\'joint\'}{i=}}"', (Site(SCRIPT, 1, 6, "'joint'", Reason.BUILT),)),
            ('f"{x:{joint1}{i=}}"', ()),
            ('f"{x:{\'joint1\'}{i=}}"', (Site(SCRIPT, 1, 6, "'joint1'", Reason.NAME),)),
        ):
            with self.subTest(source=source):
                try:
                    tree = ast.parse(source, filename=SCRIPT)
                except ValueError as error:
                    self.assertEqual(str(error), "field 'value' is required for Constant")
                    with self.assertRaises(ValueError) as failure:
                        compile(source, SCRIPT, "exec")
                    self.assertEqual(failure.exception.args, error.args)
                else:
                    self.assertEqual(sites(SCRIPT, source, ast.walk(tree), tracked=()), expected)

    def test_multiline_debug_field_source(self):
        for newline in ("\n", "\r\n", "\r"):
            source = 'f"""é{side}\njoint{ i # note\n = }"""'.replace("\n", newline)
            self.assertEqual(scan(SCRIPT, source), (Site(SCRIPT, 1, 12, newline + "joint", Reason.BUILT),))
            source = 'f"""é\n{side}joint{i=}link_{j=:02}"""'.replace("\n", newline)
            self.assertEqual(scan(SCRIPT, source), (
                Site(SCRIPT, 2, 6, "joint", Reason.BUILT), Site(SCRIPT, 2, 15, "link_", Reason.BUILT),
            ))
        source = "f\"joint{f'link_{i # inner\n=}' # outer\n=}\""
        self.assertEqual(scan(SCRIPT, source), (
            Site(SCRIPT, 1, 2, "joint", Reason.BUILT), Site(SCRIPT, 1, 10, "link_", Reason.BUILT),
        ))

    def test_debug_label_omitted_from_selected_nodes(self):
        source = """f"{'joint'}" "" f"{i=}" """
        nodes = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.JoinedStr)
                 or (isinstance(node, ast.Constant) and node.value == "joint")]
        expected = (Site(SCRIPT, 1, 3, "'joint'", Reason.BUILT),)
        self.assertEqual(sites(SCRIPT, source, reversed(nodes), tracked=()), expected)

    def test_allowed_constructions(self):
        for source in (
            'f"{_arm=}"', 'f"{joint1=}"', 'f"{{joint}}{i=}"', r'fr"jo\x69nt{i=}"',
            'f"""jointi #{i #i \n =}"""',
            '"_arm"', 'side + "_arms"', 'f"{side}_arm2"', 'side + "_armé"', 'prefix + "joint"',
            'f"{i}joint"', '"joint" + "s"', '"joint" * n', 'lookup("_arm") + key', 'f"{side}_arm²"',
            "f\"{lookup('_arm')}\"", "f\"{lookup('joint')}{i}\"", "f\"{'link_'}text{i}\"",
            "f\"{lookup(f'joint')}{i}\"", "f\"{prefix + 'joint'}text{i}\"",
            '(x if "_arm" else lookup("joint")) + key', '(s := "_arm")', '"_arm" if ok else x',
            '("joint" and key) + suffix', 'side + ("_arm" and other)', '(False and "link_") + key',
            '((x or "fixed") or "joint") + key', 'side + ((ok and "") and "_arm")', 'prefix or "_arm"',
            '((s := "fixed") or "joint") + key', '(ok and lookup("joint")) + key', '((x if "_arm" else y) or other) + key',
            '(("fixed" if True else "joint") or "link_") + key', '(("joint" or other) if False else "fixed") + key',
            '(f"{prefix}/" or "joint") + key', '(f"fixed" or "joint") + key', '((not True) and "joint") + key',
            '([] and "joint") + key', '((x,) or "joint") + key', '({x} or "joint") + key',
            '({x:y} or "joint") + key', '(("fixed" if True else "") or "joint") + key',
            '(("joint" if False else "") or key) + str(i)', '((-1) or "joint") + key',
            "f\"{False and ('joint' + str(i))}\"", "f\"{('joint' + str(i)) if False else 'safe'}\"",
            'True or lookup("joint" + key)', 'f"link_{i}" if False else x', 'x + (False and ("joint" + key))',
        ):
            self.assertEqual(scan("scripts/test.py", source), (), source)

    def test_path_exceptions_only_apply_to_one_rule(self):
        path = "simscale/robot/manipulator.py"
        self.assertEqual(scan(path, 'side + "_arm"\n"link_5"\n12'), (
            Site(path, 2, 0, '"link_5"', Reason.NAME), Site(path, 3, 0, "12", Reason.WIDTH),
        ))
        for path, name in (
            ("simscale/envs/mimic/yam_mimic_env.py", "PHYSX_BASE_DOF"),
            ("simscale/sysid/numerics.py", "DAMPING_RETRIES"),
        ):
            self.assertFalse(scan(path, f"{name}: int = 6"))
            self.assertEqual(scan(path, f"{name} += 6"), ())
            walrus = f"({name} := 6)"
            self.assertEqual(scan(path, walrus), ())
            for target, source in (
                (path, f"def f(): {walrus}"), (path, f"def f(): {name} += 6"),
                (path, f"class C: {walrus}"), (path, f"class C: {name} = 6"),
                (path, f"lambda: {walrus}"), (path, f"({name} := (lambda: ({walrus}, 2)[1])())"),
                (path, f"({name} := (lambda x=7: 6)())"),
                (path, f"obj.{name} = 6"), (path, f"other = {name} = 6"),
                (SCRIPT, walrus), (SCRIPT, f"{name} = 6"),
            ):
                self.assertEqual(scan(target, source), (Site(target, 1, source.index("6"), "6", Reason.WIDTH),), source)
            with self.subTest(path=path):
                source = f"{name}: Literal[6] = 6"
                self.assertEqual(scan(path, source), ())
                self.assertEqual(scan(SCRIPT, source), (
                    Site(SCRIPT, 1, source.index("6"), "6", Reason.WIDTH),
                    Site(SCRIPT, 1, source.rindex("6"), "6", Reason.WIDTH),
                ))

    def test_module_width_exceptions_in_compound_statements(self):
        path = "simscale/sysid/numerics.py"
        for source in (
            "if enabled:\n    DAMPING_RETRIES = 6",
            "DAMPING_RETRIES = (lambda: 6)()",
            "DAMPING_RETRIES = (lambda: (tmp := 6))()",
            "for x in xs:\n    with lock:\n        DAMPING_RETRIES: int = 6",
            "try: fit()\nexcept ValueError: DAMPING_RETRIES = 6\nfinally: DAMPING_RETRIES = 7",
            "match mode:\n    case 'slow': DAMPING_RETRIES = 12",
            "@decorate((DAMPING_RETRIES := 6))\ndef f(x=(DAMPING_RETRIES := 7)): pass",
            "async def f(x: (DAMPING_RETRIES := 7)) -> (DAMPING_RETRIES := 12): pass",
            "class C(int if (DAMPING_RETRIES := 6) else str): pass",
            "other = lambda x=(DAMPING_RETRIES := 6): x",
            "[(DAMPING_RETRIES := 6) for x in xs]",
        ):
            with self.subTest(source=source):
                self.assertEqual(scan(path, source), ())
        for scope in ("def f():", "async def f():", "class C:"):
            source = f"if enabled:\n    {scope}\n        DAMPING_RETRIES = 6"
            self.assertEqual(scan(path, source), (Site(path, 3, 26, "6", Reason.WIDTH),), scope)

    def test_widths_and_displays(self):
        path = "scripts/test.py"
        for width in (6, 7, 12, 13, 14):
            with self.subTest(width=width):
                self.assertEqual(scan(path, str(width)), (Site(path, 1, 0, str(width), Reason.WIDTH),))
                numbers = ", ".join(["-1.2", "+2", "3j", "-1+2j", "2.5-3j"] + ["0"] * (width - 5))
                for expr in (f"[{numbers}]", f"({numbers})", numbers):
                    self.assertEqual(scan(path, expr), (Site(path, 1, 0, expr, Reason.LITERAL),))
        for source in (
            "6.0", "7j", "15", "5", "8", "[0, 0, 0, 0, 0]", "(0, 0, 0, 0, 0, 0, 0, 0)",
            "[0, 0, 0, 0, 0, True]", "[0, 0, 0, 0, 0, n]", "v[0, 0, 0, 0, 0, :]",
            "[0, 0, 0, 0, 0, 1+2]", "[0, 0, 0, 0, 0, 1j+2j]", "[0, 0, 0, 0, 0, True-2j]",
        ):
            self.assertFalse(scan(path, source), source)

    def test_width_exemptions(self):
        path = "scripts/test.py"
        for keyword in ("num_envs", "figsize", "eef_subtask_constraint_tuple"):
            source = f"f({keyword}=g(14), other=7)"
            self.assertEqual(scan(path, source), (Site(path, 1, len(source) - 2, "7", Reason.WIDTH),))
        for source, columns in (
            ("v[2:7]", (4,)), ("v[3.0:7]", (6,)), ("v[3:7:1]", (4,)),
            ("v[3:7, 7]", (7,)), ("v[3:7:7]", (4, 6)),
        ):
            with self.subTest(source=source):
                self.assertEqual(scan(path, source), tuple(Site(path, 1, i, "7", Reason.WIDTH) for i in columns))

    def test_numeric_tuple_indices_report_the_subscript_once(self):
        inner = "x[6, 1, 2, 3, 4, 5]"
        self.assertEqual(scan(SCRIPT, f"y[{inner}][i]"), (
            Site(SCRIPT, 1, 2, inner, Reason.LITERAL), Site(SCRIPT, 1, 4, "6", Reason.WIDTH),
        ))
        chain = inner + "[(0, 1, 2, 3, 4, 5)]"
        self.assertCountEqual(scan(SCRIPT, chain), (
            Site(SCRIPT, 1, 0, inner, Reason.LITERAL), Site(SCRIPT, 1, 0, chain, Reason.LITERAL),
            Site(SCRIPT, 1, 2, "6", Reason.WIDTH),
        ))
        display = "[1, 2, 3, 4, 5, 0]"
        self.assertEqual(scan(SCRIPT, f"x[{display}]"), (Site(SCRIPT, 1, 2, display, Reason.LITERAL),))

    def test_display_and_integer_reports_are_independent(self):
        path = "scripts/test.py"
        display = "[6, 1, 2, 3, 4, 5]"
        self.assertEqual(scan(path, display), (
            Site(path, 1, 0, display, Reason.LITERAL), Site(path, 1, 1, "6", Reason.WIDTH),
        ))
        self.assertEqual(scan(path, f"f(figsize={display})"), (Site(path, 1, 10, display, Reason.LITERAL),))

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

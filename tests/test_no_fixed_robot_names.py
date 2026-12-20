import ast
import hashlib
import importlib.util
import itertools
import os
import re
import subprocess
import unittest
from collections import ChainMap, Counter
from dataclasses import dataclass, replace
from functools import partial
from graphlib import CycleError, TopologicalSorter
from pathlib import Path, PurePosixPath
from types import MappingProxyType

PENDING = frozenset(f"simscale/{name}" for name in """
domain_randomization/events.py envs/mimic/hang_mug_on_tree_mimic_env.py envs/mimic/hang_mug_on_tree_mimic_env_cfg.py envs/mimic/yam_mimic_env.py
envs/mimic/put_charger_in_drawer_mimic_env.py envs/mimic/put_charger_in_drawer_mimic_env_cfg.py envs/mimic/put_pot_on_cooktop_mimic_env.py
envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py envs/tasks/hang_mug_on_tree_manager_cfg.py envs/tasks/put_charger_in_drawer_manager.py robot/spec.py
envs/tasks/put_charger_in_drawer_manager_cfg.py envs/tasks/yam_bimanual_env.py envs/tasks/yam_bimanual_env_cfg.py envs/yam_bimanual_scene.py
evaluation/overlays.py evaluation/programs/scripted_policy.py evaluation/yam_policy_wrapper.py robot/bimanual_robot.py robot/robot.py
sysid/isaaclab.py sysid/numerics.py sysid/task_settings.py teleoperation/portal_server.py teleoperation/teleop_server.py utils/grasp.py
utils/mimic_patches.py utils/perception.py utils/physics_events.py utils/recorders.py utils/replay.py
""".split()) | {"scripts/fit_sim_gains_isaaclab.py", "scripts/launch_follower.py", "scripts/replay_data.py"}
MIMIC, NUMERICS, SETTINGS = "simscale/envs/mimic/yam_mimic_env.py", "simscale/sysid/numerics.py", "simscale/sysid/task_settings.py"
WRAPPER, WORKER = "simscale/evaluation/yam_policy_wrapper.py", "simscale/evaluation/worker.py"
NOT_WIDTHS = ((MIMIC, "PHYSX_BASE_DOF"), (NUMERICS, "DAMPING_RETRIES"))
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
WIDTHS = frozenset((6, 7, 12, 13, 14))

@dataclass(frozen=True)
class Review:
    path: str
    function: str
    expression: str
    reason: str

    def __post_init__(self):
        if not all(s.strip() for s in (self.path, self.function, self.expression, self.reason)):
            raise ValueError(f"Empty review field in {self!r}")

REVIEWS = (
    Review(WORKER, "main", "_factory(args.policy)", "policy entry point until 001.26"),
    Review(WORKER, "_factory", "importlib.import_module(module_name)", "policy until 001.26"),
    Review(WRAPPER, "create_policy", "importlib.import_module(module_name)", "model until 001.26"),
    Review(SETTINGS, "resolve_task_settings", "importlib.import_module(f'simscale.envs.tasks.{stem}_manager_cfg')",
           "stem comes from the three fixed task names"),
    Review("simscale/utils/jparse_ik.py", "jparse_pseudo_inverse", "gains[:3]", "Cartesian position gains"),
    Review("simscale/utils/jparse_ik.py", "jparse_pseudo_inverse", "gains[3:]", "Cartesian orientation gains"),
    Review("simscale/utils/replay.py", "__init__", "joints[1:]", "joint observations after the first time step"),
    Review(NUMERICS, "prepare_recording", "arrays['q'][0]", "initial position sample"),
    Review(NUMERICS, "prepare_recording", "arrays['qd'][0]", "initial velocity sample"),
    Review("simscale/sysid/isaaclab.py", "__call__", "gains[:1]", "first batch row"),
    Review(WRAPPER, "__init__", "offsets[-1]", "last time offset"),
    Review(WRAPPER, "__init__", "offsets[1:]", "remaining time offsets"),
    Review(WRAPPER, "__init__", "state_history_offsets[0]", "oldest time offset"),
    Review(MIMIC, "_compute_ik", "joint_pos_des[0]", "only environment row"),
    Review(MIMIC, "target_eef_pose_to_action", "left_gripper.flatten()[:1]", "one left gripper scalar"),
    Review(MIMIC, "target_eef_pose_to_action", "right_gripper.flatten()[:1]", "one right gripper scalar"),
    Review(MIMIC, "target_eef_pose_to_action_batch",
           "torch.as_tensor(r.gripper_action_dict.get(name, 0.0), device=self.device, dtype=actions.dtype).reshape(-1)[0]",
           "one requested gripper scalar"),
)

def shared(path, tracked):
    robot = re.match(r"simscale/robot/([^/]+)/", path)
    return (path.startswith(("scripts/", "simscale/")) and path.endswith(".py")
            and path != "scripts/run_yam_hardware.py" and not re.fullmatch(r"scripts/checks/check_yam_[^/]*\.py", path)
            and not (robot and f"simscale/configs/robot/{robot[1]}.yaml" in tracked))

def words(pattern):
    return re.compile(r"(?<![^\W_])(?:" + pattern + r")(?![^\W_])")

NAMES = words(r"joint[1-6]|rootJoint_arm|link_[1-6]|camera_(?:mount|frame|d405)|(?:left|right)_(?:arm|finger)"
              r"|LeftArm|RightArm|joint\[1-6\]")
CONFIG = words("cfg|config")
BODY_LOOKUP = words("body(?!_(?:cfg|config))|bodies|link_names")
BODIES = words("body_(?:pos|quat|pose|lin_vel|ang_vel|vel|state)")
COLUMNS = words("joint_(?:pos|vel|acc|effort)|arm_joint|actions?|processed_actions|state_history|q|qs|q_des|qd|gains|kp|kd")
LOADERS = frozenset(("import_module __import__ run_module _run_module_as_main run_path spec_from_file_location exec_module load_module "
                     "SourceFileLoader SourcelessFileLoader spec_from_loader exec eval resolve_name _factory create_policy").split())

def number(node, types):
    node = node.operand if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) else node
    return isinstance(node, ast.Constant) and type(node.value) in types

def resolved_key(key, aliases):
    values = {literal_text(v.literal) for v in aliases.get(key.id, ())} if isinstance(key, ast.Name) else set()
    return ast.Constant(values.pop()) if len(values) == 1 and None not in values else key

def string_key(key):
    return isinstance(key, ast.JoinedStr) or literal_text(key) is not None

@dataclass(frozen=True)
class Origin:
    text: str
    indices: tuple[ast.expr, ...] = ()
    fields: tuple[frozenset["Origin"], ...] = ()
    row: tuple[frozenset["Origin"], ...] = ()
    mapping: ast.Dict | ast.Call | None = None
    entries: tuple[tuple[str, frozenset["Origin"]], ...] = ()
    elements: frozenset["Origin"] = frozenset()
    definition: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    iterator: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    outer_tuple: ast.Tuple | None = None
    symbols: frozenset[str] | None = None
    literal: ast.Constant | None = None

    def __post_init__(self):
        if sum(map(bool, (self.fields, self.row, self.mapping or self.entries, self.elements, self.definition, self.iterator))) > 1:
            raise ValueError(f"Invalid origin {self!r}")

    def bound_to(self, name):
        if self.mapping is None:
            return self
        literal = self.entries and all(s.literal is not None for _, values in self.entries for s in values)
        named = CONFIG.search(name) or BODY_LOOKUP.search(name) and not (name == "body" and literal)
        return Origin(name if named else self.text, entries=self.entries) if named or self.text != "{}" else self

def texts(aliases, name):
    return (origin.text for origin in aliases.get(name, ()))

def configuration(node, aliases):
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        if getattr(node, "attr", None) in ("bodies", "body_ids", "body_indices", "body_names", "link_names"):
            return False
        if CONFIG.search(getattr(node, "attr", "")):
            return True
        node = node.func if isinstance(node, ast.Call) else node.value
    name = getattr(node, "id", "")
    sources = tuple(texts(aliases, name))
    if any(re.search(r"\.(?:scene|bodies|body_ids|body_indices|body_names|link_names)\b", s) for s in sources):
        return False
    return CONFIG.search(name) or sources and all(CONFIG.search(re.split(r"[(\[]", s, 1)[0]) for s in sources)

def index_items(key, *, keep_slices=False):
    items = tuple(key.elts) if isinstance(key, ast.Tuple) else (key,)
    return items if keep_slices or any(ast.unparse(i) not in (":", "...") for i in items) else ()

def split_index(node, *, keep_last=False):
    items = []
    while isinstance(node, ast.Subscript) and not string_key(node.slice):
        items[:0] = index_items(node.slice, keep_slices=keep_last and not items)
        node = node.value
    return node, tuple(items)

def choices(node):
    if isinstance(node, ast.IfExp):
        return node.body, node.orelse
    for i, value in enumerate(node.values):
        if isinstance(value, ast.Constant) and bool(value.value) == isinstance(node.op, ast.Or):
            return node.values[:i + 1]
    return node.values

def literal_entries(mapping):
    return {key: v for k, v in zip(mapping.keys, mapping.values) if (key := literal_text(k)) is not None}

def project(sources, key, aliases=None):
    if aliases and isinstance(key, ast.Name) and (keys := {s.literal for s in aliases.get(key.id, ()) if string_key(s.literal)}):
        return frozenset().union(*(project(sources, k) or () for k in keys)) or None
    if sources and string_key(key):
        value = literal_text(key)
        if any(k == value for s in sources for k, _ in s.entries):
            return frozenset(replace(o, text=f"{s.text}.{o.text}", mapping=None) if CONFIG.search(s.text) and not CONFIG.search(o.text) else o
                             for s in sources for o in dict(s.entries).get(value, (s,)))
        return None
    if not sources or not any(s.fields or s.elements for s in sources):
        return None
    keys = index_items(key)
    result = frozenset(v for s in sources if s.elements or BODIES.search(s.text) or COLUMNS.search(s.text)
                       for v in s.elements or (Origin(s.text, s.indices + keys, outer_tuple=key if isinstance(key, ast.Tuple) else None),))
    if number(key, (int,)):
        i = ast.literal_eval(key)
        return result.union(*(s.fields[i] for s in sources if -len(s.fields) <= i < len(s.fields)))
    return result.union(*(field for s in sources for field in s.fields))

def irrefutable(pattern):
    return (isinstance(pattern, ast.MatchAs) and (pattern.pattern is None or irrefutable(pattern.pattern)) or
            isinstance(pattern, ast.MatchOr) and any(map(irrefutable, pattern.patterns)))

def sequence_index(item, aliases, resolve):
    return isinstance(item, (ast.List, ast.Tuple, ast.ListComp)) or isinstance(item, (ast.Name, ast.Call)) and any(
        s.fields or s.elements for s in resolve(item, aliases))

def selected_limit(indices, aliases, resolve):
    return (len(indices) >= 3 or any(getattr(i, "value", None) is Ellipsis for i in indices[:-1])) and not (
        getattr(indices[-1], "value", None) is Ellipsis or isinstance(indices[-1], ast.Slice) or sequence_index(indices[-1], aliases, resolve))

def fixed_index_rank(node, aliases, resolve):
    if isinstance(inner := node.value, ast.Subscript) and not string_key(node.slice):
        origins = resolve(inner, aliases)
        if any("limits" in s.text and s.indices and (selected_limit(s.indices, aliases, resolve) or sequence_index(s.indices[-1], aliases, resolve)) for s in origins):
            keys = index_items(node.slice)
            return max(fixed_index_rank(inner, aliases, resolve), *(index_rank("", s, keys, aliases, resolve) for s in origins))
    base, items = split_index(node, keep_last=True)
    root = ast.unparse(base)
    names = (n.id for n in ast.walk(base) if isinstance(n, ast.Name) and n.id != root)
    lookup = " ".join([*(s for name in names for s in texts(aliases, name) if not re.search(r"\.shape(?:\[|$)", s)), root])
    ranks = []
    sources = aliases.get(root)
    if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name):
        sources = project(aliases.get(base.value.id), base.slice)
    if isinstance(base, ast.Call):
        sources = resolve(base, aliases)
        if isinstance(base.func, ast.Attribute) and base.func.attr == "get" and base.args and string_key(base.args[0]):
            lookup = f"{ast.unparse(base.func.value)}[{ast.unparse(base.args[0])}]"
    for source in sources or (Origin(""),):
        fields = project((source,), items[0]) if items and not (BODIES.search(root) or COLUMNS.search(root)) else None
        for origin in (source,) if fields is None else fields:
            ranks.append(index_rank(lookup, origin, items if fields is None else items[1:], aliases, resolve))
    if not any(ranks) and isinstance(inner := node.value, ast.Subscript):
        sliced = any(isinstance(i, ast.Slice) or isinstance(i, ast.Constant) and i.value in (None, Ellipsis) for i in items)
        while isinstance(inner, ast.Subscript):
            if isinstance(inner.slice, ast.Tuple):
                if sliced or any(sequence_index(i, aliases, resolve) for i in inner.slice.elts[:-1]):
                    return fixed_index_rank(inner, aliases, resolve)
            elif sliced and isinstance(inner.value, ast.Subscript) and not string_key(inner.value.slice):
                return fixed_index_rank(inner, aliases, resolve)
            inner = inner.value
    return max(ranks, default=0)

def index_rank(lookup, source, items, aliases, resolve):
    text = f"{lookup} {source.text}"
    body, column = BODIES.search(text), COLUMNS.search(text)
    if not items or not (body or column) or lookup.endswith(".shape") or source.text.endswith(".shape"):
        return 0
    idx = source.indices
    vector = text if COLUMNS.search(lookup) or not source.text else source.text
    limits = "limits" in vector and not selected_limit(idx, aliases, resolve)
    while column and not limits and len(items) > 2 and isinstance(items[-1], ast.Constant) and items[-1].value in (None, Ellipsis):
        items = items[:-1]
    known_vector = BODIES.search(source.text) or COLUMNS.search(source.text)
    selector = limits and ("limits" in source.text or not known_vector)
    selected = list(items[0 if idx else 1:-1]) if body or limits else []
    limit_pair = "limits" in source.text and len(idx) == 2 and not any(isinstance(i, ast.Slice) for i in idx)
    if selector and len(items) == 2 and idx and sequence_index(idx[-1], aliases, resolve) and ast.unparse(items[0]) != "..." and all(ast.unparse(i) in (":", "...") for i in idx[:-1]):
        selected.append(items[-1])
    if limits and len(items) == 1 and limit_pair:
        selected.append(idx[1])
    pose = not column and ast.unparse(items[-1]) in (":3", "0:3", "3:", "3:7")
    if not pose and not (selector and (len(items) > 1 or limit_pair)):
        selected.append(items[-1])
    for index in selected if body else ():
        if configuration(index, aliases):
            continue
        if (isinstance(index, ast.Subscript) and root_body(index.slice, aliases) or
                isinstance(index, ast.Call) and getattr(index.func, "attr", None) == "get" and index.args and root_body(index.args[0], aliases) or
                isinstance(index, ast.Name) and any(s.endswith("['arm']") for s in texts(aliases, index.id))):
            return len(items)
    bounds = (b for i in selected for b in ((i.lower, i.upper) if isinstance(i, ast.Slice) else (i,)))
    return len(items) if any(number(bound, (int,)) for bound in bounds) else 0

def built_name(node):
    def parts_of(n):
        if isinstance(n, ast.JoinedStr):
            return [n, *n.values]
        return [n, *parts_of(n.left), *parts_of(n.right)] if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) else [n]
    parts = parts_of(node)
    return any(isinstance(part, ast.Constant) and isinstance(part.value, str)
               and (re.match(r"_arm(?![^\W_])", part.value)
                    or part.value.endswith(("joint", "link_")) and i + 1 < len(parts)
                    and not isinstance(parts[i + 1], ast.Constant)) for i, part in enumerate(parts))

def check_inputs(path, tree):
    for node in ast.walk(tree):
        match node:
            case (ast.Raise(exc=ast.Call(args=[message])) |
                  ast.Call(func=ast.Attribute(value=ast.Name(id="parser"), attr="error"), args=[message])):
                for part in message.values if isinstance(message, ast.JoinedStr) else (message,):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        part.value = ""
    names, expected = {
        SETTINGS: ("TASKS|stem", "3f27157cc0e8c1e4"),
        WORKER: (r"args(?!\.(?!policy\b))|_factory|specification|module_name", "aee4543fa16f4d85"),
        WRAPPER: ("config|specification|module_name|offsets|state_history_offsets", "8f49d9e2075f7619"),
        NUMERICS: ("record|arrays|value", "74beaf7bb90a47ca"),
        MIMIC: (r"joint_pos_des|(?<!\.)joint_pos|gripper_action_dict", "58f2f740a7f539a4"),
        "simscale/utils/jparse_ik.py": ("gains|compute_ik_jparse", "183095b963417cff"),
        "simscale/utils/replay.py": ("joints|obs", "219b64ab197450fd"),
        "simscale/sysid/isaaclab.py": ("gains", "64f278e754e505f6"),
    }[path]
    pattern = re.compile(r"\b(?:" + names + r")\b")
    kinds = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.arg, ast.alias, ast.Call, ast.Compare, ast.FunctionDef)
    lines = [text for n in ast.walk(tree) if isinstance(n, kinds) and pattern.search(text := ast.unparse(n))]
    actual = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    if actual != expected:
        raise AssertionError(f"{path}: review the inputs matching {names} ({actual})")

ARRAY_METHODS = frozenset("clone detach copy deepcopy contiguous squeeze reshape astype view tolist cpu numpy float to".split())
LOADER_MODULES = frozenset({"importlib", "importlib.util", "importlib.machinery", "runpy", "builtins", "pkgutil", "__builtins__", "__main__"})

def module_name(path):
    return path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")

TASK_TABLE = f"{module_name(SETTINGS)}.TASKS"
MUTATORS = ("update", "clear", "pop", "popitem", "setdefault", "__setitem__", "__delitem__", "__ior__")
TASK_WRITES = frozenset(f"{TASK_TABLE}.{method}" for method in MUTATORS)
DICT_WRITES = frozenset(f"builtins.dict.{method}" for method in MUTATORS)
FUNCTIONS = MappingProxyType({(p, n): frozenset({n}) for p, n in ((WORKER, "_factory"), (WRAPPER, "create_policy"))})
SEQUENCES = frozenset({"builtins.list", "builtins.tuple", "builtins.reversed", "builtins.iter"})
ARRAY_INPUTS = frozenset({"numpy.asarray", "torch.asarray", "numpy.array", "torch.tensor", "torch.as_tensor"})
EXPORTS = MappingProxyType({key: frozenset({key}) for key in (
    TASK_TABLE, *TASK_WRITES, *DICT_WRITES, "builtins.dict", *SEQUENCES, *ARRAY_INPUTS, "contextlib.suppress", "copy.deepcopy")})

def call_argument(call, position, *names):
    if position < len(call.args):
        return call.args[position]
    keywords = {kw.arg: kw.value for kw in call.keywords}
    if isinstance(unpacked := keywords.get(None), ast.Dict) and all(literal_text(k) is not None for k in unpacked.keys):
        keywords.update(literal_entries(unpacked))
    return next((keywords[name] for name in names if name in keywords), None)

def import_name(item):
    return item.asname or item.name.split(".")[0]

def sibling_package(path, name, modules):
    parent = path.rpartition("/")[0].replace("/", ".")
    return parent if path.startswith("scripts/") and f"{parent}.{name}" in modules else ""

def import_paths(path, node, item, modules):
    base = getattr(node, "module", None) or ""
    if isinstance(node, ast.ImportFrom) and node.level:
        base = ".".join([*path.split("/")[:-node.level], base]).rstrip(".")
    elif parent := sibling_package(path, base or item.name, modules):
        base = f"{parent}.{base}".rstrip(".")
    bound = import_name(item) if isinstance(node, ast.Import) and not item.asname else item.name
    return base, f"{base}.{item.name}".lstrip("."), f"{base}.{bound}".lstrip(".")

def imported_modules(node, callee, path, importable):
    name = literal_text(call_argument(node, 0, "name"))
    root = name.partition(".")[0] if name else None
    level = call_argument(node, 4, "level") if "__import__" in callee else None
    if level and getattr(level, "value", None) != 0:
        env = call_argument(node, 1, "globals")
        scope = {literal_text(k): literal_text(v) for k, v in zip(env.keys, env.values)} if isinstance(env, ast.Dict) else {}
        package, depth = scope.get("__package__"), getattr(level, "value", None)
        if not package or name is None or type(depth) is not int or not 0 < depth <= package.count(".") + 1:
            raise AssertionError(f"{path}:{node.lineno} unreviewed relative import {ast.unparse(node)}")
        prefix = package.rsplit(".", depth - 1)[0]
        name, root = (f"{prefix}.{name}", f"{prefix}.{root}") if name else (prefix, prefix)
    elif name and name.startswith(".") and "import_module" in callee:
        package = literal_text(call_argument(node, 1, "package"))
        if package:
            try:
                name = importlib.util.resolve_name(name, package)
            except ImportError as exc:
                raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}") from exc
    elif name and (parent := sibling_package(path, name, importable)):
        name, root = f"{parent}.{name}", f"{parent}.{root}"
    if name not in importable:
        return set()
    if "__import__" in callee:
        members = call_argument(node, 3, "fromlist")
        if isinstance(members, (ast.List, ast.Tuple, ast.Dict)):
            members = members.keys if isinstance(members, ast.Dict) else members.elts
        if not members or isinstance(members, ast.Constant) and not members.value:
            return {root, name} if "import_module" in callee else {root}
    return {name}

def yam_target(name, packages):
    name = str(PurePosixPath(os.fsdecode(name).replace("\\", "/")))
    if "/scripts/checks/" in "/" + name:
        name = name.rsplit("scripts/checks/", 1)[1]
        return ("/" not in name and name.startswith("check_yam_")) or (".." in name.split("/") and "check_yam_" in name)
    name = name.rsplit("/", 1)[-1]
    if name.startswith("scripts.checks."):
        return name.startswith("scripts.checks.check_yam_") and name.split(".")[2] not in packages
    return any(part.startswith("check_yam_") for part in name.split("."))

def join(target, other):
    if isinstance(other, ChainMap):
        left, right = target.maps[0], other.maps[0]
        for key in left.keys() | right.keys():
            left[key] = left.get(key, frozenset({None})) | right.get(key, frozenset({None}))
        return
    for name, origins in other.items():
        target[name] = origins.union(target.get(name, ()))

def module_parents(names):
    return {name[:i] for name in names for i, char in enumerate(name) if char == "."}

def suppresses(node, symbols):
    return any("contextlib.suppress" in symbols(item.context_expr) for item in node.items)

@dataclass(frozen=True)
class ClassInfo:
    bases: tuple[frozenset[str], ...]
    overrides: frozenset[str]
    members: frozenset[str]

def wildcard(base, exports, public):
    declared, required = public.get(base, (False, frozenset()))
    if declared and required is not None:
        return {name: (f"{base}.{name}", False) for name in required}
    names = {key.rpartition(".")[2] for key in exports if key.rpartition(".")[0] == base}
    return {n: (f"{base}.{n}", not required or n not in required) for n in names.union(required or ()) if declared or not n.startswith("_")}

def scan_sources(sources, paths=None):
    trees = {path: ast.parse(source, path) for path, source in sorted(sources.items())}
    public = {}
    for path, tree in trees.items():
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "__all__"]
        if uses:
            public[module_name(path)] = True, None
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign) and stmt.targets == uses and len(uses) == 1 and isinstance(stmt.value, (ast.Tuple, ast.List)):
                    members = frozenset(map(literal_text, stmt.value.elts))
                    public[module_name(path)] = True, members if None not in members else None
            continue
        required = {n.name for n in tree.body if isinstance(n, SCOPES)}
        required.update(import_name(a) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names)
        required.update(t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name))
        required.difference_update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del))
        public[module_name(path)] = False, frozenset(required)
    modules = LOADER_MODULES | {module_name(path) for path in trees}
    modules |= module_parents(modules)
    exports, bindings, classes = {k: set(v) for k, v in EXPORTS.items()}, set(), {}
    importers = {"importlib.import_module": {"import_module"}, "builtins.__import__": {"__import__"}}

    def export(destination, origins):
        if not origins or destination.rpartition(".")[0] in classes:
            exports.setdefault(destination, set())
        bindings.update((destination, source, source.rpartition(".")[2]) for source in origins)

    def collect(path, statements, imports):
        module = module_name(path)

        def symbols(value):
            match value:
                case ast.Name(id=name):
                    default = f"builtins.{name}" if name in ("__import__", "object") else f"{module}.{name}"
                    values = imports.get(name, frozenset({default}))
                    return (values - {None}) | imports.parents.get(name, frozenset({default})) if None in values else values
                case ast.BoolOp() | ast.IfExp():
                    return frozenset().union(*(symbols(v) for v in choices(value)))
                case ast.Call(func=ast.Name(id="getattr"), args=[obj, key, *_]) if (attr := literal_text(key)):
                    return symbols(ast.Attribute(obj, attr, ast.Load()))
                case ast.Attribute(value=obj, attr=key):
                    return frozenset(f"{m}.{key}" for s in symbols(obj) for m in {s} | (exports.get(s, set()) & modules))
                case ast.Call(func=fn):
                    names = {name for loader in symbols(fn) for name in importers.get(loader, exports.get(loader, ()))}
                    if "contextlib.suppress" in names:
                        return frozenset({"contextlib.suppress"})
                    if names := names & {"import_module", "__import__"}:
                        return frozenset(imported_modules(value, names, path, modules))
            return frozenset()

        def assignments(target, value):
            if isinstance(target, ast.Name):
                yield target.id, symbols(value)
            elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
                for item, source in zip(target.elts, value.elts):
                    yield from assignments(item, source)

        for node in statements:
            if isinstance(node, ast.With) and suppresses(node, symbols):
                outcomes = imports.copy()
                for statement in node.body:
                    collect(path, [statement], imports)
                    join(outcomes, imports)
                join(imports, outcomes)
                continue
            if isinstance(node, ast.Match):
                before, cases = imports.copy(), iter(node.cases)
                if any(not case.guard and irrefutable(case.pattern) for case in node.cases):
                    collect(path, next(cases).body, imports)
                for case in cases:
                    branch = before.copy()
                    collect(path, case.body, branch)
                    join(imports, branch)
            if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.TryStar, ast.With)):
                before = imports.copy()
                collect(path, node.body, imports)
                if isinstance(node, ast.If):
                    collect(path, node.orelse, before)
                    join(imports, before)
                elif isinstance(node, (ast.For, ast.While)):
                    join(imports, before)
                    skipped = imports.copy() if node.orelse and any(isinstance(n, ast.Break) for n in ast.walk(node)) else None
                    collect(path, node.orelse, imports)
                    if skipped is not None:
                        join(imports, skipped)
                elif isinstance(node, (ast.Try, ast.TryStar)):
                    collect(path, node.orelse, imports)
                    for handler in node.handlers:
                        branch = before.copy()
                        collect(path, handler.body, branch)
                        join(imports, branch)
                    collect(path, node.finalbody, imports)
            if isinstance(node, ast.ClassDef):
                members = ChainMap({}, imports)
                collect(path, node.body, members)
                qualified = f"{module}.{node.name}@{node.lineno}"
                overrides = frozenset(key for key, values in members.maps[0].items() if None not in values)
                classes[qualified] = ClassInfo(tuple(map(symbols, node.bases)), overrides, frozenset(members.maps[0]))
                imports[node.name] = frozenset({qualified})
                for key, origins in members.maps[0].items():
                    export(f"{qualified}.{key}", origins - {None})
            elif isinstance(node, SCOPES):
                imports[node.name] = FUNCTIONS.get((path, node.name), frozenset())
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        imports.pop(target.id, None)
                    elif isinstance(target, ast.Attribute):
                        for cls in classes.keys() & symbols(target.value):
                            classes[cls] = replace(classes[cls], overrides=classes[cls].overrides - {target.attr})
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for item in node.names:
                    _, _, bound = import_paths(path, node, item, modules)
                    if item.name == "*":
                        for name, (key, optional) in wildcard(bound[:-2], exports, public).items():
                            prior = imports.get(name, frozenset()) if optional else frozenset()
                            imports[name] = prior | {key}
                    else:
                        imports[import_name(item)] = frozenset({bound})
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                imports.update({key: values for target in targets for key, values in assignments(target, node.value)})

    size = -1
    while (total := sum(map(len, exports.values()))) > size:
        size = total
        for path, tree in trees.items():
            imports = {}
            collect(path, tree.body, imports)
            for alias, origins in imports.items():
                export(f"{module_name(path)}.{alias}", origins)
        available = modules | classes.keys()
        for destination, source, name in bindings:
            symbols = exports.get(source, {name} & LOADERS) | ({source} & available)
            for owner in exports.get(source.rpartition(".")[0], ()):
                symbols.update(exports.get(f"{owner}.{name}", ()))
            if symbols:
                exports.setdefault(destination, set()).update(symbols)
        if sum(map(len, exports.values())) > size:
            continue
        hierarchy = {}
        parents = {cls: [classes.keys() & names.union(*(exports.get(b, ()) for b in names)) for names in info.bases]
                   for cls, info in classes.items()}
        try:
            for cls in TopologicalSorter({c: set().union(*groups) for c, groups in parents.items()}).static_order():
                info = classes[cls]
                overrides = info.overrides
                order = [base for group in parents[cls] for base in group]
                known = all(b == {"builtins.object"} or len(b) == len(g) == 1 and g <= hierarchy.keys()
                            for b, g in zip(info.bases, parents[cls]))
                if known:
                    hierarchy[cls] = type(cls, tuple(hierarchy[parent] for parent in order), {})
                    order = [p.__name__ for p in hierarchy[cls].__mro__[1:-1]]
                for base in order:
                    inherited = classes[base].members if known else {key.rpartition(".")[2] for key in exports if key.rpartition(".")[0] == base}
                    for member in inherited - overrides:
                        exports.setdefault(f"{cls}.{member}", set()).update(exports.get(f"{base}.{member}", ()))
                    if known:
                        overrides |= classes[base].overrides
        except (CycleError, TypeError) as exc:
            raise AssertionError(f"review class hierarchy: {exc}") from exc
    packages = {p.split("/")[2] for p in trees if p.startswith("scripts/checks/") and p.count("/") > 2}
    packages = {name for name in packages if f"scripts/checks/{name}.py" not in trees}
    return {p: sites for p in sorted(trees if paths is None else paths) if (sites := scan(p, trees[p], exports=exports, packages=packages, public=public))}

def loader_symbols(path, tree, exports, check_packages, may_miss, resolve, public):
    known = LOADERS | LOADER_MODULES | {"attrgetter", "vars", "getattr", "copy", "deepcopy", "clone", "unbind"}
    names, assignments, imported = {name: {name} for name in known} | {"np": {"numpy"}}, [], {}
    shadowed, imports, owners, parameters = set(), set(), {}, set()
    module = module_name(path)
    exported_modules = module_parents(exports)
    packages = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}

    def collect(node, scope=(tree,)):
        if isinstance(node, (*SCOPES, ast.Lambda)):
            shadowed.add((scope[-1], getattr(node, "name", None)))
            scope = (*scope, node)
        owners[node] = scope
        if isinstance(node, ast.arg):
            parameters.add((scope[-1], node.arg))
            shadowed.add((scope[-1], node.arg))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            shadowed.add((scope[-1], node.id))
        prefixes = ("", ".") if isinstance(scope[-1], ast.ClassDef) else ("",)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                base, full, bound = import_paths(path, node, item, exported_modules)
                if yam_target(full, check_packages):
                    raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
                alias = import_name(item)
                (shadowed if isinstance(node, ast.ImportFrom) else imports).add((scope[-1], alias))
                if item.name == "*":
                    imported[item] = {n: (frozenset(exports.get(k, ())), optional) for n, (k, optional) in wildcard(base, exports, public).items()}
                    for member, (symbols, _) in imported[item].items():
                        names.setdefault(member, set()).update(symbols)
                    continue
                symbols = set(exports.get(bound, ())) | ({bound} & exported_modules)
                names.setdefault((scope[-1], alias), set()).update(symbols)
                source = "__main__" if full == module else full if full in LOADER_MODULES or full in exports else item.name
                if base != module:
                    root = source if item.asname or isinstance(node, ast.ImportFrom) else source.split(".")[0]
                    imported[item] = {alias: (frozenset(symbols | ({root} & known)), False)}
                if base == module or source in known:
                    assignments.extend((p + alias, ast.Name(source)) for p in prefixes)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assignments.extend((p + t.id, node.value) for t in targets if isinstance(t, ast.Name) for p in prefixes)
        for child in ast.iter_child_nodes(node):
            eager = isinstance(node, (ast.arguments, ast.arg, *SCOPES)) and isinstance(child, (ast.expr, ast.keyword))
            collect(child, scope[:-1] if eager else scope)

    def binding(node, name):
        for scope in reversed(owners.get(node, ())):
            if (scope, name) in names:
                return names[scope, name] | names.get(name, set())
            if (scope, name) in shadowed:
                return set() if (scope, name) in parameters else names.get(name, set())
        return names.get(name, set())

    def origin_symbols(node, source):
        return source.symbols if source.symbols is not None else binding(node, source.text)

    def bound_origins(node, aliases):
        match node:
            case ast.Name(id=name):
                return aliases.get(name)
            case ast.Subscript(value=(ast.Name() | ast.Call()) as obj, slice=key) | ast.Call(func=ast.Attribute(value=obj, attr="get" | "pop"), args=[key, *_]):
                sources = aliases.get(obj.id) if isinstance(obj, ast.Name) else resolve(obj, aliases)
                selected = project(sources, key, aliases)
                if isinstance(node, ast.Call) and len(node.args) > 1 and may_miss(sources, resolved_key(key, aliases), check_escapes=True):
                    return (selected or frozenset()) | {Origin("", symbols=frozenset(symbol(node.args[1], aliases)))}
                return selected

    def symbol(node, aliases=None):
        if aliases and (origins := bound_origins(node, aliases)) is not None:
            extra = binding(node, node.id) if isinstance(node, ast.Name) and node.id in shared_names else set()
            return extra.union(*(origin_symbols(node, s) for s in origins))
        callee = symbol(node.func, aliases) if isinstance(node, ast.Call) else set()
        if "contextlib.suppress" in callee:
            return {"contextlib.suppress"}
        match node:
            case ast.BoolOp() | ast.IfExp():
                return set().union(*(symbol(v, aliases) for v in choices(node)))
            case ast.Call(func=ast.Attribute(value=ast.Dict() as obj, attr="get"), args=[key, *default]) if string_key(key):
                item = literal_entries(obj).get(literal_text(key), default[0] if default else None)
                return symbol(item, aliases) if item is not None else set()
            case ast.Call() if callee & {"import_module", "__import__"}:
                return imported_modules(node, callee, path, LOADER_MODULES | exported_modules)
            case ast.Call(args=[obj], func=ast.Call(func=fn, args=[field])) if "attrgetter" in symbol(fn, aliases):
                if (key := literal_text(field)) is not None:
                    for attr in key.split("."):
                        obj = ast.copy_location(ast.Attribute(obj, attr, ast.Load()), node)
                    return symbol(obj, aliases)
                if symbol(obj, aliases) & LOADER_MODULES:
                    raise AssertionError(f"{path}:{node.lineno} indirect loader {ast.unparse(node)}")
            case ast.Call(args=[obj, ast.Constant(value=str(key)), *_]) if "getattr" in callee:
                return symbol(ast.copy_location(ast.Attribute(obj, key, ast.Load()), node), aliases)
            case ast.Subscript(value=ast.Attribute(attr="modules"), slice=key) if getattr(key, "value", module) in (module, "__main__"):
                return {"__main__"}
            case ast.Call(args=[owner, *_]) | ast.Subscript(value=owner) | ast.Attribute(value=owner, attr="__dict__"):
                if (not isinstance(node, ast.Call) or callee & {"getattr", "vars"}) and symbol(owner, aliases) & LOADER_MODULES:
                    raise AssertionError(f"{path}:{node.lineno} indirect loader {ast.unparse(node)}")
            case ast.Attribute(value=obj, attr=key):
                owner = symbol(obj, aliases)
                candidates = {f"{m}.{key}" for m in owner} or {ast.unparse(node)}
                exported = (candidates & exported_modules).union(*(exports.get(k, ()) for k in candidates))
                unresolved = aliases and any(not origin_symbols(obj, s) for s in bound_origins(obj, aliases) or ())
                if not unresolved and all(k in exports or k in exported_modules for k in candidates):
                    return exported
                if "importlib" in owner and f"importlib.{key}" in LOADER_MODULES:
                    exported.add(f"importlib.{key}")
                if "__main__" in owner or ast.unparse(obj).split(".")[-1] == module.split(".")[-1]:
                    return exported | names.get(key, set())
                package = isinstance(obj, ast.Name) and obj.id in packages and not any((s, obj.id) in shadowed for s in owners[obj])
                return exported | ({key} & known) | (set() if package else names.get("." + key, set()))
        return binding(node, node.id) if isinstance(node, ast.Name) else set()

    collect(tree)
    used = {n.id for n in owners if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    used.update(n.attr for n in owners if isinstance(n, ast.Attribute))
    used.update(n.name for n, scope in owners.items() if isinstance(n, SCOPES)
                and (n.decorator_list or isinstance(n, ast.ClassDef) or isinstance(scope[-2], ast.ClassDef)))
    shared_names = {name for n, scope in owners.items() if isinstance(n, (ast.Global, ast.Nonlocal))
                    and getattr(scope[-1], "name", None) in used for name in n.names}
    size = 0
    while (total := sum(map(len, names.values()))) > size:
        size = total
        for name, value in assignments:
            names.setdefault(name, set()).update(symbol(value))
    references, callees, receivers, ranges, local_names = {}, {}, set(), {}, shadowed | imports
    for node, scope in owners.items():
        if isinstance(node, ast.alias) and node not in imported:
            name = import_name(node)
            imported[node] = {name: (frozenset(binding(node, name)), False)}
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (scope[-1], node.id) not in local_names:
            references.setdefault(scope[-1], set()).add(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            references.setdefault(scope[-1], set()).update(node.names)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (scope[-1], node.func.id) not in local_names:
            callees.setdefault(scope[-1], set()).add(node.func.id)
            if node.args and all((s, node.func.id) not in local_names for s in scope):
                if node.func.id in ("len", "id", "bool", "int", "float"):
                    receivers.add(node.args[0])
                elif node.func.id == "range" and len(node.args) <= 3 and not node.keywords and all(number(arg, (int,)) for arg in node.args):
                    ranges[node] = tuple(map(ast.literal_eval, node.args))
    return symbol, imported, owners, references, callees, receivers, ranges

def literal_text(node):
    match node:
        case ast.Constant(value=str(value)):
            return value
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            a, b = literal_text(left), literal_text(right)
            return a + b if a is not None and b is not None else None
        case ast.Call(func=ast.Attribute(value=obj, attr="strip" | "lower" | "casefold" as method), args=[], keywords=[]):
            return getattr(text, method)() if (text := literal_text(obj)) is not None else None

def root_body(node, aliases):
    match node:
        case ast.Call(func=ast.Attribute(value=obj, attr="strip" | "lower" | "casefold"), args=[], keywords=[]) if root_body(obj, aliases):
            return True
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if (fields := project(aliases.get(node.value.id), node.slice)) is not None:
            return any(s.text == "'arm'" for s in fields)
        node = node.value
    if isinstance(node, (ast.Name, ast.Attribute)):
        return "'arm'" in texts(aliases, ast.unparse(node))
    parts = ast.iter_child_nodes(node) if isinstance(node, (ast.JoinedStr, ast.FormattedValue)) else getattr(node, "elts", ())
    parts = (node.body, node.orelse) if isinstance(node, ast.IfExp) else parts
    return literal_text(node) == "arm" or any(root_body(p, aliases) for p in parts)

def scan(path, source, reviews=REVIEWS, *, exports=None, packages=(), public=None):
    expected = [(r.function, r.expression) for r in reviews if r.path == path]
    tree = source if isinstance(source, ast.Module) else ast.parse(source, path)
    escaped, single_owner, reads = set(), {}, {}

    def may_miss(mappings, key, *, check_escapes=False):
        return not mappings or any(literal_text(key) not in dict(s.entries) or (check_escapes and s.mapping in escaped) for s in mappings)

    def resolve(value, inputs, *, preserve=False):
        if value in reads:
            return reads[value]
        if isinstance(value, ast.Call) and (modules := symbol(value, inputs)):
            symbols = frozenset(Origin(m, symbols=frozenset({m})) for m in modules)
            return symbols | origins_of(value, inputs, preserve=preserve) if getattr(value.func, "attr", None) in ("get", "pop") else symbols
        sources = origins_of(value, inputs, preserve=preserve)
        if not isinstance(value, (ast.Name, ast.Attribute)):
            return sources
        resolved = set()
        for source in sources:
            scope = {value.id: (source,)} if isinstance(value, ast.Name) and value.id in inputs else inputs
            symbols = frozenset(symbol(value, scope))
            resolved.add(replace(source, symbols=symbols) if symbols and symbols != source.symbols else source)
        return frozenset(resolved)

    symbol, imported, owners, references, callees, scalar_inputs, ranges = loader_symbols(path, tree, exports or EXPORTS, packages, may_miss, resolve, public or {})
    effects = {n: (n.lineno, n.col_offset) for n in owners if isinstance(n, (ast.stmt, ast.expr))
               and not isinstance(n, (ast.Assign, ast.Expr, ast.Return, ast.Name, ast.Constant, ast.Dict))
               and not (isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load))
               and not (isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and n.attr in ("shape", "get", "update"))
               and not (isinstance(n, ast.For) and n.iter in ranges and isinstance(n.target, ast.Name))
               and n not in ranges}
    receivers = scalar_inputs.union(n.test for n in owners if isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Assert)))
    receivers.update(n.value for n in owners if (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)
                     or isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name))
                     and isinstance(n.value, ast.Name) and not (BODIES.search(n.value.id) or COLUMNS.search(n.value.id)))
    receivers.update(n.func.value for n in owners if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "keys", "items", "values", "copy"))
    receivers.update(arg for n in owners if isinstance(n, ast.Compare) for i, arg in enumerate((n.left, *n.comparators))
                     if all(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops[max(0, i - 1):i + 1]))
    receivers.update(n.comparators[-1] for n in owners if isinstance(n, ast.Compare) and isinstance(n.ops[-1], (ast.In, ast.NotIn)))
    receivers.update(n.value for n in owners if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load))
    receivers.update(t.value for n in owners if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Subscript) and literal_text(t.slice) is not None)
    seen, sites, deferred, calls = Counter(), [], [], {}
    class_scopes, case_joins, arguments, bodies, callers = {}, {}, {}, {}, {}
    for caller, names in references.items():
        for i, scope in enumerate(owners[caller][:-1]):
            for name in names:
                callers.setdefault((scope, name), []).extend(owners[caller][i+1:])
    generators = {scope[-1] for n, scope in owners.items() if isinstance(n, (ast.Yield, ast.YieldFrom))}
    torch_names = {"torch", *(a.asname for a in owners if isinstance(a, ast.alias) and a.name == "torch" and a.asname)}

    def carries_row(node, target):
        if node in scalar_inputs or getattr(node, "attr", None) in ("shape", "size", "ndim"):
            return False
        children = (node.value,) if isinstance(node, ast.Subscript) else ast.iter_child_nodes(node)
        return node.id == target if isinstance(node, ast.Name) else any(carries_row(n, target) for n in children)

    def rows(sources):
        for source in sources:
            if source.elements or source.fields:
                yield from source.elements or frozenset().union(*source.fields)
            else:
                yield Origin("", fields=source.row) if source.row else Origin(source.text, (*source.indices, ast.Name("_")))

    def converted(value, inputs, read):
        match value:
            case ast.Call(func=fn) if symbol(fn, inputs) & ARRAY_INPUTS:
                if (item := call_argument(value, 0, "a", "obj", "object", "data")) is not None:
                    return frozenset(origin for s in read(item) for origin in s.elements or (s,))
            case ast.Call(func=fn) if symbol(fn, inputs) == {"copy.deepcopy"} and (item := call_argument(value, 0, "x")) is not None:
                sources = read(item)
                memo = call_argument(value, 1, "memo")
                empty = memo is None and all(kw.arg is not None for kw in value.keywords) or isinstance(memo, ast.Dict) and not memo.keys
                if isinstance(memo, ast.Name) and (refs := inputs.get(memo.id)):
                    empty = all(isinstance(s.mapping, ast.Dict) and not s.mapping.keys and not s.entries and
                                not any((s.mapping.lineno, s.mapping.col_offset) < pos < (value.lineno, value.col_offset)
                                        for pos in effects.values()) for s in refs)
                clone = copied(value, sources, deep=True)
                return clone if empty or isinstance(memo, ast.Constant) and memo.value is None else clone | sources
            case ast.Call(func=ast.Name() as fn, args=[item, *_]) if symbol(fn, inputs) & {"copy", "deepcopy", "clone", "copy.deepcopy"}:
                return copied(value, read(item))
            case ast.Call(func=ast.Attribute(value=owner, attr=method)) if method in ARRAY_METHODS:
                free = value.args and (method == "deepcopy" or ast.unparse(owner) in ("torch", "np", "numpy") or "copy" in symbol(owner, inputs))
                sources = read(value.args[0] if free else owner)
                return copied(value, sources) if method in ("copy", "deepcopy", "clone") else sources

    def lookup_origins(receiver, mappings, key, fallback=frozenset(), call=None):
        selected = project(mappings, key) or frozenset(s for s in mappings if BODIES.search(s.text) or COLUMNS.search(s.text))
        if call and fallback and mappings and literal_text(key) is not None and all(
                single_owner.get(s.mapping) and s.mapping not in escaped and all(isinstance(k, ast.Constant) for k in s.mapping.keys)
                and not any((s.mapping.lineno, s.mapping.col_offset) < pos < (call.end_lineno, call.end_col_offset) for n, pos in effects.items() if n is not call)
                and literal_text(key) not in dict(s.entries) for s in mappings):
            selected = fallback
        if selected and all(s.text.endswith(".shape") for s in selected):
            return selected
        text = f"{ast.unparse(receiver)}[{ast.unparse(key)}]"
        return selected | {Origin(text)} if BODIES.search(text) or COLUMNS.search(text) else selected

    def copied(call, origins, *, deep=False):
        nested = partial(copied, call, deep=True)
        result = set()
        for s in origins:
            if deep:
                s = replace(s, entries=tuple((k, nested(v)) for k, v in s.entries), elements=nested(s.elements),
                            fields=tuple(map(nested, s.fields)), row=tuple(map(nested, s.row)))
            if s.mapping in escaped:
                escaped.add(call)
            result.add(replace(s, mapping=call if s.mapping else None, symbols=s.symbols - {TASK_TABLE} if s.symbols else s.symbols))
        return frozenset(result)

    def unpacked(source):
        entries = dict(source.entries)
        for variants in source.fields:
            updates = []
            for pair in variants:
                if len(pair.fields) == 2:
                    keys, values = pair.fields
                    updates.extend({key: values} if (key := literal_text(k.literal)) is not None else {} for k in keys)
            merge_entries(entries, updates)
        return entries

    def merge_entries(entries, updates):
        required = set.intersection(*(set(update) for update in updates)) if updates else set()
        for name in required:
            entries.pop(name, None)
        for update in updates:
            join(entries, update)
        return required

    def mapping_origins(value, inputs):
        pairs = (list(zip(value.keys, value.values)) if isinstance(value, ast.Dict) else
                 [(None, arg) for arg in value.args] + [(kw.arg, kw.value) for kw in value.keywords])
        sources = (ast.unparse(v) for k, v in pairs if k is None or isinstance(v, (ast.Attribute, ast.Subscript)))
        origins = (s for key in sources for s in (texts(inputs, key) if key in inputs else (key,)))
        text = next((s for s in origins if BODY_LOOKUP.search(s)), "{}")
        entries, required = {}, set()
        for key, item in pairs:
            sources = resolve(item, inputs)
            if isinstance(key, ast.Name):
                updates = [{text_key: sources} if (text_key := literal_text(s.literal)) is not None else {} for s in inputs.get(key.id, ())]
            elif isinstance(key, ast.expr) and (key := literal_text(key)) is None:
                continue
            else:
                updates = [unpacked(s) for s in sources] if key is None else [{key: sources}]
            required.update(merge_entries(entries, updates))
        return frozenset(Origin(text, mapping=value, entries=tuple((k, v) for k, v in entries.items() if k in keys))
                         for keys in (required, entries))

    def origins_of(value, inputs, *, preserve):
        if isinstance(value, ast.IfExp) or isinstance(value, ast.BoolOp) and symbol(value, inputs):
            return frozenset().union(*(resolve(v, inputs, preserve=preserve) for v in choices(value)))
        functions = symbol(value.func, inputs) if isinstance(value, ast.Call) else set()
        if functions & SEQUENCES and len(value.args) == 1:
            sequence = copied(value, resolve(value.args[0], inputs, preserve=True))
            return sequence | mapping_origins(value, inputs) if "builtins.dict" in functions else sequence
        if isinstance(value, ast.Dict) or "builtins.dict" in functions:
            return mapping_origins(value, inputs)
        name, indices = ast.unparse(value) if preserve else "", ()
        match value:
            case ast.Call(func=ast.Name(id="sorted"), args=[(ast.List() | ast.Tuple()) as seq], keywords=[]) if (
                    "sorted" not in inputs and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in seq.elts)):
                return resolve(ast.List(sorted(seq.elts, key=lambda e: e.value), ast.Load()), inputs)
            case ast.ListComp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=target), iter=seq)]):
                stream = frozenset(rows(resolve(seq, inputs, preserve=True)))
                items = resolve(elt, inputs | {target: stream}, preserve=True)
                extra = stream if Origin(ast.unparse(elt)) in items and carries_row(elt, target) else frozenset()
                return frozenset({Origin("", elements=items | extra)})
            case ast.List() | ast.Tuple():
                return frozenset({Origin("'arm'" if root_body(value, inputs) else "", fields=tuple(resolve(v, inputs) for v in value.elts))})
            case ast.Call(func=ast.Name(id="zip" | "enumerate" as func), args=streams) if streams:
                data = streams if func == "zip" else streams[:1]
                row = tuple(frozenset(rows(resolve(stream, inputs, preserve=True))) for stream in data)
                return frozenset({Origin("", row=row if func == "zip" else (frozenset({Origin("")}), *row))})
            case ast.Call(func=ast.Name(id=fn)) if any(s.definition in generators for s in inputs.get(fn, ())):
                return frozenset(Origin(fn + "()", iterator=s.definition) for s in inputs[fn] if s.definition in generators)
            case (ast.Subscript(value=obj, slice=key) |
                  ast.Call(func=ast.Attribute(value=obj, attr="get"), args=[key, *_])) if root_body(key, inputs):
                name = "" if configuration(obj, inputs) else f"{ast.unparse(obj)}['arm']"
            case ast.Subscript(value=obj, slice=key) if string_key(key := resolved_key(key, inputs)) and (
                    items := lookup_origins(obj, inputs.get(obj.id, ()) if isinstance(obj, ast.Name) else resolve(obj, inputs), key)):
                return items
            case ast.Attribute() | ast.Subscript() if BODIES.search(ast.unparse(value)) or COLUMNS.search(ast.unparse(value)):
                name = ast.unparse(value)
                _, indices = split_index(value)
            case ast.Subscript(value=ast.Name(id=key), slice=index) if (fields := project(inputs.get(key), index, inputs)) is not None:
                return fields
            case ast.Subscript(value=(ast.Subscript() | ast.Call()) as obj, slice=key) if not string_key(key):
                origins = resolve(obj, inputs)
                if (fields := project(origins, key, inputs)) is not None:
                    return fields
                tail = index_items(key)
                return frozenset(replace(s, indices=s.indices + tail) for s in origins)
            case ast.Call() | ast.BinOp() | ast.Set() | ast.JoinedStr() | ast.Subscript() if root_body(value, inputs):
                name = "'arm'"
            case ast.Attribute() if (key := ast.unparse(value)) in inputs:
                return inputs[key]
            case ast.Name(id=key) if key in inputs:
                if BODIES.search(key) or COLUMNS.search(key):
                    return frozenset(Origin(key, symbols=s.symbols) for s in inputs[key])
                return frozenset(s if s.text or s.fields or s.row or s.elements or s.entries or s.literal is not None else Origin(key, s.indices) for s in inputs[key])
            case ast.Constant():
                return frozenset({Origin("'arm'" if value.value == "arm" else name, literal=value)})
            case ast.Name() | ast.Attribute() | ast.Subscript():
                name = ast.unparse(value)
                _, indices = split_index(value)
            case ast.Call(func=fn) if "unbind" in symbol(fn, inputs):
                if isinstance(fn, ast.Attribute) and ast.unparse(fn.value) not in torch_names:
                    return resolve(fn.value, inputs, preserve=True)
                if (item := call_argument(value, 0, "input")) is not None:
                    return resolve(item, inputs, preserve=True)
            case ast.Call() if (result := converted(value, inputs, lambda arg: resolve(arg, inputs, preserve=True))) is not None:
                return result
            case ast.Call(func=ast.Attribute(value=obj, attr="get" | "pop"), args=[key, *default]) if isinstance(key := resolved_key(key, inputs), ast.Constant) or string_key(key):
                name = f"[{ast.unparse(key)}]"
                mappings = inputs.get(obj.id, ()) if isinstance(obj, ast.Name) else resolve(obj, inputs)
                fallback = resolve(default[0], inputs) if default and may_miss(mappings, key) else frozenset()
                if fallback and configuration(obj, inputs):
                    name = ast.unparse(obj) + name
                    fallback = frozenset(replace(s, text=name, mapping=None) if s.mapping else s for s in fallback)
                if (selected := lookup_origins(obj, mappings, key, fallback, value)) or fallback:
                    return fallback | (selected or frozenset({Origin(name)}))
        outer = value.slice if isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Tuple) else None
        root = re.match(r"^\w+", name)
        if root and root[0] in inputs and not (BODIES.search(name) or COLUMNS.search(name)):
            suffix = name[root.end():]
            return frozenset(Origin((s.text or root[0]) + suffix, s.indices + indices, outer_tuple=outer)
                             for s in inputs[root[0]])
        return frozenset({Origin(name, indices, outer_tuple=outer)})

    def edit_entries(aliases, name, key, sources=None):
        changes = {}
        for origin in aliases.get(name, ()):
            if origin.fields or origin.row or origin.elements or origin.definition or origin.iterator:
                continue
            entries = {} if key is None else dict(origin.entries)
            if sources is None:
                entries.pop(key, None)
            else:
                entries[key] = sources
            changes[id(origin)] = replace(origin, entries=tuple(entries.items()))
        uncertain = len(aliases.get(name, ())) > 1
        for alias, origins in aliases.items() if changes else ():
            updated = frozenset(changes.get(id(s), s) for s in origins)
            aliases[alias] = updated | origins if uncertain and alias != name else updated

    def bind(target, sources, aliases):
        if isinstance(target, (ast.Tuple, ast.List)):
            parts = target.elts
            star = next((i for i, part in enumerate(parts) if isinstance(part, ast.Starred)), len(parts))
            for i, part in enumerate(parts):
                values = set()
                for s in sources:
                    if not s.fields:
                        vector = (BODIES.search(s.text) or COLUMNS.search(s.text)) and not re.search(r"\.shape(?:\[|$)", s.text)
                        has_rows = s.outer_tuple is not None and sum(isinstance(k, ast.Slice) for k in s.outer_tuple.elts) >= 2
                        if i == star and vector and not has_rows:
                            values.add(s)
                            continue
                        items = frozenset(rows((s,))) if s.row or s.elements or vector else frozenset()
                        values.update((Origin("", elements=items),) if i == star else items)
                    elif i == star:
                        values.add(Origin("", fields=s.fields[i:i + 1 + len(s.fields) - len(parts)]))
                    else:
                        index = i if i < star else i - len(parts)
                        if -len(s.fields) <= index < len(s.fields):
                            values.update(s.fields[index])
                bind(part.value if i == star else part, frozenset(values) or frozenset({Origin("")}), aliases)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            if (key := literal_text(resolved_key(target.slice, aliases))) is not None:
                name = target.value.id
                aliases.setdefault(name, frozenset({Origin(name)}))
                edit_entries(aliases, name, key, sources)
        elif isinstance(target, (ast.Name, ast.Attribute)):
            name = ast.unparse(target)
            for key in tuple(aliases):
                if key.startswith(name + "."):
                    del aliases[key]
            aliases[name] = frozenset(s if s.mapping in single_owner else s.bound_to(name) for s in sources)
            if (owners.get(target, (tree,))[-1], name) in callers:
                escaped.update(s.mapping for s in sources if s.mapping)
            for source in sources:
                if (fn := source.definition) is not None and name != fn.name:
                    owner = owners[fn][-2]
                    callers.setdefault((owner, fn.name), []).extend(callers.get((owner, name), ()))

    def mapping_use(node, aliases, *, carrying=False):
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="update")) if name in aliases:
                outcomes = {}
                for source in mapping_origins(node, aliases):
                    branch = aliases.copy()
                    for key, values in source.entries:
                        if not carrying or not any(v.mapping or v.entries or v.fields or v.elements for v in values):
                            edit_entries(branch, name, key, values)
                    join(outcomes, branch)
                aliases.update(outcomes)
            case ast.Name(id=name) if node not in receivers:
                escaped.update(s.mapping for s in aliases.get(name, ()) if s.mapping)
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="clear")):
                edit_entries(aliases, name, None)
            case (ast.Subscript(value=ast.Name(id=name), slice=key, ctx=ast.Del()) |
                  ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="pop" | "__delitem__"), args=[key, *_])):
                if (text := literal_text(resolved_key(key, aliases))) is not None:
                    edit_entries(aliases, name, text)

    def carry(loop, aliases):
        saved, repeats = {}, itertools.count()
        match loop:
            case ast.For(iter=ast.List(elts=items) | ast.Tuple(elts=items)) if not any(isinstance(i, ast.Starred) for i in items):
                repeats = items[1:]
            case ast.For(iter=it) if "range" not in aliases and (bounds := ranges.get(it)) and (len(bounds) < 3 or bounds[2]):
                repeats = range(*bounds)[1:]
        target_names = {n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} if not isinstance(loop, ast.While) else set()

        def carried_sources(value, state):
            if value in saved:
                return saved[value]
            if (result := converted(value, state, lambda arg: carried_sources(arg, state))) is not None:
                return result
            if isinstance(value, ast.IfExp) or isinstance(value, ast.BoolOp) and symbol(value, state):
                return frozenset().union(*(carried_sources(v, state) for v in choices(value)))
            if isinstance(value, ast.Dict):
                entries = tuple((k, carried_sources(v, state)) for k, v in literal_entries(value).items())
                if not any(s.fields or s.entries for _, field in entries for s in field):
                    return frozenset({Origin("{}", mapping=value, entries=entries)})
            if isinstance(value, (ast.List, ast.Tuple)) and not any(isinstance(v, ast.Starred) for v in value.elts):
                fields = tuple(carried_sources(v, state) for v in value.elts)
                if not any(s.fields or s.entries for field in fields for s in field):
                    return frozenset({Origin("", fields=fields)})
            if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
                origins = state.get(value.value.id, ())
                if string_key(key := resolved_key(value.slice, state)):
                    return lookup_origins(value.value, origins, key)
                if origins and all(s.fields for s in origins):
                    return project(origins, value.slice) or frozenset()
            if isinstance(value, ast.Subscript) and not string_key(value.slice):
                base, indices = split_index(value)
                return frozenset(Origin(s.text, indices) for s in carried_sources(base, state))
            match value:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr="get" | "pop"), args=[key, *default]) if string_key(key := resolved_key(key, state)):
                    origins = state.get(name, ())
                    fallback = carried_sources(default[0], state) if default and may_miss(origins, key) else frozenset()
                    return fallback | lookup_origins(value.func.value, origins, key, fallback, value)
            if isinstance(value, (ast.Attribute, ast.Call)):
                key = ast.unparse(value) if isinstance(value, ast.Attribute) else ""
                return state.get(key, frozenset({Origin(key, symbols=frozenset(symbol(value, state)))}))
            return resolve(value, state) if isinstance(value, (ast.Name, ast.Constant)) else frozenset()

        def evaluate(target, state):
            before = state.copy() if isinstance(target, (*SCOPES, ast.Lambda, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match,
                                                          ast.Assert, ast.BoolOp, ast.Compare, ast.IfExp, ast.GeneratorExp, ast.ListComp, ast.DictComp, ast.SetComp)) else {}
            for child in ast.iter_child_nodes(target):
                evaluate(child, state)
            join(state, before)
            receiver = target.func.value if isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute) else None
            if isinstance(target, ast.Subscript) or receiver and target.func.attr in ("get", "pop"):
                saved[target] = carried_sources(target, state)
            mapping_use(target, state, carrying=True)
            if target in effects and not (isinstance(receiver, ast.Name) and state.get(receiver.id) and all(s.mapping for s in state[receiver.id])):
                escaped.update(single_owner)

        def transfer(statements, state):
            for stmt in statements:
                if isinstance(stmt, (ast.Continue, ast.Break, ast.Return, ast.Raise)):
                    if isinstance(stmt, ast.Continue):
                        join(next_state, state)
                    return None
                saved.clear()
                evaluate(stmt.test if isinstance(stmt, ast.If) else stmt, state)
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    visit(stmt, state)
                elif isinstance(stmt, ast.If):
                    other = transfer(stmt.orelse, state.copy())
                    state = transfer(stmt.body, state)
                    if state is None and other is None:
                        return None
                    state = state or {}
                    join(state, other or {})
                elif isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
                    sources = carried_sources(stmt.value, state)
                    for target in targets:
                        if isinstance(target, ast.Name):
                            state[target.id] = sources
                        elif (isinstance(target, ast.Subscript) and not any(s.entries for s in sources) or
                              isinstance(target, (ast.List, ast.Tuple)) and sources and all(s.fields for s in sources)
                              and all(isinstance(t, ast.Name) for t in target.elts)):
                            bind(target, sources, state)
            return state

        for _ in repeats:
            next_state = {}
            join(next_state, transfer(loop.body, aliases.copy()) or {})
            for name in target_names:
                next_state.pop(name, None)
            join(next_state, aliases)
            if next_state == aliases:
                return
            aliases.update(next_state)

    def analyze(node):
        if (visit_body := bodies.pop(node, None)) is not None:
            for caller in callers.get((owners[node][-2], getattr(node, "name", None)), ()):
                analyze(caller)
            visit_body()

    def record_call(scope, sources, aliases, *, consume=False):
        def functions(origins):
            return (s.definition for s in origins if s.definition and s.definition not in generators)

        pending = [s.iterator for s in sources if s.iterator] if consume else list(functions(sources))
        visited = set()
        while pending:
            definition = pending.pop()
            if definition in visited or owners[definition][-2] is not scope:
                continue
            visited.add(definition)
            closure = class_scopes[scope][0] if scope in class_scopes else aliases
            merged = case_joins.get(definition, {})
            join(calls[definition], {k: v for k, v in closure.items() if merged.get(k) != v})
            for name in callees.get(definition, ()):
                pending.extend(functions(aliases.get(name, ())))

    def block(children, aliases, function, parent, ignore_width=False, exceptional=None):
        pending = []
        if exceptional is not None:
            handlers.append(exceptional)
        for child in sorted(children, key=lambda n: not isinstance(n, ast.comprehension)):
            visit(child, aliases, function, parent, ignore_width, pending)
            if exceptional is not None:
                join(exceptional, aliases)
        if exceptional is not None:
            handlers.pop()
        for analyze in pending:
            analyze()

    breaks, handlers = [], []

    def visit(node, aliases, function="", parent=None, ignore_width=False, pending=None):
        if isinstance(node, ast.Break) and breaks:
            join(breaks[-1], aliases)
            return
        if isinstance(node, ast.Assert):
            visit(node.test, aliases, function, node, ignore_width)
            if node.msg:
                failed = aliases.copy()
                visit(node.msg, failed, function, node, ignore_width)
                if handlers and not (isinstance(node.test, ast.Constant) and node.test.value):
                    join(handlers[-1], failed)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            function = getattr(node, "name", function)
            args = node.args
            body = [node.body] if isinstance(node, ast.Lambda) else node.body
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, ast.stmt) and child is not node.body:
                    visit(child, aliases, function, node, ignore_width)
            parameters = {arg.arg for arg in ast.iter_child_nodes(args) if isinstance(arg, ast.arg)}
            defaults, snapshots = {}, {}
            owner = owners[node][-2]
            pairs = zip(reversed(args.posonlyargs + args.args), reversed(args.defaults))
            for arg, value in (*pairs, *zip(args.kwonlyargs, args.kw_defaults)):
                if value is not None:
                    bind(ast.Name(arg.arg), resolve(value, aliases), defaults)
            if not isinstance(node, ast.Lambda):
                calls[node] = snapshots
                arguments[node] = defaults
                aliases[function] = frozenset({Origin(function, definition=node, symbols=FUNCTIONS.get((path, function), frozenset()))})
            closure, schedule = class_scopes.get(owner, (aliases, pending))

            def visit_body():
                if isinstance(node, ast.Lambda) or node in generators and not snapshots:
                    join(snapshots, closure)
                local = {k: v for k, v in snapshots.items() if k.partition(".")[0] not in parameters}
                positional = args.posonlyargs + args.args
                static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in getattr(node, "decorator_list", ()))
                if owner in class_scopes and positional and not static:
                    for key, origins in snapshots.items():
                        if key.startswith(owner.name + "."):
                            local[positional[0].arg + key[len(owner.name):]] = origins
                block(body, local | defaults, function, node, ignore_width)

            if getattr(parent, "func", None) is node:
                visit_body()
            else:
                if not isinstance(node, ast.Lambda) and node not in generators:
                    schedule.append(lambda: join(snapshots, closure))
                bodies[node] = visit_body
                deferred.append(lambda: analyze(node))
            return
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Subscript)):
            sources = aliases.get(node.func.id, ()) if isinstance(node.func, ast.Name) else resolve(node.func, aliases)
            for source in sources:
                if (fn := source.definition) is not None:
                    params = fn.args
                    args = (item for v in node.args for item in (
                        v.value.elts if isinstance(v, ast.Starred) and isinstance(v.value, (ast.List, ast.Tuple)) else (v,)))
                    positional = itertools.takewhile(lambda arg: not isinstance(arg, ast.Starred), args)
                    bound = {p.arg: resolve(v, aliases) for p, v in zip(params.posonlyargs + params.args, positional)}
                    by_name = {p.arg for p in params.args + params.kwonlyargs}
                    bound.update((kw.arg, resolve(kw.value, aliases)) for kw in node.keywords if kw.arg in by_name)
                    join(arguments[fn], bound)
            record_call(owners[node][-1], sources, aliases)
            if getattr(node.func, "id", None) in ("next", "anext", "tuple", "list", "sorted") and node.args:
                record_call(owners[node][-1], resolve(node.args[0], aliases), aliases, consume=True)
        if isinstance(node, ast.ClassDef):
            class_scopes[node] = class_scopes.get(owners[node][-2], (aliases, pending))
            namespace = class_scopes[node][0].copy()
            block(ast.iter_child_nodes(node), namespace, node.name, node, ignore_width)
            qualified = f"{module_name(path)}.{node.name}@{node.lineno}"
            symbols = frozenset({qualified}) if owners[node][-2] is tree and exports is not None else None
            bind(ast.Name(node.name), frozenset({Origin(node.name, symbols=symbols)}), aliases)
            for field in ast.walk(node):
                if isinstance(field, ast.Name) and isinstance(field.ctx, ast.Store) and owners[field][-1] is node and field.id in namespace:
                    aliases[f"{node.name}.{field.id}"] = namespace[field.id]
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                for name, (symbols, optional) in imported[item].items():
                    prior = aliases.get(name, frozenset()) if optional else frozenset()
                    aliases[name] = prior | {Origin(name, symbols=symbols)}
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            aliases = aliases.copy()
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)):
            if isinstance(node, ast.While):
                carry(node, aliases)
            visit(node.test if isinstance(node, ast.While) else node.iter, aliases, function, node, ignore_width)
            before = aliases.copy()
            if not isinstance(node, ast.While):
                visit(node.target, aliases, function, node, ignore_width)
                stream = resolve(node.iter, before, preserve=isinstance(node.target, ast.Name))
                record_call(owners[node][-1], stream, before, consume=True)
                bind(node.target, frozenset(rows(stream)), aliases)
            if isinstance(node, ast.comprehension):
                for condition in node.ifs:
                    visit(condition, aliases, function, node, ignore_width)
            else:
                if not isinstance(node, ast.While):
                    carry(node, aliases)
                breaks.append({})
                block(node.body, aliases, function, node)
                interrupted = breaks.pop()
                join(aliases, before)
                block(node.orelse, aliases, function, node)
                join(aliases, interrupted)
            return
        targets = ()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            ignore_width |= parent is tree and len(targets) == 1 and (path, ast.unparse(targets[0])) in NOT_WIDTHS
        ignore_width |= isinstance(node, ast.keyword) and node.arg in ("num_envs", "figsize", "eef_subtask_constraint_tuple")
        ignore_width |= isinstance(parent, ast.Slice) and parent.upper is node and ast.unparse(parent) == "3:7"
        symbols = symbol(node, aliases)
        match node:
            case (ast.Subscript(value=obj, ctx=ast.Store() | ast.Del()) | ast.AugAssign(target=obj, op=ast.BitOr()) |
                  (ast.Attribute(ctx=ast.Store() | ast.Del()) as obj)) if TASK_TABLE in symbol(obj, aliases):
                raise AssertionError(f"{path}:{node.lineno} review the task table change {ast.unparse(node)}")
            case ast.Call(func=fn, args=args) if (methods := symbol(fn, aliases)) & TASK_WRITES or (
                    methods & DICT_WRITES and args and TASK_TABLE in symbol(args[0], aliases)):
                raise AssertionError(f"{path}:{node.lineno} review the task table change {ast.unparse(node)}")
        loaders = symbols & LOADERS
        if loaders and not isinstance(getattr(node, "ctx", None), ast.Store):
            if isinstance(parent, ast.Call) and parent.func is node:
                args = [*parent.args, *(kw.value for kw in parent.keywords)]
                base = literal_text(call_argument(parent, 0, "name")) if loaders == {"__import__"} else None
                members = call_argument(parent, 3, "fromlist")
                literals = all(isinstance(n, (ast.Constant, ast.Tuple, ast.List, ast.Load, ast.Dict))
                               for arg in args for n in ast.walk(arg))
                if (not literals or loaders & {"_factory", "create_policy", "exec_module"} or args and loaders & {"exec", "eval"}
                        or any(isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)) and
                               yam_target(f"{base}.{n.value}" if base and arg is members else n.value, packages)
                               for arg in args for n in ast.walk(arg))):
                    seen[function, ast.unparse(parent)] += 1
            elif not (isinstance(parent, ast.Assign) and all(isinstance(t, ast.Name) for t in parent.targets)):
                raise AssertionError(f"{path}:{node.lineno} indirect loader {ast.unparse(node)}")
        if isinstance(node, (ast.Call, ast.Subscript, ast.keyword, ast.Compare)):
            target = node.func if isinstance(node, ast.Call) else node.value if isinstance(node, ast.Subscript) else node
            names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name) and (n.id.endswith("_names") or not root_body(n, aliases))]
            keys = {k for k in names if any(re.search(r"""\[['"]""", s) or k == "body" and s == "{}" for s in texts(aliases, k))}
            lookup = " ".join([*(k for k in names if k.endswith("_names") or k not in keys),
                               *(s for k in names for s in texts(aliases, k)),
                               *(n.attr for n in ast.walk(target) if isinstance(n, ast.Attribute)),
                               target.arg if isinstance(target, ast.keyword) and target.arg else ""])
            args = [a.value if isinstance(a, ast.keyword) else a for a in ast.iter_child_nodes(node)]
            lookup = re.sub(r"""\[['"].*?['"]\]""", "", lookup)
            keyed = isinstance(node, ast.Subscript) or isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "get"
            body_source = any(BODY_LOOKUP.search(s) and not CONFIG.search(s) for k in names for s in texts(aliases, k))
            config_key = keyed and not body_source and configuration(target, aliases)
            if BODY_LOOKUP.search(lookup) and not config_key and any(root_body(arg, aliases) for arg in args):
                sites.append(node.lineno)
        if (isinstance(node, ast.Constant) and isinstance(node.value, str) and NAMES.search(node.value)
                or isinstance(node, ast.Constant) and not ignore_width and type(node.value) is int and node.value in WIDTHS
                or isinstance(node, ast.Attribute) and node.attr in ("left_arm", "right_arm")
                or isinstance(node, (ast.JoinedStr, ast.BinOp)) and path != "simscale/robot/manipulator.py" and built_name(node)
                or isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) in WIDTHS
                and all(number(item, (int, float, complex)) for item in node.elts)):
            sites.append(node.lineno)
        chained = isinstance(parent, ast.Subscript) and parent.value is node and not string_key(parent.slice)
        if isinstance(node, ast.Subscript) and not chained and (rank := fixed_index_rank(node, aliases, resolve)):
            key = function, ast.unparse(node)
            if key in expected or path in PENDING and rank == 1:
                seen[key] += 1
            else:
                sites.append(node.lineno)
        if isinstance(node, ast.Match):
            visit(node.subject, aliases, function, node)
            before, outcomes = aliases.copy(), {}
            for case in node.cases:
                branch = before.copy()
                visit(case.pattern, branch, function, case)
                if irrefutable(case.pattern):
                    before.clear()
                if case.guard:
                    visit(case.guard, branch, function, case)
                    join(before, branch)
                deferred.append(lambda scope=branch: scope.update((k, v) for k, v in aliases.items() if outcomes.get(k) != v))
                block(case.body, branch, function, case)
                for statement in case.body:
                    if statement in calls:
                        case_joins[statement] = outcomes
                join(outcomes, branch)
            join(outcomes, before)
            aliases.update(outcomes)
            return
        if isinstance(node, (ast.BoolOp, ast.Compare)) or isinstance(node, ast.With) and suppresses(node, lambda fn: symbol(fn, aliases)):
            if isinstance(node, ast.Compare):
                first, rest = (node.left, node.comparators[0]), node.comparators[1:]
            else:
                first, rest = (node.values[:1], node.values[1:]) if isinstance(node, ast.BoolOp) else (node.items, node.body)
            block(first, aliases, function, node, ignore_width)
            outcomes = aliases.copy()
            block(rest, aliases, function, node, ignore_width, exceptional=outcomes)
            join(aliases, outcomes)
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            visit(node.test, aliases, function, node, ignore_width)
            alternate = aliases.copy()
            block([node.body] if isinstance(node, ast.IfExp) else node.body, aliases, function, node, ignore_width)
            block([node.orelse] if isinstance(node, ast.IfExp) else node.orelse, alternate, function, node, ignore_width)
            join(aliases, alternate)
            return
        if isinstance(node, (ast.Try, ast.TryStar)):
            exceptional = aliases.copy()
            block(node.body, aliases, function, node, exceptional=exceptional)
            block(node.orelse, aliases, function, node)
            for handler in node.handlers:
                branch = exceptional.copy()
                visit(handler, branch, function, node)
                join(aliases, branch)
            if node.finalbody:
                join(exceptional, aliases)
                assigned = set()
                for stmt in node.finalbody:
                    for n in ast.walk(stmt):
                        if owners[n][-1] is not owners[node][-1]:
                            continue
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                            assigned.add(n.id)
                        elif isinstance(n, ast.alias):
                            assigned.add(import_name(n))
                block(node.finalbody, exceptional, function, node)
                aliases.update((k, v) for k, v in exceptional.items() if k in assigned)
            return
        block(ast.iter_child_nodes(node), aliases, function, node, ignore_width)
        match node:
            case ast.Subscript(slice=key, ctx=ast.Load()) if string_key(resolved_key(key, aliases)):
                reads[node] = resolve(node, aliases)
            case ast.Call(func=fn) if getattr(fn, "attr", "") in ("get", "pop", "copy", "deepcopy") or symbol(fn, aliases) & {"copy", "copy.deepcopy", "builtins.dict"}:
                reads[node] = resolve(node, aliases)
        mapping_use(node, aliases)
        if isinstance(node, ast.withitem) and node.optional_vars:
            bind(node.optional_vars, resolve(node.context_expr, aliases), aliases)
        if targets:
            sources = resolve(node.value, aliases)
            for target in targets:
                bind(target, sources, aliases)
            if isinstance(node.value, (ast.Dict, ast.Call)):
                single_owner[node.value] = isinstance(node.value, ast.Dict) and len(targets) == 1 and isinstance(targets[0], ast.Name)

    builtins = ("__import__", "exec", "eval", "getattr", "vars", "dict", *(s.rpartition(".")[2] for s in SEQUENCES))
    visit(tree, {n: frozenset({Origin(n, symbols=EXPORTS.get(f"builtins.{n}"))}) for n in builtins})
    for visit_body in deferred:
        visit_body()
    if len(expected) != len(set(expected)) or seen != Counter(expected):
        raise AssertionError(f"{path}: missing {Counter(expected) - seen}, unreviewed {seen - Counter(expected)}")
    if expected and reviews is REVIEWS:
        check_inputs(path, tree)
    return sites

class RobotNamesTest(unittest.TestCase):
    def test_loader_chains(self):
        for path, caller in ((WORKER, "from simscale.evaluation.worker import _factory as load\nload(target)"),
                             (WRAPPER, "import simscale.evaluation.yam_policy_wrapper as mod\nmod.create_policy(config=cfg)")):
            with self.subTest(path=path), self.assertRaisesRegex(AssertionError, "scripts/caller.py"):
                scan_sources({path: Path(path).read_bytes(), "scripts/caller.py": caller})
        direct = "from runpy import run_path as launch"
        reexport = "from .source import launch as invoke"
        runner = "from scripts.shim import Runner\nRunner."
        invoke = "from scripts.shim import invoke\ninvoke('check_yam_a.py')"
        call = "from scripts.shim import launch\nlaunch('check_yam_a.py')"
        for shim, caller in (
            *(("", f"class Mod:\n from {loader} as load\nMod.load('scripts.checks.check_yam_a')")
              for loader in ("importlib import import_module", "builtins import __import__")),
            ("", "import scripts.source as src\nm = None or src\nm.launch('check_yam_a.py')"),
            ("", "import scripts.source as src\n(None or src).launch('check_yam_a.py')"),
            ("import runpy\nbackend = None\nlaunch = (backend or runpy).run_path", call),
            ("import scripts.source\nimport importlib\nm = importlib.import_module('scripts')\nlaunch = m.source.launch", call),
            ("match mode:\n case _: from runpy import run_path as launch", call),
            ("import runpy as rp", "from scripts.shim import rp\nfrom operator import attrgetter\nattrgetter(field)(rp)(path)"),
            ("try: from .source import launch\nexcept ImportError: from scripts.source import launch", "from scripts.shim import launch\nlaunch(path)"),
            *(("import runpy\n" + block + ":\n launch = runpy.run_path" + end, "from scripts.shim import launch\nlaunch(path)")
              for block, end in (("try", "\nexcept ImportError: pass"), ("with ctx", ""), ("for item in items", ""))),
            ("", "from scripts.run_yam_hardware import launch\nlaunch('check_yam_a.py')"),
            (direct + "\nfor _ in range(1): break\nelse: launch = print", call),
            ("import runpy\nif flag:\n launch = runpy.run_path\nelse:\n launch = print", call),
            (direct + "\nclass Runner:\n run_path = launch\nlaunch = None", runner + "run_path('check_yam_a.py')"),
            (direct + "\nclass Runner:\n if flag: launch = print\n run = launch", runner + "run('check_yam_a.py')"),
            ("class Runner:\n from runpy import run_path\nrun_path = Runner.run_path",
             "import importlib\nimportlib.import_module('scripts.shim').run_path('check_yam_a.py')"),
            ("from importlib import import_module\nlaunch = import_module('scripts.source').launch", call),
            ("m = __import__('scripts.source', fromlist=['launch'])\nlaunch = m.launch", call),
            ("import importlib\nm = importlib.import_module('scripts.source')\nlaunch = m.launch", call),
            (reexport, invoke), (reexport, "import scripts.shim as shim\nshim.invoke('check_yam_a.py')"),
            (reexport, "from scripts import shim\nshim.invoke('check_yam_a.py')"),
            *((f"import scripts.source as src\n{body}", invoke) for body in ("alias = src\ninvoke = alias.launch", "invoke = src.launch")),
            ("from . import source", "from scripts.shim import source\nsource.launch('check_yam_a.py')"),
            (direct, "from shim import launch\nif flag: launch = print\nlaunch('check_yam_a.py')"),
            (direct, "import shim\nshim.launch('check_yam_a.py')"), (direct, "from shim import launch\nlaunch('check_yam_a.py')"),
            *((direct, start + "from scripts.shim import *\nlaunch('check_yam_a.py')") for start in ("", "launch = print\n")),
            ("import runpy\nlaunch = getattr(runpy, 'run_path')", call), ("import runpy\nlaunch = runpy.run_path", call),
            ("import runpy as rp", "from scripts.shim import rp\ngetattr(rp, 'run_' + 'path')('check_yam_a.py')"),
            ("import runpy as rp", "from scripts.shim import rp\nfrom operator import attrgetter\nattrgetter('run_' + 'path')(rp)('check_yam_a.py')"),
        ):
            with self.subTest(shim=shim, caller=caller), self.assertRaisesRegex(AssertionError, "scripts/caller.py"):
                sources = {"scripts/source.py": direct, "scripts/shim.py": shim, "scripts/caller.py": caller}
                sources["scripts/run_yam_hardware.py"] = direct + "\nlaunch('check_yam_a.py')"
                scan_sources(sources, {path for path in sources if shared(path, sources)})

    def test_reexported_loader(self):
        def reject(files):
            with self.subTest(files=files), self.assertRaisesRegex(AssertionError, "scripts/caller.py.*unreviewed"):
                scan_sources(files)

        bridge = "from importlib import import_module as load"
        sources = {"scripts/shim.py": "from scripts.bridge import load\nlaunch = load('scripts.source').launch",
                   "scripts/source.py": "from runpy import run_path as launch",
                   "scripts/caller.py": "from scripts.shim import launch\nlaunch('scripts/checks/check_yam_probe.py')"}
        nested = "from scripts.bridge import load\nlaunch = load('scripts.bridge2').load('scripts.source').launch"
        module = "from scripts.bridge import api\nlaunch = api.import_module('scripts.source').launch"
        relay = "from scripts.relay import b\nlaunch = b.load('scripts.source').launch"
        for extra in ({"scripts/bridge.py": bridge, "scripts/relay.py": "import scripts.bridge as b", "scripts/shim.py": relay},
                      {"scripts/bridge.py": bridge}, {"scripts/bridge.py": "import importlib as api", "scripts/shim.py": module},
                      {"scripts/bridge.py": bridge, "scripts/bridge2.py": bridge, "scripts/shim.py": nested}):
            reject({**sources, **extra})
        self.assertFalse(scan_sources({**sources, "scripts/bridge.py": bridge + "\ndef load(name): return local"}))
        sources = {
            "scripts/local_shim.py": "from runpy import run_path as launch", "scripts/other.py": "from builtins import print as launch",
            "scripts/reset_shim.py": "from runpy import run_path as launch\nlaunch = print",
            "scripts/replace.py": "from runpy import run_path as launch\nlaunch = lambda path: print(path)",
            "scripts/local.py": "def run_path(path): print(path)\nlaunch = run_path", "scripts/forward.py": "from .local import run_path as launch",
            "scripts/use_direct.py": "from scripts.local import run_path\nrun_path('check_yam_a.py')",
            "scripts/use_module.py": "import scripts.local as m\nm.run_path('check_yam_a.py')",
            "scripts/redefine.py": "from runpy import run_path as launch\ndef launch(path): print(path)",
            "scripts/test.py": "from scripts.other import launch\nlaunch('scripts/checks/check_yam_probe.py')",
        }
        for module in ("replace", "local", "forward", "redefine", "reset_shim"):
            sources[f"scripts/use_{module}.py"] = f"from scripts.{module} import launch\nlaunch('check_yam_a.py')"
        sources["scripts/caller.py"] = ("def first():\n from scripts.local_shim import launch\n"
                                        "def second():\n from builtins import print as launch\n launch('check_yam_a.py')")
        sources["scripts/checks/check_yam_tools/helper.py"] = ""
        sources["scripts/tools.py"] = "import scripts.checks.check_yam_tools.helper"
        prefix = "from scripts.local_shim import launch\n"
        sources["scripts/reset.py"] = prefix + "launch = print\nlaunch('check_yam_a.py')"
        sources["simscale/sysid/external.py"] = "from runpy import run_path as launch"
        sources["simscale/sysid/worker.py"] = "from external import launch\nlaunch('check_yam_a.py')"
        sources["scripts/shadow.py"] = prefix + "def display(launch): launch('check_yam_a.py')"
        sources["scripts/reassigned.py"] = prefix + "show = launch\nshow = print\nshow('check_yam_a.py')"
        sources["scripts/display.py"] = prefix + "show = launch\ndef display(show): show('check_yam_a.py')\ndisplay(print)"
        sources["scripts/reimport.py"] = prefix + "from builtins import print as launch\nlaunch('check_yam_a.py')"
        sources["scripts/outer.py"] = prefix + sources["scripts/caller.py"]
        sources["scripts/get.py"] = "from scripts.other import launch as rp\nfrom operator import attrgetter\nattrgetter(field)(rp)(path)"
        self.assertRaisesRegex(AssertionError, "scripts/caller.py:2 import_module", scan_sources, {"scripts/caller.py": "from importlib import import_module\nimport_module('..x', 'scripts')"})
        safe = "import importlib\nm = importlib.import_module('scripts.local')\nm.run_path('check_yam_a.py')"
        self.assertFalse(scan_sources({**sources, "scripts/caller.py": safe}))
        reject({**sources, "scripts/__init__.py": "from runpy import run_path", "scripts/caller.py": "__import__('scripts.local', fromlist={}).run_path('check_yam_a.py')"})
        relative = "__import__('local', {'__package__': 'simscale'}, fromlist=['run_path'], level=1)"
        reject({**sources, "simscale/local.py": "from runpy import run_path", "scripts/caller.py": relative + ".run_path('check_yam_a.py')"})
        self.assertFalse(scan_sources({"scripts/local.py": "from runpy import run_path", "simscale/local.py": sources["scripts/local.py"],
                                       "scripts/caller.py": relative + ".run_path('check_yam_a.py')"}))
        self.assertFalse(scan_sources({**sources, "scripts/caller.py": "__import__('', {'__package__': 'scripts'}, fromlist=['local'], level=1)"}))
        inherited = "from runpy import run_path as launch\nclass Base: launch = print\nclass Runner(Base):\n if flag: pass"
        self.assertFalse(scan_sources({"scripts/shim.py": inherited, "scripts/caller.py": "from scripts.shim import Runner\nRunner.launch('check_yam_a.py')"}))
        base = "class Base:\n from runpy import run_path as launch\n"
        caller = "from scripts.shim import Runner\nRunner.launch('scripts/checks/check_yam_demos.py')"
        runner = "class Runner(Base): pass"
        subclass = "from scripts.shim import Base\n" + runner + "\nRunner.launch('scripts/checks/check_yam_demos.py')"
        reject({"scripts/shim.py": base, "scripts/caller.py": subclass})
        self.assertFalse(scan_sources({"scripts/shim.py": "class Base: launch = print", "scripts/caller.py": subclass}))
        for body in (runner, "class Runner(Base):\n if False: launch = print", "class Mid(Base): pass\nclass Runner(Mid): pass",
                     "class Runner(Base): launch = print\ndel Runner.launch", "class Runner(Base):\n launch = print\n del launch",
                     runner + "\nclass Unrelated:\n class Runner: pass",
                     "class Base(Base): pass\n" + runner, f"if flag:\n {runner}\nelse:\n class Runner: launch = print"):
            reject({"scripts/shim.py": base + body, "scripts/caller.py": caller})
        redefined = "class Base: launch = print\nclass Base(Base): pass\nclass Runner(Base): pass"
        self.assertFalse(scan_sources({"scripts/shim.py": redefined, "scripts/caller.py": caller}))
        for override in ("launch = print", "\n match True:\n  case _: launch = print"):
            self.assertFalse(scan_sources({"scripts/shim.py": base + "class Runner(Base): " + override, "scripts/caller.py": caller}))
        star = "from scripts.shim import *\nclass Base(Base): pass\nBase.launch('check_yam_a.py')"
        reject({"scripts/shim.py": base, "scripts/caller.py": star})
        self.assertFalse(scan_sources({"scripts/shim.py": "class Base: launch = print", "scripts/caller.py": star}))
        private = {"scripts/local.py": "def _launch(x): print(x)",
                   "scripts/shim.py": "from runpy import run_path as _launch\nfrom scripts.local import *",
                   "scripts/caller.py": "from scripts.shim import _launch\n_launch('check_yam_a.py')"}
        reject(private)
        reject(dict(reversed(private.items())))
        public = "__all__ = ['_launch']\n"
        self.assertFalse(scan_sources({**private, "scripts/local.py": public + private["scripts/local.py"]}))
        reject({**private, "scripts/local.py": public + "from runpy import run_path as _launch",
                "scripts/shim.py": "from scripts.local import *"})
        for update in ("__all__.append('launch')", "__all__ += ['launch']"):
            reject({"scripts/shim.py": "from runpy import run_path as launch\n__all__ = []\n" + update,
                    "scripts/caller.py": "from scripts.shim import *\nlaunch('check_yam_a.py')"})
        reject({**private, "scripts/local.py": "def _launch(x): pass\nvisible = 0\n__all__=[]\n__all__.append('visible')"})
        for provider in ("local", "z"):
            shim = f"from runpy import run_path as launch\nfrom scripts.{provider} import *"
            for route in ("from scripts.shim import launch", shim):
                files = {"scripts/shim.py": shim, "scripts/caller.py": route + "\nlaunch('check_yam_a.py')"}
                reject({**files, f"scripts/{provider}.py": "if flag:\n def launch(p): print(p)"})
                self.assertFalse(scan_sources({**files, f"scripts/{provider}.py": "def launch(p): print(p)"}))
        for invalid in ("class X: pass\nclass Y(X): pass\nif flag:\n class Z(X, Y): pass", "class X(Y): pass\nclass Y(X): pass"):
            self.assertRaisesRegex(AssertionError, "review class hierarchy", scan_sources, {"scripts/shim.py": invalid})
        for parent in ("class Safe: launch = print", "class Safe(object): launch = print", "class Parent: launch = print\nclass Safe(Parent): pass"):
            self.assertFalse(scan_sources({"scripts/shim.py": base + parent + "\nclass Runner(Safe, Base): pass", "scripts/caller.py": caller}))
            for provider in ("z", "s0"):
                files = {"scripts/shim.py": f"from scripts.{provider} import Safe\nfrom scripts.z import Base\nclass Runner(Safe, Base): pass",
                         "scripts/s0.py": "from scripts.s1 import Safe", "scripts/s1.py": "from scripts.z import Safe",
                         "scripts/z.py": base + parent, "scripts/caller.py": caller}
                self.assertFalse(scan_sources(files))
                self.assertFalse(scan_sources(dict(reversed(files.items()))))
        diamond = "class Parent: launch = print\nclass Safe(Parent): pass\nclass Base(Parent): from runpy import run_path as launch\nclass Runner(Safe, Base): pass"
        reject({"scripts/shim.py": diamond, "scripts/caller.py": caller})
        setup = "import importlib\nclass Runner:\n    from runpy import run_path\nm = importlib.import_module('scripts.local')"
        branch = setup + " if dry else Runner\n"
        for receiver in ("m", "other = m\nother", "pair = (m,)\npair[0]", "table = {'key': m}\ntable['key']"):
            reject({**sources, "scripts/caller.py": branch + receiver + ".run_path('check_yam_a.py')"})
        caller = "from scripts.shim import m\nm.run_path('check_yam_a.py')"
        load = "import importlib, runpy\nm = importlib.import_module('scripts.local')\n"
        for shim in (setup + "\nif enabled: m = Runner", load + "m = runpy if __debug__ else m", load + "m, = (runpy,)"):
            reject({**sources, "scripts/shim.py": shim, "scripts/caller.py": caller})
        safe = "class Runner:\n run_path = print\nlaunch = Runner.run_path"
        self.assertFalse(scan_sources({**sources, "scripts/shim.py": safe, "scripts/caller.py": "from scripts.shim import launch\nlaunch('check_yam_a.py')"}))
        target = "('scripts/checks/check_yam_demos.py')"
        for call in (*(f"from importlib import import_module\nsh = import_module({args})\nsh.launch"
                       for args in ("'scripts.{module}'", "'.{module}', 'scripts'", "'.{module}', package='scripts'")),
                     "import importlib\nimportlib.import_module('{module}').launch", "__import__('{module}').launch",
                     "import scripts.{module}\nsh = scripts\nsh.{module}.launch", "sh = __import__('scripts.{module}', fromlist=['launch'])\nsh.launch",
                     *(f"sh = __import__('scripts.{{module}}'{arg})\nsh.{{module}}.launch" for arg in (", fromlist=None", ""))):
            with self.subTest(call=call):
                safe = call.format(module="local").replace("launch", "run_path")
                self.assertFalse(scan_sources({**sources, "scripts/caller.py": safe + target}))
                self.assertFalse(scan_sources({**sources, "scripts/caller.py": call.format(module="other") + target}))
                reject({**sources, "scripts/caller.py": call.format(module="local_shim") + target})
        self.assertFalse(scan_sources(sources))
        sources["simscale/robot/robot.py"] = "from scripts.local_shim import launch\nlaunch('scripts/checks/check_yam_probe.py')"
        self.assertRaisesRegex(AssertionError, "simscale/robot/robot.py", scan_sources, sources)

    def test_scope(self):
        configs = {"simscale/configs/robot/yam.yaml"}
        for path in ("scripts/run_yam_hardware.py", "scripts/checks/check_yam_a.py", "simscale/robot/yam/arm/model.py", "packages/check.py"):
            self.assertFalse(shared(path, configs), path)
        for name in ("check_common", "run_yam_baseline", "check_robot_timing", "sub/check_yam_a"):
            self.assertTrue(shared(f"scripts/checks/{name}.py", configs), name)
        self.assertTrue(shared("simscale/robot/new/model.py", configs))
        self.assertFalse(scan("simscale/robot/manipulator.py", 'f"{side}_arm"'))
        self.assertFalse(scan(NUMERICS, "DAMPING_RETRIES = 6", ()))
        self.assertTrue(scan(NUMERICS, "def f(): DAMPING_RETRIES = 6", ()))

    def test_fixed_lookups(self):
        for source in (
            "ids = {key: robot.body_ids}\nids['arm']",
            *(f"{name} = dict(robot.body_ids)\nkeys = {name}\nkeys['arm']" for name in ("body_ids", "ids")),
            "box = {'t': actions}\nbox.clear()\nbox.update(t=actions)\nx = box['t']\nx[:, 2]",
            "extra = {'data': labels} if flag else {}\nbox = {'data': actions, **extra}\nx = box['data']\nx[:, 2]",
            "joint_pos_limits[..., side][:, 2]", "joint_pos_limits[:, :, side][:, 2]", "joint_pos_limits[i][2][:]",
            *("poses = body_pose_w[:]" + tail for tail in ("\nposes[:, 2, :3]", "\nrow = poses[i]\nrow[2, :3]", "[i]\nposes[2, :3]")),
            "joint_pos_limits[:, 2, side][i]", "joint_pos_limits[..., side][:, 2][i]",
            *(f"box = {{'data': actions.shape}}\n{remove}\nx = box.get('data', actions)\nx[:, 2]"
              for remove in ("del box['data']", "box.pop('data')", "box.clear()")),
            *(f"{obj} = {{'arm': robot.bodies[0]}}\ncfg = {obj}\ncfg['arm']" for obj in ("bodies", "frames")),
            "def take(gripper_action_dict):\n v = gripper_action_dict.get('target', zeros)\n return v.flatten()[:1]",
            "def take(actions):\n v = labels\n for _ in range(2):\n  v[:, 2]\n  v = actions['policy']",
            *(f"actions = {{'policy': data}}\nv = {lookup}\nv[:, 2]" for lookup in ("actions['policy']", "actions.get('policy')", "actions['policy'].copy()")),
            "actions = {'meta': labels}\nx = actions\nv = x['meta']\nv[:, 2]",
            "actions = {'policy': data}\nv = labels\nfor _ in range(2):\n v[:, 2]\n v = actions['policy']",
            "batch = {'policy': actions}\nv = labels\nfor _ in range(2):\n v[:, 2]\n other = batch.copy()\n other['policy'] = labels\n v = batch['policy']",
            "actions[[0, 1], 2][mask][j]", "actions[(0, 2, 3), 2][mask]", "d.get(k, actions)[:, 2]", "batch = actions\nbatch.get(k)[:, 2]",
            "batch = actions\nv = labels\nfor i in range(2):\n v[:, 2]\n v = batch.get('policy')",
            *(f"d = {{'{key}': data}}\nv = d.get('{key}')\nv{index}" for key, index in (("actions", "[:, 2]"), ("body_pose", "[:, 2, :3]"))),
            *(f"d = {{'{key}': data}}\nv = labels\nfor _ in range(2):\n v[:, 2]\n v = d.get('{key}')" for key in ("actions", "body_pose")),
            "key = 'tool'\nwhile robot.body_names.index(key):\n key = 'arm'", "key = 'tool'\nfor i in range(2):\n robot.body_names.index(key)\n key = 'arm'",
            "batch = {'policy': actions}\nother = batch.copy()\nother['policy'] = labels\nbatch['policy'][:, 2]",
            "batch = {'policy': labels}\nbatch['policy'] = actions\nbatch['policy'][:, 2]",
            "batch = {'policy': labels}\nother = batch\nbatch['a'] = other_labels\nother['policy'] = actions\nbatch['policy'][:, 2]",
            "batch = {'policy': labels}\nv = labels\nfor i in range(2):\n v[:, 2]\n batch['policy'] = actions\n v = batch['policy']",
            "batch = {'policy': actions}\nv = labels\nfor i in range(2):\n v[:, 2]\n v = batch['policy']",
            *("def take(v): return v[:, 2]\n" + caller for caller in (
                "def relay():\n run = take\n run(actions)\nrelay()", "run = take\ndef relay(): run(actions)\nrelay()",
                "class C:\n def m(self): take(actions)", "def outer():\n def inner(): take(actions)\n inner()\nouter()",
                "def relay(x): return take(x)\nrelay(actions)")),
            "def take(a, v, z): return v[:, 2]\ntake(*(labels, actions), labels)",
            "v = labels\nfor i in range(2):\n v[:, 2]\n pair = (actions,)\n v, = pair", "v = w = labels\nfor i in range(3):\n v[:, 2]\n v = w\n w = actions",
            "actions = {'target_pose': joint_pos}\nv = actions['target_pose']\nv[:, :3]", "def take(batch=actions):\n v = batch['target_pose']\n return v[:, :3]",
            *(f"def take(batch):\n v = batch['{key}']\n return v[:, 2]\ntake(actions)" for key in ("target_pose", "policy")),
            "batch = {'actions': data}\nv = batch['actions']\nv[:, 2]", "batch = {'policy': actions}\nbatch['policy'][:, 2]",
            "obj.actions = data\nv = obj.actions\nv[:, 2]", "obj.actions = torch.zeros(2, 3)\na = obj.actions\na[:, 2]",
            "def take(batch=actions):\n v = batch['policy']\n return v[:, 2]", "batch = {'policy': actions}\nv = batch['policy']\nv[:, 2]",
            "batch = actions if flag else {'policy': labels}\nv = batch['policy']\nv[:, 2]",
            "def take(v=actions):\n x = v['policy']\n return x[:, 2]\ntake({'policy': labels})",
            "def f(body_ids): return body_ids['arm']\nf({'arm': 1})", "def f(body_ids): return body_ids['arm']\nd = {'arm': 1}\nf(body_ids=d)",
            "def f(body_ids):\n for _ in range(2):\n  body_ids['arm']\n  body_ids = refresh(body_ids)",
            "def take(state):\n pose = state['root_pose']\n return pose[:, 2]\ntake(pre_action_state)",
            "v = joint_pos_state['root_pose']\nv[:, :3]", "v = actions_state['root_pose']\nv[:, :3]",
            "def take(state):\n pose = state['root_pose'].clone()\n return pose[:, :3]\ntake(pre_action_state)",
            *(f"batch = {value}\nv = batch['policy']\nv[:, 2]" for value in ("action_state", "actions")),
            *(f"v = labels\nfor i in range(2):\n v[:, 2]\n v = {value}" for value in (
                "actions", "np.asarray(actions)", "robot.data.joint_pos", "actions if flag else labels")),
            "def take(v=actions): return v[:, 2]\ntake(labels)\ncallbacks = (take,)\ncallbacks[0]()",
            "robot = env.scene[asset_cfg.name]\nrobot.body_ids['arm']", "env.scene[cfg.name].body_ids['arm']",
            "def f(batch, actions):\n batch['policy'] = actions\n batch['policy'][:, 2]", "batch_cfg = {}\nbatch_cfg['policy'] = actions\nbatch_cfg['policy'][:, 2]",
            "pair = (actions, labels)\nv = labels\nfor i in range(2):\n v[:, 2]\n v = pair[0]",
            "pair = (actions, labels)\nrow = pair[0][i]\nrow[2]", "robot_cfg = env.scene[asset_cfg.name]\nrobot_cfg.body_indices['arm']",
            *(f"batch = {{'policy': actions}}\nrow = batch['policy']{key}\nrow[2]" for key in ("[i]", "[i, :]", "[i][j]")),
            "robot_cfg = env.scene[asset_cfg.name]\nrobot_cfg.bodies['arm']", "keys = robot_cfg.bodies\nkeys['arm']",
            "env.scene.get(asset_cfg.name).bodies['arm']", "obj = env.scene.get(asset_cfg.name)\nobj.bodies['arm']",
            "def take(s):\n v = s['policy']\n return v[:, 2]\ntake(action_state)",
            "cfg = obj\ncfg.body_ids['arm']", "cfg.body_names['arm']", "keys = cfg.body_ids\nkeys['arm']", "cfg = robot.body_ids\ncfg['arm']",
            "actions[i][2][:]", "actions[i, 2][:]", "actions[0][2:4][:]", "actions[0, 2:4][:]",
            *(f"def take(values=actions): return values[:, 2]\n{call}" for call in (
                "take(labels)", "take(*extra)", "take(labels)\nclass C:\n def m(self): take()")),
            "def take(state):\n v = state['actions']\n return v[:, :3]\ntake(packet)",
            *(f"actions[:, 2]{tail}" for tail in ("[:, None]", "[::-1]", "[:]", "[::-1][:, None]")), "actions[:, 2:4][:]",
            'f"{prefix}/joint" + str(i)', 'f"{prefix}/link_" + str(i)', "np.r_[1, 2, -3, 4, 5, 0]", '"joint" + f"1{suffix}"',
            "import numpy as np\nv = np.asarray(actions)\nv[:, 2]", "v = actions.squeeze(0)\nv[2]",
            "previous = labels\nfor i in range(2):\n previous[2]\n previous = actions[i]", "previous = None\nfor row in actions:\n if previous is not None: previous[2]\n previous = row",
            "def take(values): return values[:, 2]\ntake(actions)", "def take(*, values): return values[:, 2]\ntake(values=actions)",
            "class Data: pass\nobj = Data()\nobj.values = actions\nobj.values[:, 2]",
            "class Robot:\n ROOT = 'arm'\n @classmethod\n def idx(cls, robot): return robot.body_names.index(cls.ROOT)",
            *(f"name = 'arm'\nrobot.body_names.index(name.{method}())" for method in ("lower", "strip")),
            "keys = sorted(['tool', 'arm'])\nrobot.body_names.index(keys[0])",
            "head, *rest = actions[:][:]\nrest[0]", "head, *rest = actions[:n, :]\nrest[0][2]",
            "v = actions\nfor i in [0]:\n def f(): return v[:, 2]\n v = None\nv = actions\nf()",
            "v = labels\nif c:\n def f(): return v[:, 2]\nv = actions\nf()", "import torch as th\nfor row in th.unbind(actions): row[2]",
            "if c:\n x = actions\n class C: y = x[2]\n x = labels", "values=actions\nwhile run: values=other\nvalues[:, 2]",
            "for i, row in enumerate(actions.squeeze(0)): row[2]", "for i, row in zip(ids, joint_pos_limits): row[2, 0]",
            *(f"v = actions\ndef f(): return nullcontext(v[:, 2])\nwith f() as v: pass\nv = {end}" for end in ("labels", "actions")),
            "for body_pose_w in samples: body_pose_w[2, :3]", "body = {'arm': 1} if flag else (1, 2)\nif flag:\n idx = body['arm']\n body_pos_w[:,idx,:]",
            *(f"for joint_pos_limits in ({a}, {b}): joint_pos_limits[:, 1]" for a, b in itertools.permutations(("actions", "robot.data.joint_pos_limits[i]"))),
            *(f"for row in {stream}: row[2]" for stream in (
                "list(actions)", "tuple(actions)", "sorted(actions)", "reversed(actions)", "iter(actions)", "actions.tolist()",
                "actions.unbind(0)", "torch.unbind(actions)", "torch.unbind(input=actions)", "np.asarray(actions)", "actions.squeeze()",
            )),
            "pairs = zip(ids, list(actions))\nfor i, row in pairs: row[2]", 'for i, row in enumerate(episode.data["actions"]): fixed = row[2]',
            'r = "arm"\nrobot.body_names.index(r)', 'obs[f"{side}_joint_pos"][:, 2]', 'robot.body_names.index(f"arm")',
            "q[3]", "kp[5]", "size = 6", "q = other\nq[-1]", "values[6:7]", "actions[limits][2]",
            'body_indices = {"arm": 0}\nbody_indices["arm"]', "x = torch.clone(q)\nx[3]",
            'frames = {"arm": robot.bodies[0]}\nframes["arm"]', "x = copy.copy(actions)\nx[3]", "actions[7]", "q[3]['k']",
            "x = r.joint_pos\ny = x\ny[-1]", "a = body_pose_w\na[:, 2, :3]",
            *(f"x = arm.data.joint_pos.torch.{op}()\nx[:, 2]" for op in ("clone", "detach", "copy")),
            "r.right_arm", '"joint" + ("" + str(i))', 'body_ids = {**robot.body_ids}\nbody_ids["arm"]', 'link_names.index("arm")',
            "actions = data\nrow = actions[i]\nrow[2]", "actions[:, :-1]", "with actions as x: x[3]",
            'ids = {**robot.body_ids}\nids["arm"]', 'robot.body_ids["arm"]',
            'body_ids = {"arm": 1}\nbody_ids["arm"]', 'root = "arm"\nroot in robot.body_names', 'side + "_arm"',
            'ids = robot.body_ids\nd = {**ids}\nd["arm"]', 'bodies = {"arm": robot.bodies[0]}\nbodies["arm"]', 'f"link_{i}"',
            'bodies = {}\nfor b in robot.bodies: bodies[b.name] = b\nbodies["arm"]',
            'f"LeftArm/{key}"', "actions[0][1]", 'bodies = cfg["bodies"]\nbodies = {"arm": 0}\nbodies["arm"]',
            'body_by_name = {b.name: b}\nbody_by_name["arm"]', 'body_ids = {"arm": 1}\nids = body_ids\nids["arm"]',
            '("a" + ("b" + "joint")) + str(i)', 'prefix + "joint" + str(i)', '"abc_joint1"',
            """robot.body_names.index(f"{'arm'}")""", 's=robot.body_names\ns.index("arm")',
            "row = arm.data.body_pose_w.torch[env_id]\nrow[2, :3]", 'x = obs.get(f"{side}_joint_pos")\nx[3]',
            "x = actions\nx: list\nx[2]", "x = actions\n(lambda: x[2])()\nx = []",
            'body_names = cfg.get("body_names", [])\nbody_names.index("arm")', 'robot.body_names.index("arm")',
            'robot.body_names.index("arm" if use_root else other)', 'robot.find_bodies(["arm"])',
            "row = arm.data.joint_pos_limits.torch[env_id]\nrow[2, 0]", '"arm" in robot.body_names',
            "(x := actions)\nx[3]", "actions = get_actions()\nx = actions\nx[:, 2]", 'robot.find_bodies(name_keys=["arm"])',
            "x, y = actions, other\nx[:, 2]", 'SceneEntityCfg("x", body_names=["arm"])', "v = actions\ndef f(): return v[3]",
            "[x[1] for x in actions]", "x = actions\n[x for x in rows]\nx[1]", "for x in actions: x[0]",
            "v = actions\nrow = v[i]\nrow[2]", "x = actions\nlambda x: x\nx[2]", "for x in (q, kp): x[3]",
            "class C:\n def f(self): return x[3]\nx = actions", "q = other\nv = q\nv[3]", "x = actions if flag else q\nx[1]",
            "joint_pos_limits[:, 1, :]", "joint_vel[:, :3]", "actions[0, 2]['x']",
            "x = actions\nif replace: x = other\nelse: y = x[1]", "x = actions\nif replace: x = other\ny = x[1]",
            "x = actions\nx, y = other, x\ny[:, 2]", "x = actions if flag else actions.shape\nx[2]",
            "keys = ['arm']\nfor k in keys: robot.find_bodies(k)", "keys = ['arm']\nrobot.find_bodies(keys)",
            "keys = ['arm']\nrobot.find_bodies(keys[0])", "for pair in enumerate(actions): pair[1][2]",
            *(f"data = joint_pos_limits{change}\ndata[:, 1]" for change in (
                "\nfor actions in batches: data = actions", " if limited else actions", "\ntry: data = actions\nfinally: cleanup()")),
            *(f"body = {{'arm': 1}}\nidx = {lookup}\nrobot.data.body_pos_w[:, idx, :]" for lookup in ("body['arm']", "body.get('arm')")),
            "body = {'arm': 1}\nrobot.data.body_pos_w[:, body.get('arm'), :]",
            "data = actions\ntry: data = labels\nfinally: data = actions if flag else labels\ndata[:, 2]",
            "body_names = ['arm', 'tool']\nbody_names.index('arm')", "body = {'arm': 1}\nkey = 'arm'\nidx = body[key]\nbody_pos_w[:, idx, :]",
            "[row[2] for i, row in zip(range(len(actions)), actions)]", "pairs = zip(ids, actions)\n[row[2] for i, row in pairs]",
            *(f"def selected({param}): return values[:, 2]" for param in ("values=actions", "*, values=actions", "values=actions, /")),
            *(f"from {mod} import {fn}\nvalues = {fn}(actions)\nvalues[:, 2]" for mod, fn in (("copy", "copy"), ("torch", "clone"))),
            *(f"values = actions\nfor other in others: values = other\n{end}values[:, 2]" for end in ("", "else: ")),
            *(f"values = actions\ntry: values = others['alternate']\n{end}: values[:, 2]"
              for end in ("except KeyError", "except* KeyError", "finally")),
            "values=actions\ntry: load()\nexcept ValueError: values=other\nelse: values[:, 2]",
            *(f"body = {{'arm': 1}}\nrobot.data.body_pos_w[:, body['arm']{tail}]" for tail in ("", ", :")),
            "pair = (actions, aux)\nvalues, other = pair\nvalues[:, 2]", "pair = (aux, actions)\nsaved = pair\nother, values = saved\nvalues[:, 2]",
            "values = actions\npairs = zip(ids, values)\nvalues = labels\nfor i, row in pairs: row[2]",
            *(f"values = actions.{op}\nvalues[:, 2]" for op in (
                "reshape(batch, width)", "astype(float)", "numpy().copy()", "to('cpu').clone()", "view(-1, width)", "float()", "to('cpu')")),
            "bodies = load()\nids = bodies\nids['arm']", "bodies, other = {'arm': 1}, None\nbodies['arm']",
            "pair = (None, {'arm': 1})\nother, body_ids = pair\nbody_ids['arm']", "v = actions\nvalues = v.numpy().copy()\nvalues[:, 2]",
            "joint_pos_limits = joint_pos_bounds\njoint_pos_limits[:, 2, :]", "v = actions\nfor row in reversed(v): row[2]",
            "v = actions.cpu().numpy()\nv[:, 2]", "for i, row in enumerate(actions.float()): row[2]",
            "values = robot.data.joint_pos.torch.cpu()\nvalues[:, 2]", "it = torch.unbind(actions)\nfor row in it: row[2]",
            "row = joint_pos_limits[i]\nrow[2]", "limits = actions\nlimits[:, 1]",
            *(f"lower = joint_pos_limits[{axes}, 0]\nlower[:, 2]" for axes in ("...", ":, :")),
            "bounds = joint_pos_limits[i, 2]\nbounds[0]", "bounds = joint_pos_limits[i][-2]\nbounds[1]",
            "pair = (actions, labels)\nvalues = pair[0]\nvalues[:, 2]", "pair = (actions, labels)\npair[-2][:, 2]",
            "bounds = joint_pos_limits[i, j] if limited else actions[i]\nbounds[0]",
            "robot.body_names.index('arm'.strip())", "robot.body_names.index('arm' + '')", "name = ' arm '.strip()\nrobot.body_names.index(name)",
            "match x:\n case 1: pair = None\n case _: pair = (actions, labels)\nif pair is not None: pair[0][:, 2]",
            "match x:\n case 1: v = joint_pos_limits[i]\n case _: v = body_pose_w\nv[:, 1]",
            "match x:\n case 1: v = (labels,)\n case _: v = body_pose_w\nrow = v[i]\nrow[2, :3]",
            "def f(samples):\n for body_pose_w in samples: body_pose_w[2, :3]\nf(robot.data.body_pose_w)",
            "match x:\n case 1: v = (labels,)\n case _: v = joint_pos_limits\nlower = v[..., 0]\nlower[:, 2]",
            "v = labels\ndef f(): yield v[:, 2]\nit = f()\nv = actions\nnext(it)", "values = actions\ndef f(saved=values): return saved[:, 2]\nvalues = labels\nf()",
            "values = actions\nf = lambda saved=values: saved[:, 2]\nvalues = labels\nf()",
            "v = actions\nif enabled:\n def f(): return v[:, 2]\n result = f()\nv = labels",
            *(f"{start}:\n def f(): return v[:, 2]\n v = actions\n f(){end}"
              for start, end in (("with ctx", ""), ("if c", ""), ("for x in xs", ""), ("while c", ""), ("try", "\nfinally: pass"))),
            "match x:\n case _ if (v := actions) is None: pass\n case _: v[:, 2]", "match x:\n case _: f = lambda: v[:, 2]\nv = actions\nf()",
            "item, other = actions\nitem[2]", "*rest, item = obs, labels, actions\nitem[:, 2]", "head, *rest = actions\nrest[i][2]", "head, *rest = actions\nrest[0]",
            "v = actions\ndef f(): yield v[:, 2]\nit = f()\nnext(it)\nv = labels",
            "head, *rest = actions[:, :]\nrest[0][2]", "head, *rest = obs, actions, labels\nrest[0][:, 2]",
            "data = actions\nmatch choice:\n case 1: data = labels\n case _: pass\ndata[:, 2]", "def outer():\n class C:\n  def f(self): return x[3]\n x = actions",
            "import copy\nv = copy.deepcopy(actions)\nv[:, 2]", "v = actions.contiguous()\nv[:, 2]",
        ):
            self.assertTrue(scan("scripts/test.py", source), source)

    def test_allowed_lookups(self):
        for source in (
            "joint_pos_limits[..., 0][:, j]", "joint_pos_limits[:, :, 0][0, j]",
            "body_pose_w[:][0, :, :3]", *(f"poses = body_pose_w[{s}]\nposes[0, :, :3]" for s in (":", "...")),
            "f(num_envs=2 if n == 6 else 1)", "box = {'data': actions.shape}\nx = box.get('data', actions)\nx[0]",
            "rows = 0\nactions[rows, 2][j]", "actions = {'policy': data.shape}\nv = actions['policy']\nv[0]",
            "import runpy\nload = print\ndef setup():\n global load\n load = runpy.run_path\nsaved = load\nsaved('check_yam_a.py')",
            "from simscale.sysid import task_settings as ts\nkeys = list(ts.TASKS)\nkeys.pop()",
            *(f"d = {{'actions': actions.shape}}\nv = labels.shape\nfor _ in range(2):\n v[0]\n v = {lookup}"
              for lookup in ("d['actions']", "d.get('actions')")),
            "d = {'actions': actions.shape}\nv = d['actions']\nv[0]",
            "import runpy\nload = print\ndef setup():\n global load\n load = runpy.run_path\nload('check_yam_a.py')",
            *(f"v = labels\nfor i in range(2):\n v[:, 2]\n {step}" for step in (
                "v = actions\n break", "if flag:\n  v = actions\n  break", "v = labels", "v = model(actions)",
                "v = actions\n v, = (labels,)", "v = actions\n v, = (obj.labels,)")),
            "def take(a, v, z): return v[:, 2]\ntake(*(labels, labels), actions)",
            "batch = {'policy': labels}\nother = batch.copy()\nother['policy'] = actions\nbatch['policy'][:, 2]",
            "batch = {'policy': actions}\nbatch['policy'] = labels\nbatch['policy'][:, 2]",
            "v = labels\nfor item in stream:\n *v, = (v,)", "x, y = a, b\nwhile flag:\n x, *y = y, x",
            "batch = {}\nwhile flag:\n batch['self'] = batch", "v = labels\nwhile flag:\n v = (v,)",
            "v = actions\ndef take(): return v[:, 2]\ndef label(): return take.__name__\nlabel()\nv = labels\ntake()",
            "batch = {'policy': actions}\nv = labels\nfor i in range(2):\n v[:, 2]\n batch['policy'] = labels\n v = batch['policy']",
            "v = labels\nfor i in range(2):\n v[:, 2]\n v = actions\n pair = (labels,)\n v, = pair",
            "pair = (labels,)\nv = labels\nfor i in range(2):\n v[:, 2]\n v = actions\n v, = pair", "v = w = labels\nfor i in range(2):\n v[:, 2]\n v = w\n w = actions",
            *(f"v = labels\nfor i in {stream}:\n v[:, 2]\n v = actions" for stream in ("range(1)", "range(3, 4)", "(0,)")),
            "import runpy\nrunpy.run_path('scripts/checks/check_yam_tools/helper.py')",
            "actions[0][2][j]", "actions[0, 2][j]", "actions[0, 2, j]", "state_history[env][3][j]", "actions[0][j]",
            *(f"cfg = {{'body': {value}}}\nbody = cfg['body']\nbody['arm']" for value in ("options", "{'arm': [1, 2]}")),
            'f"{prefix}/sensor" + str(i)', "cfg.body['arm']", "cfg.body.get('arm')",
            "pair = (actions, labels)\nrow = pair[1][i]\nrow[2]", "batch = {'policy': labels}\nrow = batch['policy'][i]\nrow[2]",
            "batch = {'policy': actions, 'other': labels}\nv = batch['other']\nv[:, 2]",
            "def take(values): return values[:, 2]\ntake(labels)", "v = actions\ndef f(): return v[2]\nf = print\nf()\nv = labels",
            "class Data: pass\nobj = Data()\nobj.values = labels\nobj.values[:, 2]",
            "class Robot:\n ROOT = 'tool'\n @classmethod\n def idx(cls, robot): return robot.body_names.index(cls.ROOT)",
            *(f"name = 'farm'\nrobot.body_names.index(name.{method}())" for method in ("lower", "strip")),
            "__import__('scripts.checks.sub', fromlist=['check_yam_probe'])", "load = __import__\nload('scripts.checks.sub', {}, {}, ('check_yam_probe',))",
            "from scripts.checks.sub.check_yam_probe import marker", "import runpy\nrunpy.run_path('scripts/checks/sub/check_yam_probe.py')",
            "head, *rest = actions[:n, :]\nrest[0]", "rows = actions[::step, :]\nhead, *rest = rows\nrest[0]",
            *(f"v = actions\ndef f(): return v[:, 2]\n{stmt}\nf()\nv = None"
              for stmt in ("from builtins import print as f", "class f: pass")),
            "keys = sorted(['tool', 'arm'])\nrobot.body_names.index(keys[1])",
            "v = actions\ndef check(): return v[:, 2]\ndef run(check): check()\nrun(report)\nv = labels",
            "def even(n): return n == 0 or odd(n - 1)\ndef odd(n): return n != 0 and even(n - 1)\neven(2)",
            "for pair in zip(actions, obs): pair[1]", "for pair in enumerate(actions): pair[0]",
            "data = actions\ntry: data = labels\nfinally: cleanup()\ndata[2]",
            "f(num_envs=sum(n for n in range(6)))", "fn(num_envs=(n := 6))", "f(num_envs=6, figsize=(12, 7))",
            "joint_pos_limits = bounds\njoint_pos_limits[:, joint, 0]", "dims = actions[rows, :].shape\ndims[0]",
            "ids=cfg\nbody_pos_w[:,ids['arm']]", "cfg={'arm':1}\nids=cfg\nidx=ids['arm']\nbody_pos_w[:,idx]",
            "limits = None\nif c: limits = robot.data.joint_pos_limits\nlimits[:, j, 1]",
            *(f"import copy\nbase = {{'arm': 1}}\nbody = {expr}\nbody['arm']" for expr in ("base.copy()", "dict(base)", "copy.deepcopy(base)", "{**base}")),
            "body = dict(arm=1)\nbody['arm']", "body = {'arm': 1}.copy()\nbody['arm']",
            'body = {"arm": 1}\nbody["arm"]', "dims = None\nif c: dims = actions.shape\ndims[0]",
            "body_pos_w[:, robots[i].cfg['arm'], :]", "body_pos_w[:, get_robot().cfg['arm'], :]",
            "robot.data.body_pos_w[:, cfg[\"arm\"]]", 'robot.find_bodies(cfg["arm"])',
            "model.eval()", 'from importlib import import_module as load\nload("math")\nnp.load(path)', 'importlib.import_module("my_check_yam_tools")',
            "robot.data.body_pos_w[:, cfg.get(\"arm\")]", '"arm"', 'body_cfg = {"arm": robot.body_names}\nbody_cfg["arm"]',
            "cfg={\"arm\":1}\nidx=cfg[\"arm\"]\nrobot.data.body_pos_w[:,idx,:]", "d = {k: q}\nd[0]", "v[3:7]",
            '"xjoint1"', "q.shape[0]", "actions[:, j][:, None]", "actions[0, :][:]",
            'body_key = "arm"\nbody_key in cfg', 'b = cfg["body"]\nb["arm"]',
            'nobody("arm")', "robot.body_names.index('farm'.strip())", "counts = {key: actions.shape[0]}\ncounts[0]",
            'cfg["body"]["arm"]', "joint_pos_limits[:, joint, 0]", "q[()]",
            *(f'body_sensor_ids = cfg{key}\nbody_sensor_ids["arm"]' for key in ('.get("sensor_ids", {})', '["sensor_ids"]')),
            *(f"import numpy as np\nclass Mod:\n from importlib import import_module as load\n{use}"
              for use in ("def read(path):\n import numpy as np\n return np.load(path)", "np.load(path)",
                          "def unrelated(np): return np\nnp.load(path)", "def unrelated(): np = None\nnp.load(path)")),
            'body_cfg = {"arm": 1}\nbody_cfg["arm"]', 'cfg.get("body", {}).get("arm")', '{"arm": "key"}',
            "class C:\n def f(self):\n  from runpy import run_path as load\nobj.load(path)",
            *(f'cfg = {{"body": {{"arm": 1}}}}\nbody = cfg{key}\nbody["arm"]' for key in ('.get("body", {})', '["body"]')),
            "body_pose_w[:, i, 3:7]", "actions[0, i]", "body_pos.shape[0][1]",
            "[x for x in actions]\nx[1]", "x = actions\nx = list()\nx[2]", "load = il.import_module\nload('math')",
            "x = actions\ndef f(x): return x[2]", "def f(): x = actions\ndef g(): x[2]",
            "pair = (actions, labels)\nvalues, other = pair\nother[:, 2]",
            "pairs = zip(ids, actions)\nfor i, row in pairs: i[2]", "pair = (actions, labels)\npair[-1][:, 2]",
            "keys = ['arm', 'tool']\nrobot.body_names.index(keys[1])", "cfg = load()\nc = cfg\nidx = c['arm']\nbody_pos_w[:, idx]",
            "lower = joint_pos_limits[..., 0]\nlower[i]", "head, *rest = actions, labels, obs\nrest[0][:, 2]",
            *(f"bounds = joint_pos_limits[{axes}, :]\nbounds[:, j, 1]" for axes in ("...", ":, :")),
            "body, other = {'arm': 1}, None\nbody['arm']", "pair = (None, {'arm': 1})\nother, cfg = pair\ncfg['arm']",
            "values = summary(actions)\nvalues[:, 2]", "for row in reversed(labels): row[2]", "values = labels.to('cpu').clone()\nvalues[:, 2]",
            "values = labels.astype(float)\nvalues[:, 2]", "bounds = joint_pos_limits[i, j]\nbounds[0]",
            "bounds = joint_pos_limits[i, j]\nsaved = bounds\nsaved[-1]", "robot.body_names.index('arm' + 's')",
            "match x:\n case 1:\n  v = labels\n  def f(): return v[:, 2]\n case _:\n  v = actions\n  def f(): pass\nf()",
            "values = labels\ndef f(saved=values): return saved[:, 2]\nvalues = actions\nf()", "values = actions\ndef f(): return values[:, 2]\nvalues = labels\nf()",
            "v = labels\nif enabled:\n def f(): return v[:, 2]\n result = f()\nv = actions",
            *(f"{prefix}body_pos_w, _ = {v}\nbody_pos_w[0, :, :3]" for prefix, v in (("", "get_poses()"), ("result = get_poses()\n", "result"))),
            *(f"{prefix}joint_pos_limits, _ = {v}\njoint_pos_limits[0, :, 1]"
              for prefix, v in (("", "get_limits()"), ("result = get_limits()\n", "result"))),
            *(f"n, _ = actions.shape{key}\ntorch.arange(n)[1:]" for key in ("", "[:2]")),
            "for body_pose_w, _ in get_batches(robot.data.body_pose_w): body_pose_w[0, :, :3]",
            "match x:\n case 1: v = (labels,)\n case _: v = joint_pos_limits\nbounds = v[i, j]\nbounds[0]",
            "for body_pose_w, _ in get_batches(): body_pose_w[0, :, :3]", "for joint_pos_limits, _ in get_batches(): joint_pos_limits[0, :, 1]",
            *(f"match x:\n case 1: pair = {empty}\n case _: pair = (robot.data.body_pose_w,)\n"
              "if pair:\n body_pose_w = pair[0]\n body_pose_w[0, :, :3]" for empty in ("()", "None")),
            "bounds = joint_pos_limits[i, j] if enabled else None\nif bounds is not None: bounds[0]",
            *("match x:\n case 1: v = actions\n case _:\n  v = labels\n  f = lambda: v[:, 2]\n  f()" + tail
              for tail in ("", "\nfor y in ys: pass", "\nif c: pass", "\ntry: pass\nfinally: pass", "\nmatch c:\n case _: pass")),
            *(f"v = actions\nmatch x:\n case {p} if (v := labels) is None: pass\n case _: v[:, 2]" for p in ("_", "_ as y")),
            "item, other = labels\nitem[2]", "*rest, item = obs, actions, labels\nitem[:, 2]", "head, *rest = actions[:, :]\nrest[0]",
            "v = actions\ndef f(): yield v[:, 2]\nit = f()\nv = labels\nnext(it)",
            "data = actions\nmatch choice:\n case 1: data = labels\n case _: data = obs\ndata[:, 2]",
            "import copy\nv = copy.deepcopy(labels)\nv[:, 2]", "v = labels.contiguous()\nv[:, 2]",
        ):
            self.assertFalse(scan("scripts/test.py", source), source)

    def test_saved_loaders(self):
        path = "simscale/robot/robot.py"
        call = "getattr({}, 'run_' + 'path')('scripts/checks/check_yam_demos.py')"
        define = "def f(): " + call.format("runner")
        load, reset = "runner, _ = runpy, None", "runner, _ = logging, None"
        for source in (
            *(f"if c:\n {load}\n {define}\n {use}\n {reset}"
              for use in ("def g(x=f()): pass", "pair = (f, None)\n pair[0]()", "def g(): f()\n g()")),
            f"{reset}\nif c:\n {define}\n{load}\nf()", f"if c:\n {reset}\n {define}\n f()\n {load}\n def g(): f()\n g()",
            f"{load}\ndef f(n): return g(n - 1) if n else {call.format('runner')}\ndef g(n): return f(n)\ng(1)\n{reset}",
            f"{load}\n{define}\ndef g(): f()\ndef h(): g()\nh()\n{reset}", f"{load}\ndef g(): f()\n{define}\ng()\n{reset}",
            f"{reset}\n{define}\nf()\n{load}\ndef g(): f()\ng()", f"{load}\nwith ctx:\n {define}\n f()\n{reset}",
            f"match x:\n case _:\n  {define}\n  {load}\n  f()",
            f"runner = runpy\ndef f(saved=runner): {call.format('saved')}\nrunner = logging\nf()",
            f"match x:\n case 1: pair = ()\n case _: pair = (runpy,)\nif pair:\n runner = pair[0]\n {call.format('runner')}",
            f"pair = None, runpy\n{call.format('pair[1]')}",
            *(f"{start}:\n {define}\n runner, other = runpy, None\n f(){end}"
              for start, end in (("with ctx", ""), ("if c", ""), ("for x in xs", ""), ("while c", ""), ("try", "\nfinally: pass"))),
            *(f"runner, other = runpy, None\nif enabled:\n {define}\n {use}\n{pad}runner, other = logging, None"
              for use, pad in (("if skip: pass\n else: f()", " "), ("f()", ""), ("f()", " "))),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, "indirect loader"):
                scan(path, "import runpy, logging\n" + source)
        safe = f"{reset}\n{define}\ndef g(): f()\ng()"
        self.assertFalse(scan(path, "import runpy, logging\n" + safe))
        self.assertFalse(scan(path, f"import runpy, logging\npair = logging, runpy\n{call.format('pair[0]')}"))

    def test_limit_slice_locations(self):
        for suffix in ("", ", ...", ", None"):
            self.assertEqual(scan("scripts/test.py", f"joint_pos_limits[..., torch.tensor(0)][:, 2{suffix}]"), [1])
        self.assertEqual(scan("scripts/test.py", "import numpy as n\njoint_pos_limits[..., n.array([0])][:, 2, :]"), [2])
        self.assertEqual(scan("scripts/test.py", "joint_pos_limits[i, :, ...][2, :]"), [1])
        self.assertFalse(scan("scripts/test.py", "joint_pos_limits[i, :, ...][:, 0]"))
        for selector, named in itertools.product(("[0]", "(0,)", "[i for i in sides]", "torch.tensor([0])", "np.array([0])"), (False, True)):
            limits = f"chosen = {selector}\njoint_pos_limits[..., chosen]" if named else f"joint_pos_limits[..., {selector}]"
            for tail in ("[:, 2, :]", "[:, 2]"):
                self.assertEqual(scan("scripts/test.py", limits + tail), [len(limits.splitlines())])
            self.assertFalse(scan("scripts/test.py", limits + "[:, j, 0]"))
        for batch in ("i", ":"):
            self.assertEqual(scan("scripts/test.py", f"bounds = joint_pos_limits[{batch}, :2, :]\nbounds[:, 0]"), [1])
        self.assertEqual(scan("scripts/test.py", "bounds = joint_pos_limits[:, :6]\nbounds[..., 1]"), [1])

    def test_module_bindings(self):
        call = "getattr(runner, 'run_' + 'path')('scripts/checks/check_yam_demos.py')"
        for source in (
            f"runner, other = runpy, None\n{call}", f"pair = (runpy, None)\nrunner = pair[0]\n{call}",
            f"pair = (None, runpy)\nother, runner = pair\n{call}",
            f"import importlib\ndef run(runner=importlib.import_module('runpy')): {call}\nrun()",
            f"def run(runner=runpy): {call}\nrun()", f"def run(*, runner=runpy): {call}\nrun()",
        ):
            line = source.partition(call)[0].count("\n") + 2
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, rf"simscale/robot/robot\.py:{line} indirect loader"):
                scan("simscale/robot/robot.py", "import runpy\n" + source)
        self.assertFalse(scan("scripts/test.py", f"def run(runner=logger): {call}\nrun()"))
        with self.assertRaisesRegex(AssertionError, "scripts/test.py:2 indirect loader"):
            scan("scripts/test.py", "import runpy\nload = getattr(runpy, '__dict__')['run_path']\nload(path)")

    def test_indirect_module_loads(self):
        for source in (
            "import runpy\ndef invoke(q):\n runner = q\n getattr(runner, 'run_' + 'path')('check_yam_a.py')\ninvoke(runpy)",
            "import runpy\nload = print\ndef setup():\n global load\n load = runpy.run_path\nsetup()\nsaved = load\nsaved('check_yam_a.py')",
            *(f"import runpy, threading\nload = print\ndef setup():\n global load\n load = runpy.run_path\n{call}\nload('check_yam_a.py')"
              for call in ("setup()", "threading.Thread(target=setup).run()", "class C:\n def go(self): setup()\nC().go()")),
            "def f():\n import runpy\n load = print\n def setup():\n  nonlocal load\n  load = runpy.run_path\n setup()\n load('check_yam_a.py')\nf()",
            "import runpy\ndef start(runpy=runpy):\n getattr(runpy, 'run_' + 'path')('check_yam_a.py')\nstart()",
            "import runpy\nload = print\nclass C:\n def __init__(self):\n  global load\n  load = runpy.run_path\nC()\nload('check_yam_a.py')",
            "import runpy\nload = print\ndef run(fn): fn()\n@run\ndef setup():\n global load\n load = runpy.run_path\nload('check_yam_a.py')",
            "launch = print\nfor _ in range(2):\n launch('check_yam_a.py')\n from runpy import run_path as launch",
            *(f"import runpy\nlaunch = print\nfor _ in range(2):\n launch('check_yam_a.py')\n launch = {fn}" for fn in ("runpy.run_path", "getattr(runpy, 'run_path')")),
            "import runpy\ndef start(run_path):\n launch = getattr(runpy, 'run_path')\n launch('scripts/checks/check_yam_a.py')",
            "import runpy\ndef run(launch):\n launch = runpy.run_path\n launch('scripts/checks/check_yam_a.py')",
            "import pkgutil\npkgutil.resolve_name('scripts.checks.check_yam_a.fn')", "importlib.import_module('scripts.checks.check_yam_a.missing')",
            "import runpy, types\nfrom operator import attrgetter\nns = types.SimpleNamespace(r=runpy)\nattrgetter('r.run_path')(ns)('check_yam_a.py')",
            "import runpy\nfrom operator import attrgetter\nattrgetter('run_' + 'path')(runpy)('check_yam_a.py')",
            *(f"import runpy\nrunpy.run_path({path!r})" for path in (b"scripts/checks/check_yam_a.py", "scripts/checks//check_yam_probe.py")),
            "import runpy\nfrom operator import attrgetter\nattrgetter('run_path')(runpy)('scripts/checks/check_yam_probe.py')",
            "import runpy\nregistry = {'runner': runpy}\ngetattr(registry['runner'], 'run_' + 'path')('scripts/checks/check_yam_probe.py')",
            *(f"import importlib\nrunner{annotation} = importlib.import_module('runpy')\n"
              "getattr(runner, 'run_' + 'path')('scripts/checks/check_yam_demos.py')" for annotation in ("", ": object")),
            "import importlib.machinery as m\ngetattr(m, 'Source' + 'FileLoader')('mod', 'scripts/checks/check_yam_demos.py')",
            "import importlib.util as util\ngetattr(util, 'spec_' + 'from_file_location')('mod', 'scripts/checks/check_yam_demos.py')",
            "from importlib import import_module\nrunner = import_module(name='runpy')\ngetattr(runner, 'run_' + 'path')(path)",
        ):
            with self.subTest(source=source), self.assertRaises(AssertionError):
                scan("simscale/robot/spec.py", source)

    def test_loads_even_in_pending(self):
        fallback = "from contextlib import suppress\nfrom runpy import run_path as launch\nwith suppress(ImportError):\n from optional_backend import launch"
        self.assertRaisesRegex(AssertionError, "unreviewed", scan, NUMERICS, fallback + "\nlaunch('scripts/checks/check_yam_demos.py')", ())
        self.assertRaisesRegex(AssertionError, "unreviewed", scan_sources,
                               {"scripts/shim.py": fallback, "scripts/caller.py": "from scripts.shim import launch\nlaunch('check_yam_a.py')"})
        self.assertRaises(AssertionError, scan, "simscale/evaluation/__init__.py", 'from runpy import run_path as run\nfrom .. import evaluation as m\nm.run("check_yam_a.py")')
        for source in ('import runpy\nfrom builtins import getattr as get\nget(runpy, "run_path")("check_yam_a.py")',
                       "f(il.import_module)", "from . import check_yam_a",
                       "if dry: from builtins import print as __import__\n__import__('scripts.checks.check_yam_probe')",
                       "__builtins__['__import__'](t)", "loader.exec_module(m)",
                       'from runpy import run_path as run\nfrom .. import evaluation as ev\nev.yam_policy_wrapper.run("check_yam_a.py")',
                       "import importlib as load\nload = load.import_module\nload('scripts.checks.check_yam_demos')",
                       *(f"class Mod:\n from importlib import import_module as load\n{call}('check_yam_demos')"
                         for call in ("Mod.load", " load", " f = load\nMod.f", "Mod().load", "A = Mod\nA.load", "m = Mod()\nm.load",
                                      "def f(): import math as m\nm = Mod\nm.load", "import math as m\ndef f(m): m.load", "import x\ndef f(x):\n def g(): x.load",
                                      " def f(self): self.load", " @classmethod\n def f(cls): cls.load", "class B(Mod): pass\nB.load")),
                       'from runpy import run_path as run\nfrom .yam_policy_wrapper import run as r\nr("check_yam_a.py")',
                       "class C:\n if x: from runpy import run_path as load\nC.load(path)", "from ..checks import check_yam_a",
                       *(f'from runpy import run_path as run\n{owner}.run("check_yam_a.py")'
                         for owner in ('import sys\nsys.modules["simscale.evaluation.yam_policy_wrapper"]', "import sys\nsys.modules[__name__]",
                                       "import simscale.evaluation.yam_policy_wrapper as m\nm", "from . import yam_policy_wrapper as m\nm",
                                       "from simscale.evaluation import yam_policy_wrapper as m\nm", "import __main__ as mod\nmod")),
                       "class C:\n class D:\n  from runpy import run_path as load\nC.D.load(path)",
                       "exec('import check_yam_a')", "import scripts.checks.check_yam_a as c",
                       "create_policy(config={})", "import_module('check_' + 'yam_a')",
                       "import importlib\nload = vars(importlib)['import_module']\nload('check_yam_demos')",
                       "from simscale.evaluation.worker import _factory\n_factory('scripts.checks.check_yam_demos:export_files')",
                       "importlib.__dict__['import_module']('scripts.checks.check_yam_a')", "spec_from_file_location('ok', path)",
                       "getattr(importlib, 'import_' + 'module')(target)", "eval(\"__import__('check_yam_a')\")",
                       "if X:\n def f(): load(target)\nfrom importlib import import_module as load",
                       "from importlib import import_module as f\nif dry: from builtins import print as f\nf(target)",
                       "f = lambda: load('check_yam_demos')\nfrom importlib import import_module as load\nf()",
                       "from importlib import import_module as load\ndef f(load=load): return load('check_yam_demos')",
                       "getattr(il, 'import_module')(target)", "pkgutil.resolve_name('check_yam_a:main')",
                       "def f(): load(target)\nfrom importlib import import_module as load\nf()", "__import__('checks', {}, {}, names)",
                       'load, other = importlib.import_module, print\nload("scripts.checks.check_yam_a")',
                       "load = importlib.import_module\nif dry: load = print\nload(target)",
                       "go = il.import_module\ngo = go(target)", "from runpy import run_module as r\nr('check_yam_a')",
                       "def f():\n load = importlib.import_module\n load(name)",
                       "import importlib as il\nil.import_module('.check_yam_a', 'checks')", "p = partial(il.import_module)\np(target)",
                       'import runpy\nrunpy._run_module_as_main("scripts.checks.check_yam_demos")',
                       'wrapper.create_policy(config={"model":"scripts.checks.check_yam_demos:export_files"})',
                       "from runpy import run_path as run\nrun('checks/check_yam_a.py')",
                       "f = getattr(il, 'import_module')\nf(target)", "__import__('scripts.checks', fromlist=['check_yam_probe'])",
                       "load = __import__\nload('checks', fromlist=['check_yam_a'])", "from importlib import import_module as read\ndef f(): read(x)",
                       "alias = il.import_module\nload = alias\nload(name)", "table = {'load': il.import_module}\ntable['load'](target)"):
            with self.assertRaises(AssertionError, msg=source):
                scan(WRAPPER, source, ())
        self.assertFalse(scan("scripts/test.py", "import helpers as check_yam_a\nfrom x import y as check_yam_b"))
        self.assertFalse(scan("scripts/test.py", "import_module('ok')\nsubprocess.run(['check_yam_a.py'])"))

    def test_finally_imports(self):
        path = "simscale/robot/spec.py"
        load = "from importlib import import_module as load"
        show = "from builtins import print as load"
        for before in ("load = print", show):
            with self.subTest(before=before), self.assertRaisesRegex(AssertionError, "unreviewed"):
                scan(path, f"{before}\ntry: pass\nfinally: {load}\nload('scripts.checks.check_yam_demos')")
        self.assertFalse(scan(path, f"{load}\ntry: pass\nfinally: {show}\nload('scripts.checks.check_yam_demos')"))

    def test_task_table_writes(self):
        path = "scripts/caller.py"
        sources = {SETTINGS: Path(SETTINGS).read_text()}

        def reject(source):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, "review the task table change"):
                scan_sources({**sources, path: source})

        for prefix in ("from simscale.sysid.task_settings import TASKS as table", "import simscale.sysid.task_settings as cfg\ntable = cfg.TASKS",
                       "from simscale.sysid import task_settings\ntable = task_settings.TASKS"):
            for write in ("table['pot'] = table['mug']", "table.update(extra)", "del table['pot']", "change = table.update\nchange(extra)"):
                reject(f"{prefix}\n{write}")
            self.assertNotIn(path, scan_sources({**sources, path: f"{prefix}\nentry = table['pot']"}))
        for start in ("", "TASKS = {}\n"):
            self.assertRaisesRegex(AssertionError, "review the task table change", scan, path, start + "from simscale.sysid.task_settings import *\nTASKS.clear()")
        prefix = "from simscale.sysid import task_settings as ts\ndef change(tasks): tasks['pot'] = ('x', input(), 'Config')\n"
        box = "from simscale.sysid import task_settings as ts\nbox = {'table': ts.TASKS, 'other': {}}\n"
        for operation in ("from copy import deepcopy\nmemo = {}\nclone = deepcopy(box, memo)\nclone.clear()",
                          "for _ in range(1): break\nelse: box.clear()", "assert True, box.clear()",
                          *(f"box.update(table={copy}['table'])" for copy in ("box.copy()", "dict(box)")),
                          "pairs = [('table', ts.TASKS)]\nbox = {}\nbox.update(pairs)",
                          "box = {}\nbox.update([('table', ts.TASKS)])", "box = dict((('table', ts.TASKS),))"):
            reject(box + operation + "\nbox['table']['pot'] = ('name', 'unchecked', 'cls')")
        loop = box + "previous = {}\nfor i in range(2):\n previous.clear()\n "
        for guard in ("False and box.clear()", "assert True, box.clear()", "box.clear() if flag else None",
                      "box.clear()\n box.update(table=ts.TASKS)", "def reset(): box.clear()", "for k in []: box.clear()"):
            reject(loop + guard + "\n previous = box['table']")
        for read in ("box['table']", "box.get('table')", "box.pop('table')"):
            reject(loop + f"previous, _ = {read}, box.clear()\n box.update(table=ts.TASKS)")
        self.assertNotIn(path, scan_sources({**sources, path: loop + "_, previous = box.clear(), box.get('table', {})"}))
        default = "box.get('missing', ts.TASKS).clear()"
        clone = box + "clone = box.copy()\n"
        for source in (clone + "clone.get('table').clear()", clone + "clone.clear()\nclone.get('other', ts.TASKS).clear()",
                       box + "box.clear()\ntry: assert False, box.update(table=ts.TASKS)\nexcept AssertionError: pass\nbox['table'].clear()",
                       box + "import contextlib\nbox.clear()\nwith contextlib.suppress(AssertionError): assert False, box.update(table=ts.TASKS)\nbox['table'].clear()",
                       box + "from contextlib import suppress\nctx = suppress(ValueError)\nwith ctx:\n int('bad')\n box.clear()\nbox['table'].clear()",
                       *(prefix + "f = dict if flag else list\n" + line for line in ("f([ts.TASKS])[0].clear()", "box = f([ts.TASKS])\nbox[0].clear()")),
                       *(box + f"key = {key}\n" + write for key in ("'table'", "'table' if flag else 'other'")
                         for write in ("box.pop(key).clear()", "box[key]['pot'] = ('a', input(), 'b')", "box.get(key).clear()", "x = box[key]\nx.clear()")),
                       prefix + "key = 't'\nbox = {key: ts.TASKS}\nbox['t'].clear()",
                       clone + "cfg = clone\ncfg['t'] = ts.TASKS\nclone['t'].clear()", box + "saved, _ = box.copy(), box.clear()\nsaved['table'].clear()",
                       box + "v = box.get('other', box.clear() or ts.TASKS)\nv.clear()",
                       box + "extra = {'table': {}} if flag else {}\nbox.update(extra)\nbox['table'].clear()",
                       *(box + f"box.clear()\nbox.update({arg})\nbox['table'].clear()" for arg in ("table=ts.TASKS", "{'table': ts.TASKS}")),
                       *(box + change + "\nbox.get('table', {}).update(extra)" for change in (
                           "flag and box.clear()", "box.pop('table') if flag else None")),
                       prefix + "dict.update(ts.TASKS, extra)", prefix + "box = dict(t=ts.TASKS)\nbox['t'].clear()",
                       box + "box.pop('table').clear()", box + "box.pop('table', box['table'].clear())",
                       box + "entry = box.pop('table')\nentry.clear()", prefix + "change(ts.TASKS)", prefix + "change(tasks=ts.TASKS)",
                       prefix + "extra = {'table': {}} if flag else {}\nbox = {**extra}\nbox.get('table', ts.TASKS).clear()",
                       box + "n = 0\nselected = 0 < n < len(box.pop('table'))\nbox.get('table', {}).clear()",
                       *(box + f"target = box if flag else {v}\ntarget.clear()\nbox.get('table', {{}}).clear()" for v in ("{}", "box.copy()")),
                       *(box + f"saved, _ = {read}, box.clear()\nsaved.update(extra)" for read in ("box['table']", "box.get('table')")),
                       *(box + f"{copy}.{read}('table').update(pot=('name', 'unchecked', 'cls'))"
                         for copy, read in itertools.product(("box.copy()", "dict(box)"), ("get", "pop"))),
                       *(box + f"other = {expr}\nother['table'].clear()" for expr in ("dict(**box)", "dict(box)", "{**box}")),
                       prefix + "box = {'table': {}}\nfor _ in xs:\n box.pop('table').clear()\n box = {'table': ts.TASKS}",
                       box + "class Fake:\n @staticmethod\n def deepcopy(x): return x.copy()\nclone = Fake.deepcopy(box)\nclone['table'].clear()",
                       *(box + f"from copy import deepcopy\nclone = deepcopy({args})\nclone['table'].clear()"
                         for args in ("box, {id(ts.TASKS): ts.TASKS}", "box, **{'memo': {id(ts.TASKS): ts.TASKS}}", "x=box, memo={id(ts.TASKS): ts.TASKS}")),
                       *(prefix + setup + "\ncfg = box\ncfg['t'] = ts.TASKS\nbox['t'].clear()" for setup in ("box = {}", "box = other = {}")),
                       prefix + "box = {'ta' + 'ble': ts.TASKS}\nbox.get('table').clear()", box + "box.get('table').clear()", box + "box.get('ta' + 'ble').clear()",
                       prefix + "{'table': ts.TASKS}.get('table').clear()", prefix + "box = {}\n" + default, prefix + "box = {'missing': {}}\nbox.clear()\n" + default):
            reject(source)
        for source in (prefix + "change(ts.TASKS.copy())", box + "box.get('other').clear()",
                       box + "box.clear()\ntry: assert True, box.update(table=ts.TASKS)\nexcept AssertionError: pass\nbox.get('table', {}).clear()",
                       box + "from copy import deepcopy\nmemo = {}\nclone = deepcopy(box, memo)\nclone['table'].clear()",
                       prefix + "f = tuple\nf([ts.TASKS.copy()])[0].clear()", prefix + "f = list\nf([ts.TASKS]).clear()",
                       box + "dict.update(box['other'], extra)", box + "box.pop('other').clear()",
                       box + "box.clear()\nbox.get('table', {}).update(extra)", box + "other = dict(box, table={})\nother['table'].clear()",
                       *(prefix + f"from copy import deepcopy\nclone = deepcopy(ts.TASKS, {memo})\nclone.clear()" for memo in ("{}", "memo=None")),
                       *(box + make + "\nclone['table'].clear()" for make in (
                           "from copy import deepcopy\nclone = deepcopy(box, **{'memo': None})", "from copy import deepcopy\nclone = deepcopy(x=box)",
                           "from copy import deepcopy\nclone = deepcopy(box)", "import copy as cp\nclone = cp.deepcopy(box)")),
                       box + "import copy\nclone = copy.deepcopy({'inner': box})\nv = clone['inner']\nv['table'].clear()",
                       box + "change = box['table'].update\nchange = print\nchange(extra)",
                       *(clone + f"{a}.clear()\n{b}.get('other', ts.TASKS).clear()" for a, b in (("clone", "box"), ("box", "clone"))),
                       *(prefix + "box = {'other': {}}\n" + read + "box.get('other', ts.TASKS).clear()"
                         for read in (*(f"box.{method}()\n" for method in ("keys", "items", "values", "copy")),
                                      "if box is not None: ", "if None is not box: ", "if None is not box is not other: ",
                                      "len(box)\n", "if box: ", "if 'other' in box: ", "alias = box\n", "alias: dict = box\n", "box['extra'] = 1\n", "label = 'box'\n")),
                       prefix + "box = {'missing': {}}\n" + default, "from simscale.datasets.hub import TASKS\nTASKS['pot'] = value"):
            self.assertNotIn(path, scan_sources({**sources, path: source}), source)
        with self.assertRaisesRegex(AssertionError, "review the task table change"):
            scan(path, "from simscale.sysid.task_settings import TASKS\ndef change(q):\n table = q\n table.clear()\nchange(TASKS)")

    def test_array_sources(self):
        path = "scripts/example.py"
        for expression in ("{v}[..., 2][mask]", "{v}[..., -1][mask]", "v = batch.get('policy')\nv[:, 2]",
                           *(f"{prefix}{{v}}[{key}, 2][mask]" for ids in ("[i for i in ids]", "[0, 2, 3]")
                             for prefix, key in (("", ids), (f"rows = {ids}\n", "rows"))),
                           "from copy import copy\nv = labels\nfor _ in range(2):\n result = v[:, 2]\n v = copy({v})",
                           "import copy as cp\nv = labels\nfor _ in range(2):\n result = v[:, 2]\n v = cp.copy({v})",
                           *(f"rows = [{expr} for r in {{v}}]\nfor row in rows: row[2]" for expr in ("r", "r.copy()", "2 * r", "2 * r.copy()", "-r.copy()", "f(r)", "torch.as_tensor(r)", "f(g(r))", "-r * 2", "abs(r[:])", "abs(r.mean(axis=0))")),
                           "for i, row in zip(ids, [x for x in {v}]): row[2]", "v = {v}.copy('C')\nv[:, 2]", "v = batch.get(0, {v})\nv[:, 2]",
                           "for row in [abs(r[:]) for r in {v}]: row[2]", "for row in [x for x in {v}]: row[2]", "v = {v}\nfor row in [x for x in v]: row[2]",
                           "from simscale.sysid.task_settings import TASKS\nbox = {{'v': {v} if flag else TASKS}}\nv = box.get('v')\nif flag: v[:, 2]",
                           "batch['policy'].copy()[:, 2]", "batch.get('policy').copy()[:, 2]",
                           *(f"v = np.asarray([x for x in {{v}}])\nv[{key}]" for key in ("2", ":, 2")),
                           "v = n.asarray({v})\nv[:, 2]", "v = np.asarray(a={v})\nv[:, 2]", "v = convert({v})\nv[:, 2]"):
            for name in ("actions", "labels"):
                source = ("import numpy as np\nimport numpy as n\nfrom numpy import asarray as convert\n"
                          f"batch = {{'policy': {name}}}\n{expression.format(v=name)}")
                self.assertEqual(bool(scan(path, source)), name == "actions", source)
        self.assertTrue(scan(path, "batch = {'policy': actions}\nbatch.get('policy')[:, 2]"))
        self.assertFalse(scan(path, "batch = {'policy': actions, 'meta': labels}\nbatch.get('meta')[:, 2]"))

    def test_binding_controls(self):
        path = "scripts/caller.py"
        load = "from importlib import import_module as load"
        for statement in ("if dry: from builtins import print as load", "def local():\n        from builtins import print as load"):
            with self.subTest(statement=statement), self.assertRaisesRegex(AssertionError, "unreviewed"):
                scan(path, f"{load}\ntry: pass\nfinally:\n    {statement}\nload('scripts.checks.check_yam_demos')")
        self.assertFalse(scan(path, "from simscale.sysid.task_settings import TASKS\ntable = TASKS.copy()\ntable.clear()"))
        self.assertFalse(scan(path, "from simscale.sysid.task_settings import TASKS as table\ntable = {}\ntable.clear()"))
        for key in ("policy", "meta"):
            self.assertEqual(bool(scan(path, f"batch = {{'meta': labels}}\nv = batch.get('{key}', actions)\nv[:, 2]")), key == "policy")
        for write in ("box = {'a': {}}\nactions = box.get('a')\nbox.get('a').update(never=data)",
                      "for _ in it: y = 0", "y = holder.x", "@fill\ndef g(): pass", "def fill():\n global actions\n actions = {'never': data}\nfill()",
                      *(f"{fn}()['actions']['never'] = data" for fn in ("globals", "locals", "vars", "import builtins\nbuiltins.globals", "from builtins import globals as g\ng")),
                      *(f"import sys\n{obj}['never'] = data" for obj in ("sys.modules[__name__].actions", "sys._getframe().f_globals['actions']")),
                      *(f"import __main__ as me\n{obj}['never'] = data" for obj in ("me.actions", "getattr(me, 'actions')")),
                      "from sys import modules\nmodules[__name__].__dict__['actions']['never'] = data",
                      "import importlib\nimportlib.import_module('scripts.caller').actions['never'] = data",
                      "actions = holder.data = {}\nholder.data.update(never=data)",
                      "actions.update({'never': data})", "actions[key] = data", "a = actions\na['never'] = data",
                      "def fill(): actions['never'] = data\nfill()", "h.d = actions\nh.d['never'] = data",
                      "actions |= {'never': data}", "box = [actions]\nbox[0].update(never=data)",
                      *(f"k = 'never'\ndef fill(d): d[k] = data\nfill({arg})" for arg in ("actions", "d=actions"))):
            self.assertTrue(scan(path, f"actions = {{}}\n{write}\nv = actions.get('never', labels.shape)\nv[2]"), write)
        self.assertTrue(scan(path, "def f():\n actions = {}\n def fill():\n  nonlocal actions\n  actions = {'never': data}\n"
                                   " fill()\n v = actions.get('never', labels.shape)\n return v[2]\nf()"))
        self.assertTrue(scan(path, "def fill(): globals()['actions']['never'] = data; return labels\nactions = {}\nv = actions.get('never', fill().shape)\nv[2]"))
        self.assertTrue(scan(path, "actions = {key: data}\nv = actions.get('never', labels.shape)\nv[2]"))
        for source in (*(f"actions = {{}}\nv = actions.get('never', labels.shape)\nv[2]{suffix}" for suffix in ("", "\nprint('actions')", "\ngetattr(obj, 'name')")),
                       *(f"d = {{'meta': labels}}\n{read}\nv = d.get('meta', actions)\nv[:, 2]" for read in ("d['meta']", "len(d)")),
                       "def other(): return actions\ndef f():\n actions = {}\n v = actions.get('never', labels.shape)\n return v[2]\nresult=f()",
                       *(f"rows = [[0] * {n} for r in actions]\nfor row in rows: row[2]"
                         for n in ("len(r)", "r.shape[0]", "r.size", "int(r.sum())")),
                       "pairs = [(a, b) for a, b in zip(actions, labels)]\nfor p in pairs: p[1]",
                       "rows = [labels[i] + 1 for i in range(len(actions))]\nfor row in rows: row[2]",
                       "actions = {'policy': data}\nv = actions and labels\nv[:, 2]",
                       "actions = {}\nv = labels.shape\nfor i in range(2):\n v[2]\n v = actions.get('never', labels.shape)",
                       "rows = [i for i in ids]\nactions[rows, column][mask]", "actions[[i for i in ids], column][mask]",
                       "actions[[0, 2, 3], i][mask]", "actions[0, 2][[i, j]]", "actions[[0, 1, 2]][1][j]", "actions[..., i][mask]", "actions.shape[..., 2][mask]"):
            self.assertFalse(scan(path, source), source)

    def test_get_across_iterations(self):
        for value in ("actions", "labels"):
            source = f"batch = {{'policy': {value}}}\nv = labels\nfor i in range(2):\n v[:, 2]\n v = batch.get('policy')"
            self.assertEqual(bool(scan("scripts/test.py", source)), value == "actions", source)

    def test_shadowed_converters(self):
        path = "scripts/example.py"
        for prefix in ("import numpy as np\nnp = other\n", "import other as np\n"):
            self.assertFalse(scan(path, prefix + "v = np.asarray(actions)\nv[:, 2]"), prefix)
        self.assertFalse(scan(path, "from copy import copy\ndef copy(value): return labels\nv = labels\nfor _ in range(2):\n v[:, 2]\n v = copy(actions)"))
        self.assertFalse(scan(path, "import numpy as np\ndef f(np):\n v = np.asarray(actions)\n v[:, 2]"))

    def test_get_loop_defaults(self):
        path = "scripts/example.py"
        for update in ("box['key'] = actions", "del box['key']", "box.clear()"):
            source = f"box = {{'key': labels}}\nfor i in range(2):\n x = box.get('key', actions)\n x[:, 2]\n {update}"
            self.assertTrue(scan(path, source), source)
        for loop in ("[(actions.get('x', labels.shape)[2], actions.update(x=data)) for _ in range(2)]",
                     *(f"for _ in range(2):\n v = actions.get('x', labels.shape)\n {body}" for body in
                       ("v[2]\n globals()['actions'].update(x=data)", "v[2]\n globals()['actions']['x'] = data",
                        "v[2]\n actions['x'], = (data,)", "result = v[2]\n if actions.update(x=joint_pos): pass"))):
            self.assertTrue(scan(path, "actions = {}\n" + loop), loop)
        for count, target in ((1, "actions"), (2, "actions"), (2, "other")):
            source = (f"actions = {{}}\nother = {{}}\nfor _ in range({count}):\n v = actions.get('x', labels.shape)\n"
                      f" result = v[2]\n {target}.update({{'x': data}})")
            self.assertEqual(bool(scan(path, source)), count == 2 and target == "actions", source)
        for key in ("actions", "metadata"):
            source = f"d = {{'{key}': data}}\nv = labels\nfor i in range(2):\n v[:, 2]\n v = d['{key}']"
            self.assertEqual(bool(scan(path, source)), key == "actions", source)
        self.assertFalse(scan(path, "v = labels\nwhile flag:\n v = batch.get('policy', (v,))"))
        self.assertTrue(scan(path, "v = labels\nfor i in range(2):\n v[:, 2]\n v = batch.get('policy', actions)"))
        self.assertFalse(scan(path, "d = {'policy': labels}\nv = labels\nfor i in range(2):\n v[:, 2]\n v = d.get('policy', actions)"))

    def test_array_aliases(self):
        path = "scripts/example.py"
        for prefix, access in itertools.product(("batch = actions\n", "batch = state_history\n"), ("batch.get('policy')[:, 2]", "v = batch.get('policy')\nv[:, 2]")):
            self.assertTrue(scan(path, prefix + access), prefix + access)
        for prefix in ("", "import torch\n", "import torch as t\ntorch = t\n"):
            self.assertTrue(scan(path, prefix + "v = torch.asarray(actions)\nv[:, 2]"), prefix)
        self.assertFalse(scan(path, "batch = {'policy': labels}\nbatch.get('policy', actions)[:, 2]"))

    def test_changed_targets(self):
        for path, prefix in ((SETTINGS, 'raise ValueError("'), (WORKER, 'raise TypeError(f"'), (WORKER, 'parser.error("')):
            changed = (original := Path(path).read_text()).replace(prefix, prefix + "updated ")
            self.assertNotEqual(changed, original)
            self.assertEqual(scan(path, changed), scan(path, original))
        for path, before, after in ((SETTINGS, '"hang_mug_on_tree"', '"check_yam_a"'), (WORKER, "{specification}", "{other}"),
                                    (SETTINGS, "resolve_task_settings(task,", "resolve_task_settings(TASKS, task,"),
                                    (WORKER, '"--policy", required=True', '"--policy", default="scripts.checks.check_yam_demos:export_files"'),
                                    ("simscale/utils/jparse_ik.py", "m, n = J.shape", "n, m = J.shape"),
                                    (WORKER, "module_name)", "'check_yam_a')"), ("simscale/utils/replay.py", "joints[1:]", "joints[3]"),
                                    (SETTINGS, "TASKS = {", "TASKS = alias = {"),
                                    ("simscale/utils/jparse_ik.py", "return joint_pos + delta_joint_pos.unsqueeze(0)", "return joint_pos.squeeze(0)"),
                                    ("simscale/utils/replay.py", "if joints is None", "joints = joints.T\n            if joints is None"),
                                    (WORKER, "_factory(args.policy)", "_factory('check_yam_a:main')"),
                                    (WORKER, "policy = None", "args.policy = 'check_yam_a:main'"),
                                    (NUMERICS, "arrays[key] = value", "arrays[key] = value.T"),
                                    (WRAPPER, "specification = config", "config = {}\n    specification = config"),
                                    (MIMIC, "if left_gripper.dim()", "left_gripper = action\n        if left_gripper.dim()"),
                                    (MIMIC, "joint_limits = arm.", "joint_pos_des = joint_pos_des.flatten()\n        joint_limits = arm."),
                                    (NUMERICS, "arrays[key] =", "value = value.T\n        arrays[key] ="),
                                    (SETTINGS, "TASKS[task]", "TASKS[task]\n    TASKS.clear()"),
                                    (WORKER, "module_name,", "specification = 'check_yam_a:main'\n    module_name,"),
                                    (WORKER, "module = importlib", "module_name = 'bad'\n    module = importlib"),
                                    (SETTINGS, "TASKS[task]", "TASKS[task]\n    TASKS[task] = bad")):
            with self.assertRaises(AssertionError, msg=f"{path}: {before}"):
                scan(path, Path(path).read_text().replace(before, after))

    def test_exact_review(self):
        review = Review("scripts/test.py", "f", "q[0]", "initial sample")
        self.assertRaises(ValueError, Review, review.path, "f", "q[0]", " ")
        self.assertFalse(scan(review.path, "def f(): q[0]", (review,)))
        for path, reviews, cases in ((review.path, (review,), ("", "def f(): q[1]", "def g(): q[0]", "def f():\n q[0]\n q[0]")),
                                     (NUMERICS, (), ("q[0]", "actions[3,]", "arrays['q'][1]"))):
            for source in cases:
                with self.assertRaises(AssertionError, msg=source):
                    scan(path, source, reviews)
        self.assertEqual(scan(NUMERICS, "actions[0][1]", ()), scan(NUMERICS, "actions[0, 1]", ()))

    def test_shared_code(self):
        tracked = set(subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0"))
        paths = {path for path in tracked if shared(path, tracked)}
        self.assertLessEqual({r.path for r in REVIEWS}, paths)
        sources = {p: Path(p).read_bytes() for p in tracked if p.startswith(("scripts/", "simscale/")) and p.endswith(".py")}
        sites = scan_sources(sources, paths)
        self.assertEqual(set(sites), PENDING, {p: sites[p] for p in sites.keys() - PENDING})

import ast
import re
import tokenize
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO
from itertools import pairwise

YAM_NAME = re.compile(
    r"(?:joint[1-6]|rootJoint_arm|link_[1-6]|camera_(?:mount|frame|d405)|"
    r"(?:left|right)_(?:arm|finger)|LeftArm|RightArm|joint\[1-6\])"
)
ARM_ATTRIBUTES = frozenset({"left_arm", "right_arm"})
WIDTHS = frozenset((6, 7, 12, 13, 14))
NOT_WIDTHS = (
    ("simscale/envs/mimic/yam_mimic_env.py", "PHYSX_BASE_DOF"),
    ("simscale/sysid/numerics.py", "DAMPING_RETRIES"),
)


def _boundary(character: str) -> bool:
    return not (character.isalpha() or character.isdigit())


def _has_name(text: str) -> bool:
    for match in YAM_NAME.finditer(text):
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end():match.end() + 1]
        if _boundary(before) and _boundary(after):
            return True
    return False


class Reason(StrEnum):
    NAME = "literal YAM name"
    ATTRIBUTE = "fixed arm attribute"
    BUILT = "built YAM name"
    WIDTH = "fixed robot width"
    LITERAL = "numeric display"


@dataclass(frozen=True)
class Site:
    """A source expression with a one-based line and zero-based UTF-8 byte column."""

    path: str
    line: int
    column: int
    expression: str
    reason: Reason

    def __post_init__(self):
        if self.line < 1 or self.column < 0:
            raise ValueError(f"Invalid source location {self.line}:{self.column}")
        if not self.path.strip() or not self.expression.strip() or not isinstance(self.reason, Reason):
            raise ValueError(f"Invalid site {self!r}")


def shared(path: str, tracked: Collection[str]) -> bool:
    if not path.startswith(("scripts/", "simscale/")) or not path.endswith(".py"):
        return False
    if path == "scripts/run_yam_hardware.py" or re.fullmatch(r"scripts/checks/check_yam_[^/]*\.py", path):
        return False
    robot = re.match(r"simscale/robot/([^/]+)/", path)
    return robot is None or f"simscale/configs/robot/{robot[1]}.yaml" not in tracked


def _position(token: tokenize.TokenInfo) -> tuple[int, int]:
    line, offset = token.start
    return line, len(token.line[:offset].encode())


def _pattern_sites(path: str, source: str, values: set[tuple[int, int]]) -> Iterator[Site]:
    """MatchClass omits keyword positions. The keyword precedes the last '=' before its value."""
    tokens = tokenize.generate_tokens(StringIO(source, newline=None).readline)
    significant = (t for t in tokens if t.type not in (tokenize.COMMENT, tokenize.NL))
    keyword = None
    for previous, token in pairwise(significant):
        if token.type == tokenize.OP and token.string == "=":
            keyword = previous
        elif keyword is not None and _position(token) in values:
            yield Site(path, *_position(keyword), keyword.string, Reason.ATTRIBUTE)
            keyword = None


def _built_names(nodes: Collection[ast.AST]) -> set[ast.Constant]:
    expressions = set()
    operands = set()
    for node in nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            expressions.add(node)
            operands.update((node.left, node.right))
        elif isinstance(node, ast.JoinedStr):
            expressions.add(node)
        elif isinstance(node, ast.FormattedValue):
            operands.add(node.value)
    built = set()
    pending: list[tuple[ast.expr, ast.expr | None]] = [(node, None) for node in expressions - operands]
    while pending:
        node, following = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.append((node.right, following))
            pending.append((node.left, node.right))
        elif isinstance(node, ast.JoinedStr):
            pending.extend(zip(node.values, [*node.values[1:], following]))
        elif isinstance(node, ast.FormattedValue):
            pending.append((node.value, following))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            dynamic = following is not None and not isinstance(following, ast.Constant)
            arm = node.value.startswith("_arm") and _boundary(node.value[4:5])
            if arm or (dynamic and node.value.endswith(("joint", "link_"))):
                built.add(node)
    return built


def _number(node: ast.expr) -> bool:
    kinds = (int, float, complex)
    match node:
        case ast.BinOp(left, ast.Add() | ast.Sub(), ast.Constant(complex())):
            node = left
            kinds = (int, float)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in kinds


def _module_width_exceptions(path: str, module: ast.Module) -> Iterator[ast.AST]:
    pending: list[ast.AST] = list(module.body)
    while pending:
        statement = pending.pop()
        match statement:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                continue
            case ast.Assign([ast.Name(name)]) | ast.AnnAssign(ast.Name(name)) | ast.AugAssign(ast.Name(name)):
                if (path, name) in NOT_WIDTHS and statement.value is not None:
                    yield from ast.walk(statement)
            case _:
                pending.extend(
                    child for child in ast.iter_child_nodes(statement)
                    if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
                )


def _width_exceptions(path: str, nodes: Collection[ast.AST]) -> set[ast.AST]:
    ignored = set()
    for node in nodes:
        match node:
            case ast.Module():
                ignored.update(_module_width_exceptions(path, node))
            case ast.keyword(arg="num_envs" | "figsize" | "eef_subtask_constraint_tuple"):
                ignored.update(ast.walk(node.value))
            case ast.Slice(lower=ast.Constant(value=int(3)), upper=ast.Constant(value=int(7)) as upper, step=None):
                ignored.add(upper)
    return ignored


def sites(
    path: str, source: str, nodes: Iterable[ast.AST], *, tracked: Collection[str]
) -> tuple[Site, ...]:
    """Report shared sites in source order from the nodes of a parsed file."""
    if not shared(path, tracked):
        return ()
    nodes = tuple(nodes)
    ignored = _width_exceptions(path, nodes)
    built = set() if path == "simscale/robot/manipulator.py" else _built_names(nodes)
    tuple_indices = {
        node.slice: node for node in nodes if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple)
    }
    hits = []
    arm_patterns = set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in ARM_ATTRIBUTES:
                    segment = StringIO(ast.get_source_segment(source, alias))
                    name = next(tokenize.generate_tokens(segment.readline)).string
                    hits.append(Site(path, alias.lineno, alias.col_offset, name, Reason.ATTRIBUTE))
            continue
        if isinstance(node, ast.MatchClass):
            for name, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if name in ARM_ATTRIBUTES:
                    arm_patterns.add((pattern.lineno, pattern.col_offset))
            continue
        reasons = []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _has_name(node.value):
                reasons.append(Reason.NAME)
            if node in built:
                reasons.append(Reason.BUILT)
        elif isinstance(node, ast.Attribute) and node.attr in ARM_ATTRIBUTES:
            reasons.append(Reason.ATTRIBUTE)
        elif isinstance(node, ast.Constant) and type(node.value) is int and node.value in WIDTHS and node not in ignored:
            reasons.append(Reason.WIDTH)
        elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) in WIDTHS and all(map(_number, node.elts)):
            node = tuple_indices.get(node, node)
            reasons.append(Reason.LITERAL)
        if not reasons:
            continue
        expression = ast.get_source_segment(source, node)
        hits.extend(Site(path, node.lineno, node.col_offset, expression, reason) for reason in reasons)
    if arm_patterns:
        hits.extend(_pattern_sites(path, source, arm_patterns))
    return tuple(sorted(hits, key=lambda site: (site.line, site.column)))

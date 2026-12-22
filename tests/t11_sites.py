import ast
import re
import tokenize
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO
from itertools import accumulate, pairwise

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


def _guard_truth(root: ast.expr, truth: dict[ast.expr, bool | None]) -> bool | None:
    pending = [(root, False)]
    while pending:
        node, ready = pending.pop()
        if node in truth:
            continue
        match node:
            case ast.BoolOp() | ast.NamedExpr() | ast.IfExp() | ast.UnaryOp(ast.Not()) if not ready:
                pending.append((node, True))
                pending.extend((child, False) for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr))
            case ast.Constant(value) | ast.UnaryOp(ast.UAdd() | ast.USub(), ast.Constant(value)):
                truth[node] = bool(value)
            case ast.List(items) | ast.Tuple(items) | ast.Set(items) | ast.Dict(items) | ast.JoinedStr(items):
                fixed = any(item is not None and not isinstance(item, (ast.Starred, ast.FormattedValue)) for item in items)
                truth[node] = fixed if fixed or not items else None
            case ast.UnaryOp(ast.Not(), operand):
                truth[node] = None if truth[operand] is None else not truth[operand]
            case ast.NamedExpr(_, value):
                truth[node] = truth[value]
            case ast.IfExp(test, body, other):
                selected = body if truth[test] else other
                truth[node] = truth[selected] if truth[test] is not None or truth[body] is truth[other] else None
            case ast.BoolOp(op, values):
                short_circuit = isinstance(op, ast.Or)
                states = {truth[value] for value in values}
                truth[node] = short_circuit if short_circuit in states else None if None in states else not short_circuit
            case _:
                truth[node] = None
    return truth[root]


def _debug_label(field: str, raw: bool) -> str:
    """Python patch releases differ in how they process comments and escapes in debug labels."""
    if "#" not in field and "\\" not in field:
        return field
    opening = 'rf"{ ' if raw else 'f"{ '
    label = ast.parse(opening + field + '}"', mode="eval").body.values[0]
    return label.value[1:]


def _debug_literals(source: str, nodes: Collection[ast.AST]) -> dict[ast.Constant, ast.Constant]:
    """Python 3.12 merges a debug field's label into the preceding f-string constant."""
    if "{" not in source or not re.search(r"=\s*[!:}#\\]", source):
        return {}
    constants = {
        (node.end_lineno, node.end_col_offset): node
        for node in nodes if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    stream = StringIO(source, newline=None)
    text = stream.getvalue()
    lines = text.split("\n")
    offsets = list(accumulate((len(line) + 1 for line in lines), initial=0))
    literals = {}
    braces = []
    raw = []
    previous = None
    literal_end = None
    for token in tokenize.generate_tokens(stream.readline):
        if token.type in (tokenize.COMMENT, tokenize.NL):
            continue
        if previous and previous.type == tokenize.FSTRING_MIDDLE and (raw[-1] or previous.string.replace("\\\n", "")):
            literal_end = _position(token)
        if token.type == tokenize.FSTRING_START:
            raw.append("r" in token.string.lower())
        elif token.type == tokenize.FSTRING_END:
            raw.pop()
        elif token.type == tokenize.STRING:
            line, column = token.end
            literal_end = line, len(lines[line - 1][:column].encode())
        elif token.type == tokenize.OP:
            offset = offsets[token.start[0] - 1] + token.start[1]
            if token.string == "{":
                braces.append((offset + 1, literal_end))
            elif token.string in ("!", ":", "}") and previous and previous.exact_type == tokenize.EQUAL:
                if (node := constants.get(_position(token))) is not None:
                    start, end = braces[-1]
                    literal = ast.copy_location(ast.Constant(""), node)
                    if end is not None and (node.lineno, node.col_offset) < end:
                        suffix = _debug_label(text[start:offset], raw[-1])
                        literal.value = node.value.removesuffix(suffix)
                        literal.end_lineno, literal.end_col_offset = end
                    literals[node] = literal
            if token.string == "}":
                braces.pop()
        previous = token
    return literals


def _string_literals(
    path: str, source: str, selected: set[ast.AST]
) -> tuple[dict[ast.Constant, ast.Constant], set[ast.Constant]]:
    if path == "simscale/robot/manipulator.py":
        return _debug_literals(source, selected), set()
    truth: dict[ast.expr, bool | None] = {}
    descendants = set()
    stack = list(selected)
    while stack:
        children = set(ast.iter_child_nodes(stack.pop()))
        descendants.update(children)
        stack.extend(children - selected)
    literals = _debug_literals(source, selected | descendants)
    pending: list[tuple[ast.AST, bool | None]] = [(root, None) for root in selected - descendants]
    built = set()
    while pending:
        node, dynamic = pending.pop()
        active = dynamic is not None or node in selected
        if active and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.append((node.right, bool(dynamic)))
            pending.append((node.left, not isinstance(node.right, ast.Constant)))
        elif active and isinstance(node, ast.JoinedStr):
            for value in reversed(node.values):
                if isinstance(value, ast.Constant) and not literals.get(value, value).value:
                    continue
                pending.append((value, bool(dynamic)))
                dynamic = isinstance(value, ast.FormattedValue)
        elif isinstance(node, (ast.FormattedValue, ast.NamedExpr)):
            pending.append((node.value, dynamic))
            if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
                pending.append((node.format_spec, None))
        elif isinstance(node, ast.IfExp):
            pending.append((node.test, None))
            test = _guard_truth(node.test, truth)
            branches = ((node.body, True), (node.orelse, False))
            pending.extend((result, dynamic) for result, condition in branches if test in (None, condition))
        elif isinstance(node, ast.BoolOp):
            short_circuit = isinstance(node.op, ast.Or)
            for value in node.values:
                value_truth = _guard_truth(value, truth)
                result = value_truth is not False and (short_circuit or value is node.values[-1])
                pending.append((value, dynamic if result else None))
                if value_truth is short_circuit:
                    break
        elif dynamic is not None and isinstance(node, ast.Constant) and isinstance(node.value, str):
            node = literals.get(node, node)
            arm = node.value.startswith("_arm") and _boundary(node.value[4:5])
            if arm or (dynamic and node.value.endswith(("joint", "link_"))):
                built.add(node)
        else:
            pending.extend((child, None) for child in ast.iter_child_nodes(node))
    return literals, built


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
    pending: list[tuple[ast.AST, bool]] = [(module, False)]
    while pending:
        node, exempt = pending.pop()
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                pending.extend((child, False) for child in ast.iter_child_nodes(node) if not isinstance(child, ast.stmt))
                continue
            case ast.Lambda():
                node = node.args
            case ast.Assign([ast.Name(name)]) | ast.AnnAssign(ast.Name(name)) | ast.AugAssign(ast.Name(name)):
                if (path, name) in NOT_WIDTHS and node.value is not None:
                    yield from ast.walk(node)
                    continue
            case ast.NamedExpr(ast.Name(name)) if (path, name) in NOT_WIDTHS:
                exempt = True
            case ast.Constant() if exempt:
                yield node
        pending.extend((child, exempt) for child in ast.iter_child_nodes(node))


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
    literals, built = _string_literals(path, source, set(nodes))
    tuple_indices = {
        node.slice: node for node in nodes if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple)
    }
    hits = []
    arm_patterns = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            first = 1 if isinstance(node, ast.Import) else 0
            for alias in node.names:
                if isinstance(node, ast.Import) and alias.asname is None:
                    continue
                parts = alias.name.split(".")
                if ARM_ATTRIBUTES.isdisjoint(parts[first:]):
                    continue
                segment = StringIO(ast.get_source_segment(source, alias), newline=None)
                names = (t for t in tokenize.generate_tokens(segment.readline) if t.type == tokenize.NAME)
                for index, (part, token) in enumerate(zip(parts, names)):
                    if index >= first and part in ARM_ATTRIBUTES:
                        line, column = _position(token)
                        offset = alias.col_offset if line == 1 else 0
                        hits.append(Site(path, alias.lineno + line - 1, column + offset, token.string, Reason.ATTRIBUTE))
            continue
        if isinstance(node, ast.MatchClass):
            for name, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if name in ARM_ATTRIBUTES:
                    arm_patterns.add((pattern.lineno, pattern.col_offset))
            continue
        reasons = []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node = literals.get(node, node)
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

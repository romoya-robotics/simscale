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


def _has_name(text: str) -> bool:
    for match in YAM_NAME.finditer(text):
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end():match.end() + 1]
        if not (before.isalpha() or before.isdigit() or after.isalpha() or after.isdigit()):
            return True
    return False


class Reason(StrEnum):
    NAME = "literal YAM name"
    ATTRIBUTE = "fixed arm attribute"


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


def _import_sites(path: str, source: str, node: ast.Import | ast.ImportFrom) -> Iterator[Site]:
    """An alias node omits the position of each part of its name."""
    dotted = isinstance(node, ast.Import)
    for alias in node.names:
        parts = alias.name.split(".")
        if dotted and alias.asname is None or ARM_ATTRIBUTES.isdisjoint(parts):
            continue
        segment = StringIO(ast.get_source_segment(source, alias), newline=None)
        names = (t for t in tokenize.generate_tokens(segment.readline) if t.type == tokenize.NAME)
        for index, (part, token) in enumerate(zip(parts, names)):
            if part in ARM_ATTRIBUTES and (index > 0 or not dotted):
                line, column = _position(token)
                column += alias.col_offset if line == 1 else 0
                yield Site(path, alias.lineno + line - 1, column, token.string, Reason.ATTRIBUTE)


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


def sites(
    path: str, source: str, nodes: Iterable[ast.AST], *, tracked: Collection[str]
) -> tuple[Site, ...]:
    """Report shared sites in source order from the nodes of a parsed file."""
    if not shared(path, tracked):
        return ()
    hits = []
    arm_patterns = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            hits.extend(_import_sites(path, source, node))
            continue
        if isinstance(node, ast.MatchClass):
            for name, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if name in ARM_ATTRIBUTES:
                    arm_patterns.add((pattern.lineno, pattern.col_offset))
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _has_name(node.value):
            reason = Reason.NAME
        elif isinstance(node, ast.Attribute) and node.attr in ARM_ATTRIBUTES:
            reason = Reason.ATTRIBUTE
        else:
            continue
        expression = ast.get_source_segment(source, node)
        hits.append(Site(path, node.lineno, node.col_offset, expression, reason))
    if arm_patterns:
        hits.extend(_pattern_sites(path, source, arm_patterns))
    return tuple(sorted(hits, key=lambda site: (site.line, site.column)))

import ast
import re
import tokenize
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO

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


def _pattern_sites(path: str, source: str, node: ast.MatchClass) -> Iterator[Site]:
    """MatchClass omits keyword positions. Parentheses preserve implicit line continuation in nested patterns."""
    expression = ast.get_source_segment(source, node)
    grouped = StringIO(f"(\n{expression}\n)", newline=None)
    depth = 0
    names = iter(node.kwd_attrs)
    for token in tokenize.generate_tokens(grouped.readline):
        if token.type == tokenize.NAME:
            keyword = token
        elif token.type == tokenize.OP:
            if token.string in ("(", "[", "{"):
                depth += 1
            elif token.string in (")", "]", "}"):
                depth -= 1
            elif token.string == "=" and depth == 2 and next(names) in ARM_ATTRIBUTES:
                line, offset = keyword.start
                line -= 1
                column = len(keyword.line[:offset].encode()) + (node.col_offset if line == 1 else 0)
                yield Site(path, node.lineno + line - 1, column, keyword.string, Reason.ATTRIBUTE)


def sites(
    path: str, source: str, nodes: Iterable[ast.AST], *, tracked: Collection[str]
) -> tuple[Site, ...]:
    """Report shared sites in source order from the nodes of a parsed file."""
    if not shared(path, tracked):
        return ()
    hits = []
    for node in nodes:
        if isinstance(node, ast.MatchClass) and ARM_ATTRIBUTES.intersection(node.kwd_attrs):
            hits.extend(_pattern_sites(path, source, node))
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _has_name(node.value):
            reason = Reason.NAME
        elif isinstance(node, ast.Attribute) and node.attr in ARM_ATTRIBUTES:
            reason = Reason.ATTRIBUTE
        else:
            continue
        expression = ast.get_source_segment(source, node)
        hits.append(Site(path, node.lineno, node.col_offset, expression, reason))
    return tuple(sorted(hits, key=lambda site: (site.line, site.column)))

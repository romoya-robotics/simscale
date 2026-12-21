from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from sys import float_info
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


class Side(Enum):
    LEFT = "left"
    RIGHT = "right"


def gripper_endpoint_m(position: object) -> float:
    if isinstance(position, np.generic) and position.dtype.kind in "iuf":
        position = position.item()
    if type(position) not in (int, float, np.longdouble) or not abs(position) <= float(np.finfo(np.float32).max):
        raise ValueError(f"Invalid float32 travel endpoint {position!r} m")
    return float(position)


@dataclass(frozen=True)
class GripperSpec:
    """The command joint and its mirrors share one position in metres."""

    command_joint: str
    mirror_joints: tuple[str, ...]
    open_m: float
    closed_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.mirror_joints, tuple):
            raise ValueError(f"Expected a tuple of mirror joints, got {self.mirror_joints!r}")
        joints = (self.command_joint, *self.mirror_joints)
        for joint in joints:
            if not isinstance(joint, str) or not joint.strip():
                raise ValueError(f"Invalid gripper joint name {joint!r}")
        if len(set(joints)) != len(joints):
            raise ValueError(f"Repeated gripper joint in {joints!r}")
        for field in ("open_m", "closed_m"):
            object.__setattr__(self, field, gripper_endpoint_m(getattr(self, field)))
        with np.errstate(over="ignore", invalid="ignore"):
            travel_m = np.float32(self.closed_m) - np.float32(self.open_m)
        if not np.isfinite(travel_m) or travel_m == 0:
            raise ValueError(f"Invalid float32 travel from {self.open_m} to {self.closed_m} m")

    @property
    def _increasing_closes(self) -> bool:
        return self.closed_m > self.open_m

    def closure(self, position_m: float | Tensor) -> float | Tensor:
        if isinstance(position_m, (float, int)):
            return (float(position_m) - self.open_m) / (self.closed_m - self.open_m)
        import torch
        if not position_m.is_floating_point() and not position_m.is_complex():
            position_m = position_m.double()
        start_m, end_m = torch.tensor([self.open_m, self.closed_m], dtype=position_m.real.dtype, device="cpu")
        travel_m = (end_m - start_m).item()
        if not np.isfinite(travel_m) or travel_m == 0:
            raise ValueError(f"Invalid {position_m.dtype} travel from {self.open_m} to {self.closed_m} m")
        delta_m = position_m - start_m.item()
        components = torch.view_as_real(delta_m) if delta_m.is_complex() else delta_m
        closure = components / components.new_tensor(travel_m)
        return torch.view_as_complex(closure) if delta_m.is_complex() else closure

    def opens(self, previous_m: float | Tensor, command_m: float | Tensor, margin_m: float) -> bool | Tensor:
        if self._increasing_closes:
            return command_m < previous_m - margin_m
        return command_m > previous_m + margin_m

    def closes(self, previous_m: float | Tensor, command_m: float | Tensor, margin_m: float) -> bool | Tensor:
        if self._increasing_closes:
            return command_m > previous_m + margin_m
        return command_m < previous_m - margin_m

    def opened_by(self, previous_m: Tensor, command_m: Tensor, delta_m: float) -> Tensor:
        if self._increasing_closes:
            return previous_m - command_m >= delta_m
        return command_m - previous_m >= delta_m

    def grasp_limit_m(self, measured_m: Tensor, extra_m: float) -> Tensor:
        if self._increasing_closes:
            return (measured_m + extra_m).clamp(max=self.closed_m)
        return (measured_m - extra_m).clamp(min=self.closed_m)

    def past_limit(self, command_m: Tensor, limit_m: Tensor) -> Tensor:
        if self._increasing_closes:
            return command_m > limit_m
        return command_m < limit_m


def validated_name(field: str, value: str) -> str:
    if not isinstance(value, str) or any(part.strip() in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def validated_prim_path(field: str, value: str) -> str:
    if not isinstance(value, str) or not all(part.isidentifier() for part in value.split("/")):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def _vector(field: str, values: tuple[float, ...], size: int) -> None:
    if (not isinstance(values, tuple) or len(values) != size
            or any(type(v) not in (int, float) or not -float_info.max <= v <= float_info.max for v in values)):
        raise ValueError(f"Expected {size} finite values for {field}, got {values!r}")


@dataclass(frozen=True)
class FingerSpec:
    key: str
    path: str
    keypoints_m: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        validated_name("key", self.key)
        validated_prim_path("path", self.path)
        if not isinstance(self.keypoints_m, tuple) or len(self.keypoints_m) != 3:
            raise ValueError(f"Invalid keypoints_m: {self.keypoints_m!r}")
        for point in self.keypoints_m:
            _vector("keypoints_m", point, 3)
        tip, a, b = self.keypoints_m
        with np.errstate(over="ignore", invalid="ignore"):
            tip32, a32, b32 = np.asarray(self.keypoints_m, dtype=np.float32)
            length_m = np.linalg.norm((a32 + b32) * 0.5 - tip32)
        if not 0 < length_m < math.inf or tip == tuple(x / 2 + y / 2 for x, y in zip(a, b)):
            raise ValueError(f"Invalid axis in keypoints_m: {self.keypoints_m!r}")

    @property
    def link(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Manipulator:
    name: str
    side: Side
    articulation: str
    arm_joints: tuple[str, ...]
    gripper: GripperSpec
    eef_body: str
    attach_body: str
    fingers: tuple[FingerSpec, ...]
    home_rad: tuple[float, ...]

    def __post_init__(self) -> None:
        for field in ("name", "articulation"):
            validated_name(field, getattr(self, field))
        for field in ("eef_body", "attach_body"):
            body = getattr(self, field)
            if not isinstance(body, str) or not body.isidentifier():
                raise ValueError(f"Invalid {field}: {body!r}")
        if not isinstance(self.side, Side):
            raise ValueError(f"Invalid side: {self.side!r}")
        if not isinstance(self.gripper, GripperSpec):
            raise ValueError(f"Invalid gripper: {self.gripper!r}")
        if (not isinstance(self.fingers, tuple) or not self.fingers
                or any(not isinstance(f, FingerSpec) for f in self.fingers)
                or len({f.key for f in self.fingers}) != len(self.fingers)
                or len({f.link for f in self.fingers}) != len(self.fingers)):
            raise ValueError(f"Invalid fingers: {self.fingers!r}")
        if not isinstance(self.arm_joints, tuple) or not self.arm_joints:
            raise ValueError(f"Invalid arm_joints: {self.arm_joints!r}")
        for joint in self.arm_joints:
            validated_name("arm_joints", joint)
        joints = (*self.arm_joints, self.gripper.command_joint, *self.gripper.mirror_joints)
        if len(joints) != len(set(joints)):
            raise ValueError(f"Repeated joint in arm_joints and gripper: {joints!r}")
        _vector("home_rad", self.home_rad, len(self.arm_joints))


@dataclass(frozen=True)
class ArticulationSpec:
    name: str
    prim_root: str
    usd_path: str
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        for field in ("name", "usd_path"):
            validated_name(field, getattr(self, field))
        validated_prim_path("prim_root", self.prim_root)
        _vector("position_m", self.position_m, 3)
        _vector("quaternion_wxyz", self.quaternion_wxyz, 4)
        if abs(math.hypot(*self.quaternion_wxyz) - 1.0) > float(np.finfo(np.float32).eps):
            raise ValueError(f"Expected a unit quaternion_wxyz, got {self.quaternion_wxyz!r}")

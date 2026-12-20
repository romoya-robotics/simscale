from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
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

"""The manipulator table: what a robot's arms are, independent of how they are articulated.

A robot owns one or more articulations (scene assets) and an ordered table of
manipulators. Each manipulator names, inside one articulation, its arm joints, its
gripper joints, its end-effector and finger bodies. YAM has two articulations with one
manipulator each. OpenArm has one articulation that holds both manipulators.

Generic code resolves every joint and body by name through this table. PhysX may order
joints in any way (OpenArm interleaves left and right), so positional slices of an
articulation's joint vector are never valid outside a robot package.

The action vector is derived from the table: for each manipulator in order, its arm joints
and then one gripper column. This module has no Isaac Lab dependency.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GripperSpec:
    """A parallel gripper driven by one command joint; ``mirror_joints`` copy the command.

    ``open`` and ``closed`` are joint positions. Their order gives the closing direction,
    so no code may assume a sign. YAM closes from -0.0475 to 0, OpenArm from 0.0472 to 0.
    """

    command_joint: str
    mirror_joints: tuple[str, ...]
    open: float
    closed: float

    def __post_init__(self):
        if self.open == self.closed:
            raise ValueError(f"Gripper {self.command_joint} has open == closed ({self.open})")

    @property
    def joints(self) -> tuple[str, ...]:
        """All gripper joints, command first."""
        return (self.command_joint, *self.mirror_joints)

    @property
    def closing_sign(self) -> float:
        """+1 if closing increases the joint position, -1 if it decreases it."""
        return 1.0 if self.closed > self.open else -1.0

    @property
    def travel(self) -> float:
        """Distance between the open and closed positions (positive)."""
        return abs(self.closed - self.open)

    def closure(self, position):
        """Map a joint position to closure: 0 at open, 1 at closed. Works on floats and tensors."""
        return (position - self.open) / (self.closed - self.open)

    def position(self, closure):
        """Inverse of :meth:`closure`: the joint position at a closure fraction."""
        return self.open + closure * (self.closed - self.open)

    def is_closer(self, a, b):
        """Whether position ``a`` is more closed than position ``b``."""
        return (a - b) * self.closing_sign > 0


@dataclass(frozen=True)
class FingerSpec:
    """One finger body and its optional contact-pad geometry.

    ``path`` is the finger body's prim path relative to its articulation's prim root; its
    last segment is the body name. ``keypoints`` are ``[tip, base1, base2]`` in the finger
    frame, needed only for pad-location grasp checks.
    """

    key: str
    path: str
    keypoints: tuple[tuple[float, float, float], ...] | None = None

    @property
    def body(self) -> str:
        return self.path.split("/")[-1]


@dataclass(frozen=True)
class Manipulator:
    """One arm with its gripper, located inside an articulation by names only."""

    name: str
    side: str
    articulation: str
    arm_joints: tuple[str, ...]
    gripper: GripperSpec
    eef_body: str
    attach_body: str
    fingers: tuple[FingerSpec, ...]
    home: tuple[float, ...]

    def __post_init__(self):
        if self.side not in ("left", "right"):
            raise ValueError(f"Manipulator {self.name} side must be 'left' or 'right', got {self.side!r}")
        if len(self.home) != len(self.arm_joints):
            raise ValueError(f"Manipulator {self.name} home has {len(self.home)} values for "
                             f"{len(self.arm_joints)} arm joints")
        joints = (*self.arm_joints, *self.gripper.joints)
        if len(set(joints)) != len(joints):
            raise ValueError(f"Manipulator {self.name} repeats a joint: {joints}")

    @property
    def dof(self) -> int:
        """Number of arm joints (the gripper is one extra action column)."""
        return len(self.arm_joints)

    @property
    def joints(self) -> tuple[str, ...]:
        """Every joint this manipulator drives: arm joints, then gripper joints."""
        return (*self.arm_joints, *self.gripper.joints)

    def finger(self, key: str) -> FingerSpec:
        return next(f for f in self.fingers if f.key == key)


@dataclass(frozen=True)
class ArticulationSpec:
    """One scene articulation: its scene key, prim root and base pose (quaternion wxyz)."""

    name: str
    prim_root: str
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]


@dataclass(frozen=True)
class SimulationSpec:
    """Robot-owned simulation timing and physics switches.

    A robot's actuator model can constrain the physics and control rates (the calibrated
    OpenArm law only accepts 40 Hz control at 1 kHz physics), so timing is a robot fact.
    """

    physics_dt: float
    decimation: int
    use_newton_actuators: bool = False
    enhanced_determinism: bool = False
    device: str | None = None

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation


@dataclass(frozen=True)
class ManipulatorIndices:
    """A manipulator's joint and body indices in one articulation's PhysX order."""

    arm_joint_ids: tuple[int, ...]
    gripper_joint_id: int
    mirror_joint_ids: tuple[int, ...]
    eef_body_id: int
    attach_body_id: int
    finger_body_ids: tuple[int, ...]


def resolve_indices(manipulator: Manipulator, joint_names, body_names) -> ManipulatorIndices:
    """Resolve a manipulator's names against an articulation's joint and body order.

    Raises ``ValueError`` naming every missing joint or body, so a wrong table fails at
    startup and never silently reads another joint.
    """
    joint_names, body_names = list(joint_names), list(body_names)
    missing = [j for j in manipulator.joints if j not in joint_names]
    bodies = (manipulator.eef_body, manipulator.attach_body, *(f.body for f in manipulator.fingers))
    missing += [b for b in bodies if b not in body_names]
    if missing:
        raise ValueError(f"Manipulator {manipulator.name} names {missing} that articulation "
                         f"{manipulator.articulation} does not have")
    return ManipulatorIndices(
        arm_joint_ids=tuple(joint_names.index(j) for j in manipulator.arm_joints),
        gripper_joint_id=joint_names.index(manipulator.gripper.command_joint),
        mirror_joint_ids=tuple(joint_names.index(j) for j in manipulator.gripper.mirror_joints),
        eef_body_id=body_names.index(manipulator.eef_body),
        attach_body_id=body_names.index(manipulator.attach_body),
        finger_body_ids=tuple(body_names.index(f.body) for f in manipulator.fingers),
    )


class ActionLayout:
    """Absolute joint-position action columns derived from the manipulator table.

    For each manipulator in table order: its arm joint targets (radians), then one gripper
    target (the command joint position). YAM is ``[6, 1, 6, 1]`` = 14 and OpenArm
    ``[7, 1, 7, 1]`` = 16.
    """

    def __init__(self, manipulators):
        self.manipulators = tuple(manipulators)
        self._arm, self._gripper = {}, {}
        start = 0
        for m in self.manipulators:
            self._arm[m.name] = slice(start, start + m.dof)
            self._gripper[m.name] = start + m.dof
            start += m.dof + 1
        self.dim = start

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.manipulators)

    def arm_slice(self, name: str) -> slice:
        """Columns of one manipulator's arm joint targets."""
        return self._arm[name]

    def gripper_index(self, name: str) -> int:
        """Column of one manipulator's gripper target."""
        return self._gripper[name]

    def manipulator_slice(self, name: str) -> slice:
        """Columns of one manipulator's arm targets and gripper target together."""
        return slice(self._arm[name].start, self._gripper[name] + 1)

    def segments(self) -> list[tuple[str, int, int]]:
        """``(key, start, end)`` per arm and gripper, keyed ``<side>_arm`` and ``<side>_gripper``."""
        out = []
        for m in self.manipulators:
            arm = self._arm[m.name]
            out.append((f"{m.side}_arm", arm.start, arm.stop))
            out.append((f"{m.side}_gripper", self._gripper[m.name], self._gripper[m.name] + 1))
        return out

    def column_names(self) -> list[str]:
        """Dataset feature names, e.g. ``left_joint1.pos`` ... ``left_finger.pos``."""
        names = []
        for m in self.manipulators:
            names += [f"{m.side}_joint{i}.pos" for i in range(1, m.dof + 1)]
            names.append(f"{m.side}_finger.pos")
        return names

    def split(self, action):
        """``{name: (arm targets (..., dof), gripper target (...,))}`` views of an action batch."""
        return {m.name: (action[..., self._arm[m.name]], action[..., self._gripper[m.name]])
                for m in self.manipulators}

    def join(self, parts, like):
        """Inverse of :meth:`split`. ``like`` supplies the array type, dtype and device.

        ``parts`` maps every manipulator name to ``(arm targets, gripper target)`` with a
        shared leading batch shape.
        """
        if set(parts) != set(self.names):
            raise ValueError(f"Action parts {sorted(parts)} do not match manipulators {sorted(self.names)}")
        first_arm = parts[self.names[0]][0]
        shape = (*first_arm.shape[:-1], self.dim)
        if hasattr(like, "new_empty"):
            action = like.new_empty(shape)
        else:
            import numpy as np

            action = np.empty(shape, dtype=like.dtype)
        for name, (arm, gripper) in parts.items():
            action[..., self._arm[name]] = arm
            action[..., self._gripper[name]] = gripper
        return action

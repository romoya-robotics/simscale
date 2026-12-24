"""Typed robot specification loaded from ``configs/robot/<name>.yaml``.

A :class:`RobotSpec` is the single structured source of a robot's hardware facts —
gripper limits, arm base poses, camera calibration, table geometry, finger topology,
controller gains, and physics (gravity). It is intentionally **IsaacLab-free** so it can
be imported anywhere (including before the simulator launches); the IsaacLab
``ArticulationCfg`` is built from it in :mod:`simscale.robot.yam`.

Use :func:`get_robot` to obtain the spec for a named robot, e.g. ``get_robot("yam")``. Pass
``overrides=`` to deep-merge a task's ``robot:`` block over the YAML for a per-task spec.
"""

import os
import math
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from simscale.configs.loader import deep_merge
from simscale.robot.manipulator import (
    ArticulationSpec, FingerSpec, GripperSpec, Manipulator, Side,
    gripper_endpoint_m, validated_name, validated_prim_path,
)

_ROBOT_CFG_DIR = os.path.join(Path(__file__).resolve().parent.parent, "configs", "robot")

# A finger contact sensor's scene attribute is "<arm_name>_<finger_key>" + this suffix
# (e.g. "left_arm_lf_contact"). The grasp detector keys off the same convention.
_CONTACT_SENSOR_SUFFIX = "_contact"


def _read_robot_yaml(name: str) -> dict:
    return yaml.safe_load(Path(_ROBOT_CFG_DIR, f"{name}.yaml").read_text(encoding="utf-8"))


YAM_LEGACY_OPENINGS_M = (-0.0475, -0.0475)
_FingerPair = tuple[float | None, float | None]


def gripper_defaults_m(value: object) -> tuple[_FingerPair, _FingerPair]:
    def pair_m(raw: object) -> _FingerPair:
        if not isinstance(raw, (tuple, list)):
            raw = (raw, raw)
        if len(raw) != 2:
            raise ValueError(f"Invalid gripper defaults in m: {value!r}")
        try:
            return tuple(None if x is None else gripper_endpoint_m(x) for x in raw)
        except ValueError as exc:
            raise ValueError(f"Invalid gripper defaults in m: {value!r}") from exc

    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"Invalid gripper defaults in m: {value!r}")
    return pair_m(value[0]), pair_m(value[1])


def pending_joint_positions(positions: dict, prior_m: _FingerPair) -> dict:
    pending = dict(positions.items())
    for joint, open_m in zip(("left_finger", "right_finger"), prior_m, strict=True):
        if (value := pending.get(joint)) is not None and gripper_endpoint_m(value) == open_m:
            pending[joint] = None
    return pending


def normalize_gripper_positions(raw: dict | None) -> None:
    if isinstance(raw, dict) and isinstance(gripper := raw.get("gripper"), dict):
        for side in Side:
            for key in (f"{side.value}_finger_open_pos", f"{side.value}_finger_closed_pos"):
                if key in gripper:
                    gripper[key] = gripper_endpoint_m(gripper[key])


def _mapping(field: str, value: dict) -> dict:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected a nonempty {field} mapping, got {value!r}")
    return value


def _sequence(field: str, value: list | tuple | np.ndarray) -> tuple:
    if isinstance(value, np.ndarray) and value.ndim and value.dtype.kind in "iuf":
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Expected a list, tuple or real numeric array for {field}, got {value!r}")
    return tuple(float(v) if isinstance(v, np.generic) and v.dtype.kind in "iuf" else v for v in value)


def _lookup(field: str, table: dict, key: str):
    if not isinstance(key, str) or key not in table:
        raise ValueError(f"Unknown {field}: {key!r}")
    return table[key]


def _normalize_raw(raw: dict) -> None:
    normalize_gripper_positions(raw)
    if isinstance(rows := raw.get("manipulators"), dict):
        raw["manipulators"] = {name: deepcopy(row) for name, row in rows.items()}
    if not isinstance(cameras := raw.get("cameras", {}), dict):
        raise ValueError(f"Invalid cameras: {cameras!r}")
    for name, camera in cameras.items():
        if name == "intrinsic_resolution" or not isinstance(camera, dict):
            continue
        if isinstance(mount := camera.get("prim_path"), dict):
            if mount.keys() != {"arm", "path"}:
                raise ValueError(f"Invalid camera prim_path for {name}: {mount!r}")
            arm = validated_name("camera arm", mount["arm"])
            if "}" in arm:
                raise ValueError(f"Invalid camera arm: {arm!r}")
            path = validated_prim_path("camera path", mount["path"])
            camera["prim_path"] = f"{{ARM:{arm}}}/{path}"


def _has_fields(value: object, template: object) -> bool:
    return not isinstance(template, dict) or (isinstance(value, dict) and all(
        key in value and _has_fields(value[key], field) for key, field in template.items()
    ))


def _pre_table_yam(name: str | None, raw: dict) -> bool:
    return (name == "yam" and {"fingers", "cameras"} <= raw.keys()
            and {"usd_dir", "manipulators"}.isdisjoint(raw)
            and isinstance(arms := raw.get("arms"), dict) and arms.keys() == {"left", "right"}
            and all(isinstance(arm, dict) and "name" not in arm for arm in arms.values()))


def _complete_legacy_yam(raw: dict) -> bool:
    template = _read_robot_yaml("yam")
    del template["usd_dir"], template["manipulators"]
    del template["gripper"]["command_joint"], template["gripper"]["mirror_joints"]
    for arm in template["arms"].values():
        del arm["name"]
    _normalize_raw(template)
    return _has_fields(raw, template)


def migrate_robot_config(config: dict) -> dict:
    """Prepare Isaac Lab's from_dict merge so robot defaults precede explicit scene and event settings."""
    result = deepcopy(config)
    for side in Side:
        node = result
        arm = f"{side.value}_arm"
        for key in ("scene", arm, "init_state", "joint_pos"):
            if not isinstance(node := node.get(key, {}), dict):
                raise ValueError(f"Invalid scene field {key}: {node!r}")
        if arm in result.get("scene", {}):
            result["scene"][arm] = deepcopy(result["scene"][arm])
    if isinstance(resolved := result.get("_resolved_config"), dict):
        normalize_gripper_positions(resolved.get("robot"))
    match result:
        case {"_gripper_defaults_m": _} | {
            "_robot_spec": {"name": "yam", "raw": {"arms": _, "cameras": _, "fingers": _, "gripper": _}},
            "scene": {
                "left_arm": {"init_state": {"joint_pos": {"left_finger": _, "right_finger": _}}},
                "right_arm": {"init_state": {"joint_pos": {"left_finger": _, "right_finger": _}}},
            },
        } if "_gripper_defaults_m" in result or _complete_legacy_yam(result["_robot_spec"]["raw"]):
            defaults_m = gripper_defaults_m(result.get("_gripper_defaults_m", YAM_LEGACY_OPENINGS_M))
            for side, prior_m in zip(Side, defaults_m, strict=True):
                match result.get("scene", {}).get(f"{side.value}_arm"):
                    case {"init_state": {"joint_pos": dict() as positions} as state}:
                        state["joint_pos"] = pending_joint_positions(positions, prior_m)
            result["_gripper_defaults_m"] = (None, None)
    robot = result.get("_robot_spec")
    if isinstance(robot, dict):
        for key in ("_grippers", "articulations", "_arm_keys", "_camera_paths", "manipulators", "_by_side", "_by_name"):
            robot.pop(key, None)
        if isinstance(raw := robot.get("raw"), dict):
            if _pre_table_yam(robot.get("name"), raw) and _complete_legacy_yam(raw):
                robot["raw"] = RobotSpec("yam", raw).raw
            else:
                _normalize_raw(raw)
    if "scene" in result or "events" in result:
        first = {"_robot_spec": result.pop("_robot_spec")} if "_robot_spec" in result else {}
        return {**first, "_apply_robot_defaults": True, **result}
    return result


@dataclass(frozen=True)
class _RobotTable:
    articulations: dict[str, ArticulationSpec]
    arm_keys: dict[str, str]
    camera_paths: dict[str, str]
    manipulators: tuple[Manipulator, ...]
    by_side: dict[Side, Manipulator]
    by_name: dict[str, Manipulator]


class RobotSpec:
    """Robot YAML settings with gripper calibration validated at construction and on access."""

    def __init__(self, name: str, data: dict):
        """Wrap a parsed robot-calibration document.

        Args:
            name (str): Robot name (the YAML stem under ``configs/robot/``).
            data (dict): The parsed ``configs/robot/<name>.yaml`` document.
        """
        self.name = name
        self.raw = deepcopy(_mapping("robot", data))
        if _pre_table_yam(name, self.raw):
            defaults = _read_robot_yaml(name)
            self.raw.update(usd_dir=defaults["usd_dir"], manipulators=defaults["manipulators"])
            for side, arm in self.raw["arms"].items():
                arm["name"] = defaults["arms"][side]["name"]
            if isinstance(gripper := self.raw.get("gripper"), dict) and {"command_joint", "mirror_joints"}.isdisjoint(gripper):
                gripper.update({key: defaults["gripper"][key] for key in ("command_joint", "mirror_joints")})
        self.raw.setdefault("cameras", {})
        _normalize_raw(self.raw)
        self._parse()

    def _parse(self) -> _RobotTable:
        data = _mapping("robot", self.raw)
        gripper = data.get("gripper")
        if not isinstance(gripper, dict):
            raise ValueError(f"Expected a gripper mapping, got {gripper!r}")
        mirrors = gripper.get("mirror_joints")
        if not isinstance(mirrors, list):
            raise ValueError(f"Expected a list of mirror_joints, got {mirrors!r}")
        grippers = {
            side.value: GripperSpec(
                command_joint=_lookup("gripper field", gripper, "command_joint"),
                mirror_joints=tuple(mirrors),
                open_m=gripper.get(f"{side.value}_finger_open_pos"),
                closed_m=gripper.get(f"{side.value}_finger_closed_pos"),
            )
            for side in Side
        }
        usd_dir = validated_name("usd_dir", data.get("usd_dir"))
        validated_prim_path("attach_link", gripper.get("attach_link"))
        _mapping("gripper model", _mapping("models", gripper.get("models"))[self.gripper_model])
        articulations = {}
        for arm in _mapping("arms", data.get("arms")).values():
            if unknown := _mapping("arm", arm).keys() - {"name", "prim_root", "position", "quaternion", "controller"}:
                raise ValueError(f"Unknown arm fields: {unknown!r}")
            articulation = ArticulationSpec(
                arm.get("name"), arm.get("prim_root"), f"{usd_dir}/{self.gripper_usd_file}",
                _sequence("position", arm.get("position")), _sequence("quaternion", arm.get("quaternion")),
            )
            if articulation.name in articulations:
                raise ValueError(f"Repeated articulation: {articulation.name!r}")
            articulations[articulation.name] = articulation
        arm_keys = {arm["name"]: key for key, arm in self.arms.items()}
        camera_paths = {k: _mapping("camera", self.cameras[k]).get("prim_path") for k in self.camera_names}
        for name, mount in camera_paths.items():
            if not isinstance(mount, str) or not mount.startswith(("/", "{ENV_REGEX_NS}/", "{ARM:")):
                raise ValueError(f"Invalid camera prim_path for {name}: {mount!r}")
            if mount.startswith("{ARM:"):
                key, _, path = mount.removeprefix("{ARM:").partition("}/")
                arm = _lookup("camera arm", self.arms, key)
                camera_paths[name] = f"{{ENV_REGEX_NS}}/{arm['prim_root']}/{validated_prim_path('camera path', path)}"
            else:
                validated_prim_path(f"camera prim_path for {name}", mount.removeprefix("{ENV_REGEX_NS}").removeprefix("/"))

        fingers = _mapping("fingers", data.get("fingers"))
        overrides = self.gripper_model_config.get("finger_keypoints", {})
        if not isinstance(overrides, dict) or overrides.keys() - fingers.keys():
            raise ValueError(f"Invalid finger_keypoints: {overrides!r}")
        pads = {}
        for key, finger in fingers.items():
            points = overrides.get(key, _mapping("finger", finger).get("keypoints"))
            pads[key] = FingerSpec(key, finger.get("path"), tuple(
                _sequence("keypoints", p) for p in _sequence("keypoints", points)
            ))

        if not isinstance(rows := data.get("manipulators"), dict):
            raise ValueError(f"Expected a manipulators mapping, got {rows!r}")
        manipulators = tuple(self._parse_arm(k, _mapping(k, row), pads, grippers, articulations) for k, row in rows.items())
        counts = Counter(m.side for m in manipulators)
        missing = [side.value for side in Side if not counts[side]]
        repeated = [side.value for side in Side if counts[side] > 1]
        if missing or repeated:
            raise ValueError(f"Manipulator sides: missing={missing}, repeated={repeated}")
        by_side = {m.side: m for m in manipulators}
        return _RobotTable(articulations, arm_keys, camera_paths, manipulators, by_side, {m.name: m for m in manipulators})

    def _parse_arm(self, name: str, row: dict, pads: dict, grippers: dict, articulations: dict) -> Manipulator:
        if unknown := row.keys() - (Manipulator.__dataclass_fields__.keys() - {"name"}):
            raise ValueError(f"Unknown manipulator fields: {unknown!r}")
        if row.get("side") not in Side:
            raise ValueError(f"Invalid side: {row.get('side')!r}")
        _lookup("articulation", articulations, row.get("articulation"))
        attachment = row.get("attach_body")
        attach_body = self.attach_link_name if attachment == "gripper.attach_link" else attachment
        return Manipulator(
            name, Side(row["side"]), row["articulation"], _sequence("arm_joints", row.get("arm_joints")),
            _lookup("gripper", grippers, row.get("gripper")), row.get("eef_body"), attach_body,
            tuple(_lookup("fingers", pads, key) for key in _sequence("fingers", row.get("fingers"))),
            _sequence("home_rad", row.get("home_rad")),
        )

    @property
    def articulations(self) -> dict[str, ArticulationSpec]:
        return self._parse().articulations

    @property
    def manipulators(self) -> tuple[Manipulator, ...]:
        return self._parse().manipulators

    def manipulator_for(self, side: Side) -> Manipulator:
        return self._parse().by_side[side]

    def manipulator_named(self, name: str) -> Manipulator:
        return self._parse().by_name[name]

    def grippers_by_side(self) -> dict[Side, GripperSpec]:
        return {arm.side: arm.gripper for arm in self.manipulators}

    def gripper_for(self, side: Side) -> GripperSpec:
        return self.manipulator_for(side).gripper

    # ---- gripper -------------------------------------------------------
    @property
    def gripper(self) -> dict:
        """Raw gripper block.

        Returns:
            dict: Finger open/closed joint positions (``left_finger_open_pos`` etc.).
        """
        return self.raw["gripper"]

    @property
    def finger_friction(self) -> float:
        """Baseline static/dynamic friction for every finger on both arms."""
        value = float(self.gripper["finger_friction"])
        if value < 0.0:
            raise ValueError(
                f"{self.name} gripper finger_friction must be non-negative, got {value}"
            )
        return value

    @property
    def gripper_model(self) -> str:
        """Selected gripper model name.

        The robot YAML defines available models and selects ``yam`` by default.
        A task can select a configured model with ``robot.gripper.model``.
        """
        model = str(self.gripper.get("model", "yam"))
        if model not in self.gripper.get("models", {}):
            available = sorted(self.gripper.get("models", {}))
            raise ValueError(
                f"Unknown {self.name} gripper model {model!r}; available: {available}"
            )
        return model

    @property
    def gripper_model_config(self) -> dict:
        """Configuration for :attr:`gripper_model`."""
        return self.gripper["models"][self.gripper_model]

    def with_gripper_model(self, model: str) -> "RobotSpec":
        """Return a copy of this specification using ``model`` for its gripper."""
        available = sorted(self.gripper.get("models", {}))
        if model not in available:
            raise ValueError(
                f"Unknown {self.name} gripper model {model!r}; available: {available}"
            )
        data = deepcopy(self.raw)
        data["gripper"]["model"] = model
        return RobotSpec(self.name, data)

    @property
    def gripper_usd_file(self) -> str:
        """Robot USD filename associated with the selected gripper model."""
        usd_file = self.gripper_model_config.get("usd_file")
        if not isinstance(usd_file, str) or not usd_file:
            raise ValueError(
                f"Gripper model {self.gripper_model!r} has invalid usd_file: {usd_file!r}"
            )
        return usd_file

    def finger_open(self, side: str) -> float:
        """Open joint position of one finger.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            float: The finger's fully-open linear joint position in meters.
        """
        return self.gripper_for(Side(side)).open_m

    def finger_closed(self, side: str) -> float:
        """Closed joint position of one finger.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            float: The finger's fully-closed linear joint position in meters.
        """
        return self.gripper_for(Side(side)).closed_m

    @property
    def gripper_delta_per_step(self) -> float:
        """Per-step gripper travel for continuous open/close control.

        Returns:
            float: One twentieth of the magnitude of the open joint position in meters, so a held button
                fully opens the gripper over ~20 control steps.
        """
        return abs(self.finger_open("left")) / 20

    # ---- arms ----------------------------------------------------------
    @property
    def arms(self) -> dict:
        """Raw per-arm block.

        Returns:
            dict: Keyed ``"left"``/``"right"``; each has ``position``, ``quaternion``
                (wxyz), and ``prim_root``.
        """
        return self.raw["arms"]

    @property
    def arm_names(self) -> list:
        """Runtime arm names in manipulator table order.

        Returns:
            list[str]: One name per manipulator.
        """
        return list(self._parse().by_name)

    def arm_position(self, side: str) -> tuple:
        """World base position of one arm.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters, world frame.
        """
        table = self._parse()
        return table.articulations[table.by_side[Side(side)].articulation].position_m

    def arm_quaternion(self, side: str) -> tuple:
        """World base orientation of one arm.

        Args:
            side (str): ``"left"`` or ``"right"``.

        Returns:
            tuple[float, float, float, float]: Quaternion ``(x, y, z, w)``.
        """
        table = self._parse()
        w, x, y, z = table.articulations[table.by_side[Side(side)].articulation].quaternion_wxyz
        return x, y, z, w

    def arm_prim_root(self, arm_name: str) -> str:
        """Scene prim-root name for an arm instance.

        Args:
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).

        Returns:
            str: The prim under ``{ENV}/`` for that arm (e.g. ``"LeftArm"``), as placed
                by :class:`~simscale.envs.yam_bimanual_scene.YamBimanualSceneCfg`.
        """
        table = self._parse()
        return table.articulations[table.by_name[arm_name].articulation].prim_root

    # ---- cameras -------------------------------------------------------
    @property
    def cameras(self) -> dict:
        """Raw cameras block.

        Returns:
            dict: Per-camera ``position`` / ``quaternion_opengl`` / ``intrinsics``,
                plus the shared ``intrinsic_resolution``.
        """
        return self.raw["cameras"]

    @property
    def camera_names(self) -> list:
        """Camera names, in declaration order.

        Returns:
            list[str]: The keys under ``cameras:`` excluding ``intrinsic_resolution``.
        """
        return [k for k in self.raw["cameras"] if k != "intrinsic_resolution"]

    def camera_prim_path(self, name: str) -> str:
        """Scene prim path (mount) of a camera.

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: Its prim path; the parent prim decides world-fixed vs arm-mounted.
        """
        return self._parse().camera_paths[name]

    def camera_lerobot_key(self, name: str) -> str:
        """LeRobot dataset RGB key for a camera (``observation.images.<key>``).

        Args:
            name (str): A camera name from :attr:`camera_names`.

        Returns:
            str: The recorded RGB key suffix (e.g. ``"top_rgb"``).
        """
        return self.raw["cameras"][name]["lerobot_key"]

    def camera_position(self, name: str) -> tuple:
        """Position of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float]: ``(x, y, z)`` in meters.
        """
        return tuple(self.raw["cameras"][name]["position"])

    def camera_quaternion_opengl(self, name: str) -> tuple:
        """Orientation of a camera in the OpenGL convention.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            tuple[float, float, float, float]: Quaternion ``(x, y, z, w)``.
        """
        w, x, y, z = self.raw["cameras"][name]["quaternion_opengl"]
        return x, y, z, w

    def camera_intrinsics(self, name: str) -> dict:
        """Pinhole intrinsics of a camera.

        Args:
            name (str): ``"top"``, ``"left_wrist"``, or ``"right_wrist"``.

        Returns:
            dict: ``{"fx", "fy", "cx", "cy"}`` in pixels.
        """
        return dict(self.raw["cameras"][name]["intrinsics"])

    @property
    def intrinsic_resolution(self) -> tuple:
        """Resolution the camera intrinsics were calibrated at.

        Returns:
            tuple[int, int]: ``(width, height)`` in pixels. Decoupled from the render
                resolution so a render override preserves the field of view.
        """
        return tuple(self.raw["cameras"]["intrinsic_resolution"])

    # ---- fingers / grasp geometry --------------------------------------
    @property
    def finger_keypoints(self) -> dict:
        """Finger-pad keypoints per side.

        Returns:
            dict: ``{"lf": [tip, base1, base2], "rf": [...]}``; each keypoint is a
                3-list in the finger-link frame, after applying the selected
                gripper model's geometry override.
        """
        return {
            finger_key: finger["keypoints"]
            for finger_key, finger in self.fingers.items()
        }

    @property
    def fingers(self) -> dict:
        """Per-finger contact topology and pad geometry.

        Returns:
            dict: ``{finger_key: {"path", "link", "keypoints"}}`` keyed by finger key
                (``"lf"``/``"rf"``). ``path`` is the finger link's prim subpath within an
                arm articulation, ``link`` its last segment (the link name), and
                ``keypoints`` the ``[tip, base1, base2]`` pad points (3-lists) in the
                finger-link frame.
        """
        arms = self.manipulators
        if len({frozenset(m.fingers) for m in arms}) != 1:
            raise ValueError(f"Expected shared fingers, got {[m.fingers for m in arms]!r}")
        return {
            f.key: {"path": f.path, "link": f.link, "sensor_path": f.path,
                    "keypoints": [list(point) for point in f.keypoints_m]}
            for f in arms[0].fingers
        }

    @property
    def attach_link(self) -> str:
        """Arm-relative prim subpath of the end-effector link a grasped object welds to.

        Used by the fixed_joint grasp assist as the joint's arm-side body (the wrist link,
        e.g. ``"arm/link_6"``). A robot property, read from ``gripper.attach_link``.
        """
        return self.raw["gripper"]["attach_link"]

    @property
    def attach_link_name(self) -> str:
        """Last path segment of :attr:`attach_link` (the link name, e.g. ``"link_6"``)."""
        return self.attach_link.split("/")[-1]

    def contact_sensor_name(self, arm_name: str, finger_key: str) -> str:
        """Scene attribute name for one finger's contact sensor.

        Args:
            arm_name (str): Runtime arm name (``"left_arm"``/``"right_arm"``).
            finger_key (str): Finger key (``"lf"``/``"rf"``).

        Returns:
            str: Scene attribute / sensor key, e.g. ``"left_arm_lf_contact"``.
        """
        return f"{arm_name}_{finger_key}{_CONTACT_SENSOR_SUFFIX}"

    def contact_sensor_topology(self) -> dict:
        """Finger contact-sensor layout for every arm.

        Combines the arm prim roots with the finger topology. Consumed by the contact-sensor
        setup (``envs/tasks/yam_bimanual_env_cfg.py``) and the grasp detector (``utils/grasp.py``).

        Returns:
            dict: ``{arm_name: [(sensor_name, prim_subpath), ...]}`` where ``sensor_name``
                is :meth:`contact_sensor_name` and ``prim_subpath`` is
                ``"<prim_root>/<finger_path>"`` (e.g. ``"LeftArm/arm/left_finger"``).
        """
        table = self._parse()
        return {
            arm.name: [
                (self.contact_sensor_name(arm.name, f.key), f"{table.articulations[arm.articulation].prim_root}/{f.path}")
                for f in arm.fingers
            ]
            for arm in table.manipulators
        }

    # ---- grasp detection -----------------------------------------------
    @property
    def grasp_detection(self) -> dict:
        """Grasp-detection thresholds (a gripper property).

        Returns:
            dict: ``{normal_force_thresh, check_pad, pad_min_frac, pad_max_frac}`` (any
                missing key falls back to the detector default).
        """
        return self.raw.get("grasp", {})

    # ---- controller ----------------------------------------------------
    @property
    def controller(self) -> dict:
        """Raw controller block.

        Returns:
            dict: ``{joint: {"stiffness", "damping"}}``.
        """
        return self.raw["controller"]

    @property
    def controller_randomization(self) -> dict | None:
        """Validated reset-time arm gain scales, or None when disabled."""
        config = self.raw.get("controller_randomization", {})
        if not isinstance(config, dict):
            raise ValueError("robot.controller_randomization must be a mapping")
        if set(config) - {"enabled", "kp_scale", "kd_scale"}:
            raise ValueError("Unknown robot.controller_randomization field")
        if not isinstance(config.get("enabled", False), bool):
            raise ValueError("robot.controller_randomization.enabled must be a boolean")
        ranges = {}
        for key in ("kp_scale", "kd_scale"):
            value = config.get(key, [1.0, 1.0])
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float))
                           or not math.isfinite(x) or x <= 0 for x in value)
                    or value[0] > value[1]):
                raise ValueError(f"robot.controller_randomization.{key} must be two positive finite ordered scales")
            ranges[key] = tuple(float(x) for x in value)
        return ranges if config.get("enabled", False) else None

    def controller_gains(self, side: str | None = None) -> dict:
        """Return resolved PD gains keyed by actuator group.

        ``controller`` supplies shared defaults. For ``side="left"`` or
        ``"right"``, apply the assigned articulation's controller as the side override on
        top of those defaults. Set a side override to null to restore shared
        gains in a task profile. Omitting side returns only the shared gains.
        The returned map is independent of this spec and the other arm.
        """
        if side is not None and side not in ("left", "right"):
            raise ValueError(f"Controller side must be 'left' or 'right', got {side!r}")
        gains = deepcopy(self.controller)
        if side is not None:
            table = self._parse()
            side = table.arm_keys[table.by_side[Side(side)].articulation]
            override = self.arms[side].get("controller", {})
            if override is None:
                override = {}
            if not isinstance(override, dict):
                raise ValueError(f"arms.{side}.controller must be a joint-to-gains mapping")
            unknown = set(override) - set(gains)
            if unknown:
                raise ValueError(f"Unknown controller joints for {side}: {sorted(unknown)}")
            gains = deep_merge(gains, override)
        obsolete = {"default", "base", "high_pd"}.intersection(gains)
        if obsolete:
            raise ValueError(
                "Named controller presets are no longer supported; set "
                "robot.controller.<joint>.stiffness/damping directly "
                f"(obsolete keys: {sorted(obsolete)})"
            )
        for joint, values in gains.items():
            if not isinstance(values, dict) or set(values) != {"stiffness", "damping"}:
                raise ValueError(f"Controller {joint} must contain stiffness and damping")
            for field, value in values.items():
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    raise ValueError(f"Controller {joint}.{field} must be finite and non-negative")
        return gains

    # ---- physics -------------------------------------------------------
    @property
    def disable_gravity(self) -> bool:
        """Whether the arms spawn gravity-compensated (no gravity on the robot bodies).

        A robot property, read from the optional ``physics`` block in
        ``configs/robot/<name>.yaml``. Defaults to ``True`` (arms gravity-compensated in
        sim) when unset. The physics scene itself always keeps real gravity; this only
        toggles it on the robot's rigid bodies.

        Returns:
            bool: ``True`` to disable gravity on the arm bodies (the default).
        """
        return self.raw.get("physics", {}).get("disable_gravity", True)


def get_robot(name: str = "yam", overrides: dict | None = None) -> RobotSpec:
    """Load the :class:`RobotSpec` for a named robot from ``configs/robot/<name>.yaml``.

    ``overrides`` is an optional nested dict deep-merged over the parsed YAML before the
    spec is built — the generic channel through which a task can override *any* robot
    property (e.g. ``{"physics": {"disable_gravity": False}}`` or ``{"controller":
    {"joint1": {"stiffness": 60.0}}}``). The spec parses gripper limits after this merge.

    Args:
        name (str): Robot name (the YAML stem under ``configs/robot/``).
        overrides (dict | None): Nested override document deep-merged over the YAML.

    Returns:
        RobotSpec: The parsed, structured spec (with overrides applied if given).
    """
    data = _read_robot_yaml(name)
    if overrides:
        data = deep_merge(data, overrides)
    return RobotSpec(name, data)

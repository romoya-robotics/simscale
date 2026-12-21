"""Scene configuration for the YAM bimanual workstation (table, lighting, cameras, two arms)."""

import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

from simscale.configs import get_task_config, resolve_workstation_usd_path
from simscale.objects.physics import existing_physics, iter_physics_fragments
from simscale.rendering import get_camera_settings
from simscale.robot.yam import ROBOT, build_yam_articulation
from simscale.utils.perception import intrinsics_to_matrix


def _arm_configs(spec) -> dict[str, ArticulationCfg]:
    roots = {name: spec.arm_prim_root(name) for name in spec.arm_names}
    sides = {arm.name: arm.side.value for arm in spec.manipulators}
    if sides != {"left_arm": "left", "right_arm": "right"} or len(set(roots.values())) != 2:
        raise ValueError(f"Invalid YAM arm sides or duplicate roots: {sides=}, {roots=}")
    configs = {}
    for name, side in sides.items():
        arm = build_yam_articulation(spec, side=side)
        arm.prim_path = f"{{ENV_REGEX_NS}}/{roots[name]}"
        arm.init_state.pos = spec.arm_position(side)
        arm.init_state.rot = spec.arm_quaternion(side)
        configs[name] = arm
    return configs


def _camera_spawn(spec, name):
    width, height = spec.intrinsic_resolution
    return sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
        intrinsic_matrix=intrinsics_to_matrix(spec.camera_intrinsics(name)),
        width=width, height=height, f_stop=0.0, projection_type="pinhole", lock_camera=False,
    )


def _restore_default(target, field, previous, current):
    if previous != current and np.array_equal(getattr(target, field), previous):
        setattr(target, field, current)


@configclass
class YamBimanualSceneCfg(InteractiveSceneCfg):
    """IsaacLab scene configuration for the YAM bimanual workstation.

    Contains ground plane, dome light, workstation mesh, two YAM arms, and one tiled
    camera per active robot-spec entry (three by default; optional bottom makes four).

    Each camera renders one tiled batch across the parallel environments. For example,
    ``scene["top_camera"].data.output["rgb"]`` contains uint8 images with shape
    ``(num_envs, height, width, 3)``.
    """

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(semantic_tags=[("class", "ground")]))

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.75, 0.75, 0.75))
    )

    # Workstation geometry (table + walls) - immovable kinematic collider.
    # Uses AssetBaseCfg so it is not managed as a RigidObject at runtime.
    workstation = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workstation",
        spawn=sim_utils.UsdFileCfg(
            # Global YAML default; make_task_env applies the task/mode override.
            usd_path=resolve_workstation_usd_path(
                get_task_config(None)["workstation"]["asset"]
            ),
            rigid_props=existing_physics(UsdPhysicsRigidBodyCfg(kinematic_enabled=True)),
            collision_props=existing_physics(PhysxCollisionCfg()),
        ),
    )

    def __post_init__(self):
        """Configure arms and cameras from the robot's default spec (:obj:`ROBOT`).

        This runs at config-construction (import) time, before any task's YAML is known,
        so it uses the robot defaults. ``make_task_env`` calls :meth:`build_from_spec`
        again with the task's (possibly overridden) spec to apply per-task robot config.

        Contact sensors are NOT added here by default; call
        YamBimanualEnvCfg.configure_contact_sensors(detect_map) after construction,
        where detect_map is the per-arm grasp-target map {arm: [object, ...]}.
        """
        self.build_from_spec(ROBOT)

    def restore_calibration(self, previous, spec) -> None:
        """Update robot defaults while preserving scene overrides on individual fields and joints."""
        defaults = _arm_configs(previous)
        for name, source in _arm_configs(spec).items():
            arm = getattr(self, name)
            old = defaults[name]
            _restore_default(arm, "prim_path", old.prim_path, source.prim_path)
            _restore_default(arm.init_state, "pos", old.init_state.pos, source.init_state.pos)
            _restore_default(arm.init_state, "rot", old.init_state.rot, source.init_state.rot)
            _restore_default(arm.spawn, "usd_path", old.spawn.usd_path, source.spawn.usd_path)
            for body in iter_physics_fragments(arm.spawn.rigid_props, PhysxRigidBodyCfg):
                _restore_default(body, "disable_gravity", previous.disable_gravity, spec.disable_gravity)
            for group, actuator in source.actuators.items():
                for field in ("stiffness", "damping"):
                    values = getattr(arm.actuators[group], field)
                    if not isinstance(values, dict):
                        continue
                    old_values = getattr(old.actuators[group], field)
                    for joint, value in getattr(actuator, field).items():
                        if values.get(joint) == old_values[joint]:
                            values[joint] = value
        for name in spec.camera_names:
            camera = getattr(self, f"{name}_camera", None)
            if camera is None:
                continue
            pose = camera.offset if isinstance(camera, CameraCfg) else camera.init_state
            _restore_default(camera, "prim_path", previous.camera_prim_path(name), spec.camera_prim_path(name))
            _restore_default(pose, "pos", previous.camera_position(name), spec.camera_position(name))
            _restore_default(pose, "rot", previous.camera_quaternion_opengl(name), spec.camera_quaternion_opengl(name))
            if (previous.camera_intrinsics(name) != spec.camera_intrinsics(name)
                    or previous.intrinsic_resolution != spec.intrinsic_resolution):
                old_spawn, new_spawn = _camera_spawn(previous, name), _camera_spawn(spec, name)
                for field in ("focal_length", "horizontal_aperture", "vertical_aperture",
                              "horizontal_aperture_offset", "vertical_aperture_offset"):
                    _restore_default(camera.spawn, field, getattr(old_spawn, field), getattr(new_spawn, field))

    def build_from_spec(self, spec, *, renderer_cfg=None):
        """(Re)build the two arms and the cameras from a :class:`RobotSpec`.

        Everything scene-side that derives from robot calibration is read from ``spec``
        here — arm articulation (gains, gravity), arm base poses, and camera
        intrinsics/poses. Calling this with a task-overridden spec is what makes those
        properties per-task; it fully replaces any previously built arms/cameras.

        Args:
            spec (RobotSpec): The robot spec (defaults or task-overridden) to build from.
            renderer_cfg: Renderer configuration shared by the camera views.
                Each sensor receives its own copy. Defaults to the session settings.
        """
        for name, arm in _arm_configs(spec).items():
            setattr(self, name, arm)

        print(f"[INFO] Left arm: pos={spec.arm_position('left')}, quat={spec.arm_quaternion('left')}")
        print(f"[INFO] Right arm: pos={spec.arm_position('right')}, quat={spec.arm_quaternion('right')}")

        # The task factory applies per-task and CLI overrides after scene construction.
        rendering = get_task_config(None)["rendering"]
        if renderer_cfg is None:
            renderer_cfg = get_camera_settings().make_renderer_cfg()

        # One Camera per camera in the robot config (spec.camera_names). Each camera's
        # mount is its prim_path (a world prim, or under an arm link so it follows the arm);
        # adding a camera is a config entry, not code. Scene attribute = "<name>_camera".
        for name in spec.camera_names:
            setattr(self, f"{name}_camera", CameraCfg(
                prim_path=spec.camera_prim_path(name),
                update_period=0.0,
                height=rendering["render_height"],
                width=rendering["render_width"],
                data_types=["rgb"],
                renderer_cfg=renderer_cfg.copy(),
                spawn=_camera_spawn(spec, name),
                offset=CameraCfg.OffsetCfg(
                    pos=spec.camera_position(name),
                    rot=spec.camera_quaternion_opengl(name),
                    convention="opengl",
                ),
            ))

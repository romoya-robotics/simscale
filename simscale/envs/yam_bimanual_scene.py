"""Scene configuration for the YAM bimanual workstation (table, lighting, cameras, two arms)."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxCollisionCfg

from simscale.configs import get_task_config, resolve_workstation_usd_path
from simscale.objects.physics import existing_physics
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

    def sync_arms_and_sensor_paths(self, spec) -> None:
        """Restore arm poses, controller gains and sensor paths without replacing task settings."""
        for name, source in _arm_configs(spec).items():
            arm = getattr(self, name)
            arm.prim_path = source.prim_path
            arm.init_state.pos = source.init_state.pos
            arm.init_state.rot = source.init_state.rot
            for group, actuator in source.actuators.items():
                arm.actuators[group].stiffness = actuator.stiffness
                arm.actuators[group].damping = actuator.damping
        for sensors in spec.contact_sensor_topology().values():
            for name, subpath in sensors:
                if (sensor := getattr(self, name, None)) is not None:
                    sensor.prim_path = f"{{ENV_REGEX_NS}}/{subpath}"
        for name in spec.camera_names:
            if (camera := getattr(self, f"{name}_camera", None)) is not None:
                camera.prim_path = spec.camera_prim_path(name)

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

        # Camera intrinsics were calibrated at this (width, height); the pinhole spawn cfg
        # uses it to convert intrinsics to focal length/aperture, decoupled from render res.
        calib_width, calib_height = spec.intrinsic_resolution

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
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=intrinsics_to_matrix(spec.camera_intrinsics(name)),
                    width=calib_width,
                    height=calib_height,
                    f_stop=0.0,
                    projection_type="pinhole",
                    lock_camera=False,
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=spec.camera_position(name),
                    rot=spec.camera_quaternion_opengl(name),
                    convention="opengl",
                ),
            ))

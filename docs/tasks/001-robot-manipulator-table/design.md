# 001 Robot manipulator table: design

Reviewed against: `docs/tasks/001-robot-manipulator-table/prd.md` 7347d3c0367c9e19893694944174dd14d8371dbc

## Answer

The shared code reads the manipulator table as frozen records and resolves names to PhysX indices once at startup.
The 47 work items merge in this order. Merge 001.1 through 001.7, then 001.30 through 001.47, then 001.8 through 001.29.
Keep all existing criterion IDs. Use a new branch for 001.8. Leave the branch of closed PR #106 intact.

## Data shapes

The manipulator records are frozen dataclasses in `simscale/robot/manipulator.py`. Each one checks its values in `__post_init__` and raises `ValueError` that names the bad value.

| Type | Field | Type and unit |
| --- | --- | --- |
| `Side` | enum | `LEFT`, `RIGHT` |
| `GripperSpec` | `command_joint` | `str` |
| | `mirror_joints` | `tuple[str, ...]` |
| | `open_m` | `float`, metres. Not equal to `closed_m`. |
| | `closed_m` | `float`, metres |
| `FingerSpec` | `key` | `str` |
| | `path` | `str`, prim path relative to the default prim of the robot USD. Its last segment is the body name. |
| | `keypoints_m` | 3 points of `tuple[float, float, float]`, metres in the finger frame: the tip, then 2 base points. The tip differs from the midpoint of the base points, because the grasp code divides by that distance. |
| `Manipulator` | `name` | `str`, the table key, such as `left_arm` |
| | `side` | `Side` |
| | `articulation` | `str`, a key of the articulation table |
| | `arm_joints` | `tuple[str, ...]`, at least 1 |
| | `gripper` | `GripperSpec` |
| | `eef_body` | `str` |
| | `attach_body` | `str` |
| | `fingers` | `tuple[FingerSpec, ...]`, at least 1 |
| | `home_rad` | `tuple[float, ...]`, radians, 1 value for each arm joint |
| `ArticulationSpec` | `name` | `str` |
| | `prim_root` | `str` |
| | `usd_path` | `str`, the robot USD file, relative to the repo root |
| | `position_m` | `tuple[float, float, float]`, metres in the world frame |
| | `quaternion_wxyz` | `tuple[float, float, float, float]`, unit length |
| `SimulationSpec` | `physics_dt_s` | `float`, seconds, above 0 |
| | `decimation` | `int`, at least 1 |
| `ManipulatorIndices` | `arm_joint_ids` | `tuple[int, ...]`, PhysX order |
| | `gripper_joint_id` | `int` |
| | `mirror_joint_ids` | `tuple[int, ...]` |
| | `eef_body_id` | `int` |
| | `attach_body_id` | `int` |
| | `finger_body_ids` | `tuple[int, ...]` |
| `ActionLayout` | `manipulators` | `tuple[Manipulator, ...]`. The layout derives `dim`, each arm slice, and each gripper column from it. |

A `Manipulator` also rejects a joint name that it repeats.

This task covers only bimanual robots. For every table, `RobotSpec` requires exactly one manipulator with `Side.LEFT` and one with `Side.RIGHT`. During parsing, it reports all side errors in one `ValueError`. The error identifies exactly which sides are missing and which are repeated. `RobotSpec` preserves the input order for valid tables.

`RobotSpec.manipulator_for(side)` returns the matching manipulator. At runtime, `robot.arm(side)` returns the corresponding arm. Work items write `robot.arm(Side.LEFT)` where the stack branches write `robot.left_arm`.

When `RobotSpec` parses the table, it reads the joint and body names of each articulation's USD file with `pxr`. It raises one `ValueError` that names each missing joint or body of each manipulator. The same error names each arm joint and each gripper joint without controller gains or an effort limit. Startup builds `RobotSpec` before any Isaac Lab articulation config, so a wrong name stops startup with this error. This is `inferred` from `origin/stack/05-registry-builder`, where the scene builds each articulation config from the spec. Isaac Lab would otherwise fail first, on 1 articulation. `resolve_matching_names_values({"joint1": 0.0, "joint9": 0.0}, ["joint1", "joint2"])` raises its own `ValueError`, which is `verified`. The YAM effort limits are now in the local `EFFORT` map of `build_yam_articulation`, at `simscale/robot/yam/yam.py:48`. They move to the controller block of `yam.yaml`, so the builder reads only checked values.

`GripperSpec` gives these members. Callers make no direction compare of their own. For YAM, each method uses the same float operations as the code that it replaces, so each YAM result stays bit-equal. For the mirror gripper, each method swaps the operator and the sign.

- `closure(position_m)` is 0 at open and 1 at closed. The "Decision for the human" section says why it has no caller outside its test.
- `opens(previous_m, command_m, margin_m)` is true when the command moves toward open by more than `margin_m`. For YAM, it computes `command_m < previous_m - margin_m`, as at `hang_mug_on_tree_manager.py:189` and `put_charger_in_drawer_manager.py:502`.
- `closes(previous_m, command_m, margin_m)` is true when the command moves toward closed by more than `margin_m`. For YAM, it computes `command_m > previous_m + margin_m`, as at `put_charger_in_drawer_manager.py:503`.
- `opened_by(previous_m, command_m, delta_m)` is true when the command moves toward open by at least `delta_m`. For YAM, it computes `previous_m - command_m >= delta_m`, as at `put_charger_in_drawer_mimic_env.py:482-484` and `:488`.
- `grasp_limit_m(measured_m, extra_m)` is the furthest grasp command toward closed. For YAM, it computes `torch.clamp(measured_m + extra_m, max=closed_m)`, as at `yam_bimanual_env.py:610-613`.
- `past_limit(command_m, limit_m)` is true when the command is beyond the limit toward closed. For YAM, it computes `command_m > limit_m`, as at `yam_bimanual_env.py:616-617` and `:634-639`.

A signed distance compared with a margin is not bit-equal. In float32, with a previous position of -0.02 and a step of 1e-6, `command < previous - 1e-6` gives `False` and `previous - command > 1e-6` gives `True`. This is `verified` with `torch`. So the methods keep the operators of the current code.

`resolve_indices(manipulators, articulations)` takes all manipulators of the robot and, for each articulation name, its PhysX joint names and body names. It returns the `ManipulatorIndices` of each manipulator. It raises one `ValueError` that names each missing name of each manipulator. `simscale/robot/robot.py` calls it once at startup with every articulation of the scene.

The YAM names in data files keep their current values. `simscale/robot/manipulator.py` is the only module that builds them.

- The HDF5 observation keys are `<manipulator name>_joint_pos` and `<side>_gripper_state`, such as `left_arm_joint_pos` and `left_gripper_state`.
- The LeRobot feature names are `<side>_joint<n>.pos` for arm joint `n`, counted from 1 in table order. The gripper feature is `<side>_finger.pos`.
- `<side>_finger.pos` holds the position of the command joint of that side's gripper. This is the meaning of "the joint that its name gives" in T14. For YAM, the command joint is `left_finger` on both arms, as at `2daf695`.
- The LeRobot segment keys are `<side>_arm` and `<side>_gripper`.

## Designs compared

| Design | Cost | Label |
| --- | --- | --- |
| A. A manipulator table in the robot config, parsed into frozen records. Generic code reads records and indices that are resolved once at startup. | About 10,100 changed lines in 47 work items, from the estimates below. Each new robot adds 1 YAML table and 1 builder. | `estimate` |
| B. Keep positional constants, but move them into 1 layout class for each robot, such as `YamActionLayout` and `OpenArmActionLayout`. | Each site in the original T11 prototype still needs the right class. Each new robot adds a class and a branch at each site that differs. A missing branch reads the wrong joint with no error. | `inferred` from the T11 prototype run |
| C. Use Isaac Lab `SceneEntityCfg` joint and body name patterns at each site, with no table. | Each site repeats the YAM names, so a new robot edits each site. Isaac Lab has no record for the action layout or the gripper direction, so R2 and R4 need their own code anyway. | `inferred` from the T11 prototype run |

The original T11 prototype found 430 sites in 34 files at `d1d1146` and 159 in 29 files on `origin/stack/21-drop-spec-side-accessors`. These `verified` counts predate 001.8.

## Chosen design and why

Only design A lets a developer add a robot without changing shared code for joint, body, articulation, or action access. R3 defines shared code. The table owns the names, and `resolve_indices` finds each index once. Startup rejects unknown names under R5. Designs B and C repeat robot details at each use. Robot selection is out of scope, so the YAM scene imports its builder directly.

The stack branches `stack/03` to `stack/21` on `origin` hold a first version of design A. The work items reuse that code with these changes:

- The records use units in their field names and a `Side` enum, as `AGENTS.md` asks.
- `ActionLayout` is a frozen dataclass.
- `resolve_indices` covers all articulations in one call and reports the missing names of all manipulators. This is T8.
- Except for `GripperSpec.closure` under T9, each new runtime type or method arrives with its first caller outside tests.
- Each new T11 type or helper arrives with a caller in the same PR. Both belong in `tests/`.
- Each work item deletes the accessors and YAML keys that it makes unused.
- `SimulationSpec` drops `use_newton_actuators`, `enhanced_determinism`, and `device`. Only OpenArm needs them, and OpenArm is out of scope.
- Work item 001.18 moves the sysid time step with the robot timing. At `stack/10-robot-timing:simscale/sysid/task_settings.py:50`, sysid still reads `settings["dt"]`, which that branch removes. This is `verified` by `git show` on that line.
- The task fixes the sites that the stack does not fix before `stack/76`. Examples are `simscale/robot/bimanual_robot.py:26`, `simscale/sysid/numerics.py:46`, and the eef keys in the 3 Mimic env configs.
- The tree lift joint of `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py:321` comes from the task config. `stack/13` uses a fixed index there.
- At `stack/15-mimic-single-ik:simscale/envs/mimic/yam_mimic_env.py:47`, the code adds the PhysX floating-base offset of 6 to each joint id. The work item names it `PHYSX_BASE_DOF`, because it is a PhysX fact and not a YAM fact.

## Decision for the human

T9 requires `GripperSpec.closure` to return 0 at open and 1 at closed. Only `tests/test_robot_table.py` calls `closure` in the stack. The OpenArm scripts call `position`. This is `verified` with `git grep -nE '\.closure\(|\.position\(' origin/stack/76-sysid-robot-timing`. Merging this design confirms the T9 exception to the rule against unused code. Removing T9 requires a change to `prd.md`.

## Module boundaries

| Module | Owns | Parses external data |
| --- | --- | --- |
| `simscale/configs/robot/yam.yaml` | The YAM articulation table, manipulator table, controller gains, effort limits, and simulation timing. | No |
| `simscale/configs/tasks/*.yaml` | Task settings. A task file may name YAM joints and articulations, because it is a YAM task config. | No |
| `simscale/robot/manipulator.py` | The records, `resolve_indices`, `ActionLayout`, and the data-file key formats. It imports no Isaac Lab module. | No |
| `simscale/robot/spec.py` | `RobotSpec`. It reads the robot YAML and builds the records. It checks the table names against the robot USD. | Yes. This is the only parser of the robot YAML. |
| `simscale/robot/yam/` | The YAM articulation builder and YAM asset files. | No |
| `simscale/robot/robot.py` | The runtime arms. It calls `resolve_indices` once at startup. | No |
| Other shared code outside `scripts/checks/` | Reads records, runtime indices and config names. The policy loader checks module names before import. | Yes, for policy and model inputs. |
| `scripts/checks/` | The Isaac Sim checks, their golden files, and the vendored demo data. | Yes. Each check reads its inputs and golden files. |
| `tests/test_no_fixed_robot_names.py` | T11 discovery, live tests, repository scan, review entries, temporary loader exceptions and `PENDING`. | Yes. It reads tracked Python files as syntax trees. |
| `tests/t11_sites.py` | Shared paths, names, widths, attributes and literals. | No |
| `tests/t11_imports.py` | Module exports, imports and callback destinations. | No |
| `tests/t11_reviews.py` | Exact matches for exemptions and reported sites. | No |
| `tests/test_t11_*.py` | Component tests and regression inputs. | No |
| `tests/t11_bindings.py` | Source definitions, aliases and argument bindings. | No |
| `tests/t11_targets.py` | Import targets and uses of the sysid task table. | No |
| `tests/t11_indices.py` | Array axes, fixed indices and evidence for shape exemptions. | No |

`packages/joylo`, `packages/robot_control`, and `scripts/run_yam_hardware.py` are out of scope, as `prd.md` says. T11 does not check them.

## Checks

Each command runs from the repo root. The unit test commands use `discover`, because the locked dependency `draccus` installs a `tests` package that hides the repo's `tests` folder. This is `verified`: `python -m unittest tests.test_table_config` fails at `7fbb341`, and `python -m unittest discover -s tests -p test_table_config.py` passes. Each test and check is `proposed` until its work item adds it.

| ID | Check |
| --- | --- |
| T1 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T2 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T3 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T4 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T5 | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| T6 | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| T7 | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| T8 | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| T9 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T10 | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| T11 | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| T12 | `uv run --locked python scripts/checks/check_yam_replay.py --headless` |
| T13 | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |
| T14 | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |
| T15 | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |
| T16 | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |

### Unit tests

- `test_check_common.py` checks replay inputs, units, array comparisons and runner commands.
- `test_resolve_indices.py` uses a test robot with 2 manipulators of 7 arm joints each. Its 1 articulation lists the joints as left 1, right 1, left 2, right 2, and so on. A second case uses the 2 YAM articulations and a missing name in each one.
- For T8, `test_robot_table.py` parses a YAM table with a wrong joint name on the left and a wrong body name on the right. The wrong joint has no gains. It checks that 1 `ValueError` names both names and the joint without gains. It reads `simscale/robot/yam/arm/yam.usd`.
- `test_gripper.py` builds the YAM gripper, with `open_m` -0.0475 and `closed_m` 0.0, and its mirror, with `open_m` 0.0475 and `closed_m` 0.0. For mirrored inputs, it checks that `grasp_limit_m` gives mirrored positions. It checks that `closure`, `past_limit`, `opens`, `closes`, and `opened_by` give equal results.
- `test_gripper.py` also parses `simscale/envs/tasks/yam_bimanual_env.py`, `simscale/envs/tasks/hang_mug_on_tree_manager.py`, `simscale/envs/tasks/put_charger_in_drawer_manager.py`, and `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`. It fails on each `<`, `>`, `<=`, or `>=` compare with an operand whose source text holds `_command` or `gripper_idx`. On `origin/main`, this finds the 9 direction compares that the methods above replace, and no other compare. This is `verified` with `ast` on those files. So each grasp check and each gripper command of T10 goes through a method that the test checks with mirrored inputs.

### The T11 test

`test_no_fixed_robot_names.py` parses tracked shared Python files with `ast` under R3. Each `simscale/robot/<robot>/` package has a matching `simscale/configs/robot/<robot>.yaml`. Only direct matches for `scripts/checks/check_yam_*.py` are exempt among checks. The helper, runner and `check_robot_timing.py` remain shared.

- Launch YAM checks only in child processes. Reject in-process loads even in `PENDING`. Check imports, `import_module`, `__import__`, `runpy` and file loaders such as `spec_from_file_location` and `exec_module`. Cover aliases, literal paths, relative and parent imports, bare and qualified names, and `fromlist`.
- Prove that computed targets exclude YAM checks. The sysid task table fixes its targets. Only the existing policy and model imports in `worker.py` and `yam_policy_wrapper.py` may lack proof until 001.26.

#### What the scanner follows

T11 follows references between source locations. Consider two functions that call each other with `v[1:]`. Tracing every call can extend the expression forever, even when the actual string gets shorter.

Parse the tracked sources once without importing them. Use all tracked Python providers under `scripts/` and `simscale/` to resolve names. Report violations only in shared files. An exempt provider can still expose a loader to a shared caller.

Use frozen records for definitions and uses. Identify each by file, scope, line and column. Keep the symbol and any selected attribute or literal key with its definition. Keep call arguments separate from names in the scope.

Resolve a reference once at the point of use. Both target and index checks read the resulting definitions.
Do not let either check resolve aliases again against later assignments.
Keep a value read from a container separate from a reference to the container.
For each call, propagate returned references and writes to shared containers back to the caller.
Distinguish a missing proof from a proven safe use. When proof is missing, apply the target and index rules below.

- Link each use to the definitions that can reach it. Include re-exports, shadowing, methods, constructors and callbacks stored on objects.
- Evaluate arguments in Python order. Bind known unpacked sequences and mappings like their explicit arguments. Distinguish a copied entry from a live reference to a container.
- Replace an entry only on a definite write or deletion. Keep all possible sources after a conditional change.
- Derive bindings from source locations, literal keys and selectors in the parsed files. Represent other keys by one unknown case.
- At each use, add each possible definition once. Revisit dependents only when a new definition reaches the use. A cycle cannot create a new location. Check review counts after the sets settle.

#### How T11 checks a target

Follow each loader, loader module, specification and sysid task table through the bindings above. A matching method name alone does not identify a loader.
For `exec_module`, check each possible receiver. If any receiver is unresolved, reject the call and report the missing receiver identity.
Check the target of each known loader. A proven unrelated receiver contributes no loader target.

| Value | Allowed use | Failure |
| --- | --- | --- |
| Import or loader | Every possible target excludes the YAM checks, subject to the two temporary exceptions above. | A YAM target or an unresolved target. Include parent imports by `find_spec`. |
| File loader or module specification | Construction with a proven target and use of that unchanged target. | Reinitialization, attribute writes, writes through a namespace or transfer to code with unknown effects. |
| `simscale.sysid.task_settings.TASKS` | The reviewed literal definition, lookup, iteration, independent copies and helpers proven to read only. | Mutation, replacement of the module binding or transfer to code with unknown effects. Include writes through `vars` and `__dict__`. |

Verify the literal keys and entries and the assignment that supplies `stem` to the computed import. Reject any change to the reviewed targets. Treat a saved mutator as a reference to its table. A shallow copy still shares the objects inside it. Keep `simscale.datasets.hub.TASKS` separate.

In 001.26, a checked loader can prove exclusion for a computed name. Verify that every path to the import validates the same name and rejects YAM checks. Reject missing or bypassed validation. Require a new review if the validation changes.

If T11 cannot prove a use safe, reject it at the shared source location. Name the expression and the missing proof. Apply this rule to the protected values above and to unresolved receivers of `exec_module`. An unrelated recursive function needs no target proof.

#### The six site rules

A boundary means no adjacent letter or digit. The scan reports six kinds of site.

1. A name. This is a string constant that holds a YAM name with a boundary. String constants include docstrings and the text parts of f-strings. The YAM names are these:
   - each joint and body name in `simscale/robot/yam/arm/yam.usd`, with a separate rule below for the root body `arm`. These are `joint1` to `joint6`, `rootJoint_arm`, `left_finger`, `right_finger`, `link_1` to `link_6`, `camera_mount`, `camera_frame`, and `camera_d405`.
   - the articulation names `left_arm` and `right_arm`, and the prim roots `LeftArm` and `RightArm`
   - the text `joint[1-6]`, which is a joint name pattern
2. An attribute. This is an attribute access named `left_arm` or `right_arm`, such as `self.robot.right_arm`.
3. A built name. This is a string constant in an f-string or a `+` expression that starts with `_arm` and has a boundary after it. A built name is also a string constant that ends with `joint` or `link_`, before a replacement field of an f-string. An example is `f"joint{i}"`. The same holds before a value that is not a constant in a `+` expression. `simscale/robot/manipulator.py` is exempt from this rule, because it builds the data-file keys.
4. A width. This is an integer constant 6, 7, 12, 13, or 14. These cases are exempt:
   - a constant inside a keyword argument named `num_envs`, `figsize`, or `eef_subtask_constraint_tuple`
   - the upper bound 7 of a slice `3:7`, which selects the quaternion of a 7-value pose
   - a constant in a module-level assignment to a name in `NOT_WIDTHS`. The test holds `NOT_WIDTHS`, the pairs of file and name whose value is not a robot width. They are `PHYSX_BASE_DOF` in `simscale/envs/mimic/yam_mimic_env.py`, the PhysX floating-base offset, and `DAMPING_RETRIES` in `simscale/sysid/numerics.py`, the retry count of the fit.
5. A literal. This is a list or tuple display of exactly 6, 7, 12, 13, or 14 numbers. It is also a subscript whose index is such a tuple, such as `np.r_[80, 80, 80, 40, 10, 10, 5, 5, 5, 1.5, 1.5, 1.5]`.
6. An index. Match a vector word below at a boundary in the indexed expression or through a local alias. Report constant integer indices and slice bounds, including negative values. Check single indices and every selector that can select a joint, body or action column. Also check the last selector that consumes an input axis. Treat `actions[0][1]` as `actions[0, 1]` for a two-dimensional array. Apply the exemptions below at every rank.
   - Resolve integer and `slice` constants through aliases, imports and re-exports, including class attributes from exempt providers. Apply the same rules as for literal selectors. Report each fixed column read or write at the shared subscript.
   - For `limits`, check fixed joint selectors even when the expression omits the component selector. Exempt the selector of the lower or upper component.
   - For body vectors, check every body selector. After an integer removes the batch axis, the first remaining selector can select a body.
   - A value whose text ends in `.shape` is exempt.
   - Exempt `:3`, `0:3`, `3:` or `3:7` on the component axis of a seven-value pose. Check other fixed body components unless a reviewed exemption applies. The pose exemption never applies to joint, action or sysid vectors.
   - The vector words for joints are `joint_pos`, `joint_vel`, `joint_acc`, `joint_effort`, `joint_stiffness`, `joint_damping`, and `arm_joint`.
   - The vector words for bodies are `body_pos`, `body_quat`, `body_pose`, `body_link_pose_w`, `body_lin_vel`, `body_ang_vel`, `body_vel`, and `body_state`.
   - The vector words for actions are `action`, `actions`, `processed_actions`, and `state_history`.
   - The vector words for sysid are `q`, `qs`, `q_des`, `qd`, `gains`, `kp`, and `kd`.

Kind 1 reports `"arm"` in body lookups such as `robot.body_names.index("arm")`. It ignores the word in prose and config keys.

#### How T11 distinguishes a component from a robot index

Track the ordered roles of the axes separately from loader bindings. Use batch, joint, body, action, component and unknown. The two limit components are lower and upper. Derive roles from the source array and its shape. Use explicit dimensions, including constant arithmetic, and the layouts of known simulator fields. A vector word identifies a candidate, but cannot establish its rank.

| Source shape | Selection | Result |
| --- | --- | --- |
| Joint and two limit components | `joint_pos_limits[:, 0]` | Allow the lower limit for every joint. |
| Batch, joint and two limit components | `joint_pos_limits[:, 0]` | Report the first joint in every batch row. |
| Batch and seven pose components | `body_pose[:, :3]` and `body_pose[:, 3:7]` | Allow the position and quaternion. |
| Batch, body and seven pose components | `body_pose[:, :3]` | Report the first three bodies. |
| Body and component after `row = body_pose[env]` on the preceding array | `row[0, :]` | Report the same body selection as `body_pose[env, 0, :]`. |
| Joint and component after `row = joint_pos_limits[env]` on the batched array | `row[0, :]` | Report the same joint selection as `joint_pos_limits[env, 0, :]`. |

An integer selects and removes one input axis. A slice selects and retains one. `None` and `np.newaxis` add an output axis without consuming an input axis. Expand an ellipsis and omitted trailing slices against the known rank. Preserve axis roles across aliases, chained indexing and equivalent tuple indexing. A list of batch rows retains a batch axis. Joining rows of the same pose layout preserves the component axis.

Report a fixed selector if any possible layout selects a joint, body or action column there. Require evidence for every layout that permits an exemption. When evidence is missing, report the unresolved fixed selection. Neither the number of selectors nor the name of a producer proves a layout.

For example, consider `joint_pos_limits[0, :, 1]` and `body_pose_w[0, :, :3]`. With batch, joint or body, and component axes, both select components in one batch row. With another batch axis before the joint or body axis, they select joint 1 and the first three bodies. The trailing component axis remains intact. Report both selections for the four-axis layout, for a choice between these layouts and for an unknown layout.

For a two-dimensional action array, `actions[:, 1, None]` and `actions[:, 1]` select the same fixed action column. Report both.

Flag single indices such as `q[3]`, `kp[5]` and `actions[7]`. Exempt only proven non-column uses such as batch rows, time steps or Cartesian gains. Record each such exemption and computed load by file, function, expression and reason. Require exactly one match per entry. Reject missing, duplicate or unreviewed entries even in `PENDING`. Review changes to shapes or targets.

In 001.8, set `PENDING` to the 36 distinct paths in the [work items table](#work-items). Scan all tracked shared Python files, including those in `PENDING`. Through 001.28, require the paths with reported sites to match `PENDING` exactly. Fail on any missing or extra path. In 001.29, delete `PENDING` and require zero sites. Verify failure on the last six files before fixing them.

The work items section names the item that removes each file. That item clears each remaining site of the file, docstrings included, and its estimate holds those lines. The prototype ran on each stack branch from `stack/03` to `stack/21`. The table gives each file to the item whose stack change clears its last site. A file that no stack change clears goes to an item that changes it for other reasons.

The test finds these 6 kinds of site. It does not prove that no fixed position is left, because other code can hide one. An example is `plt.subplots(2, 3)` at `scripts/fit_sim_gains_isaaclab.py:160`, which makes 1 plot for each of 6 joints. Work item 001.15 changes it. Each work item removes each fixed position that it finds, also outside these kinds.

A work item adds no site to a file outside `PENDING`.

### The Isaac Sim checks

These rules apply to each Isaac Sim check in `scripts/checks/`:

- Each check runs the code that it covers through the functions and the command-line options that exist at `2daf695`. Its work item chooses the exact options, and the criteria of that item prove them.
- PhysX runs on the CPU device with seed 0. A GPU that the locked Isaac Sim version supports renders the cameras with the `isaac_rtx` renderer.
- The replay, LeRobot, demo, and Mimic generation checks turn the grasp clamp on, so the baseline runs the clamp code. Each other check keeps the clamp setting that its code has at `2daf695`.
- Each check prints the Isaac Sim version and the GPU model. It passes its exit status to `SimulationApp.close`.
- Copy each retained simulation value into memory the check owns in the statement that reads it.
- Each check except `check_robot_timing.py` and `check_yam_benchmark.py` compares its outputs with its golden files in `scripts/checks/data/golden/`. The tolerance is 0 for each value.
- Each baseline work item writes its golden files with `--write-golden`. `--write-golden` exits non-zero when `simscale/` or `scripts/` differ from `2daf695` outside `scripts/checks/`. So each golden file records the code of `2daf695`. No later work item lists a golden file, so no later work item can change one.
- A work item that renames or deletes a function that a check calls also changes that check, and lists it. It never changes what the check compares.
- Each golden file is binary, so it counts as zero lines.
- Each check takes `--repeat`, which runs it twice and fails when the 2 runs differ in any value.
- Each check asserts the `metersPerUnit` and the up axis of each layer that its stage uses, except anonymous layers. `check_common.py` holds the expected value of each layer. `gate_horizontal_bar.usd` and `gate_vertical_bar.usd` of the workstation expect 0.01 and Y. Each other layer expects 1.0 and Z. This is `verified` with `UsdGeom.GetStageMetersPerUnit` and `UsdGeom.GetStageUpAxis` on each layer of `yam.usd`, `cooking_pot_000000.usd`, `induction_cooktop_000000.usd`, and `workstation_table_collision.usda`.
- Each check that renders asserts that each camera renders at least 1 frame in each step.

| Check | What it covers | What it compares |
| --- | --- | --- |
| `check_yam_replay.py` | The YAM env, an open-loop replay of each of the 3 action sequences in `simscale/evaluation/programs/data/pot_000000.npz`, and HDF5 recording. The pot and cooktop start at the poses of that file. | Each joint target at each control step. Each dataset in the HDF5 file, with its key, shape, dtype, and values. The physics time step 0.00833333333333 s and the decimation 4. |
| `check_yam_lerobot.py` | `scripts/replay_data.py` exports all three episodes of `yam_replay.hdf5` in action mode. | Each exported joint position must match its live measurement before the action. The feature names, shapes, fps, actions, and joint positions must match the `2daf695` export. See 001.2. |
| `check_yam_demos.py` | `scripts/replay_data.py` in action mode on the vendored teleop demo of each of the 3 tasks, with LeRobot export. | Each value of each export. |
| `check_yam_mimic.py` | `scripts/mimic/annotate_demos.py` on each vendored teleop demo, `scripts/mimic/generate_dataset.py` with 1 trial on each vendored annotated demo, and the single-env and batched IK of the pot Mimic env. | The subtask boundaries, each generated dataset, and each IK action. |
| `check_yam_sysid.py` | `scripts/fit_sim_gains_isaaclab.py`: its `--test` recording, and a short fit on a recording of each YAM arm. | The fitted gains and the cost. |
| `check_yam_viewports.py` | The camera viewports that `scripts/launch_follower.py` opens, so the check needs a display. A pot env reset with domain randomization, the material properties stage, `randomize_robot_arms`, and the robot tint on. | Each viewport renders at least 1 frame in each step. Each gripper has one grasp beam after a teleoperation step. The set of prims under each robot prim root that the properties stage and the tint change. Each robot prim root has at least 1 such prim. |
| `check_yam_teleop.py` | The teleop RPC server and the handlers of the portal server, called in-process. The targets are action sequence 0 of `pot_000000.npz`. The portal server binds its socket when it starts, and the check sends no data over it. | Each joint target and each joint position that the RPC returns. |
| `check_yam_policy.py` | `PotProgram` through `YamActionChunkPolicy`, closed loop, for 1 episode on each of the 3 sequences. | Each action at each step. |
| `check_robot_timing.py` | The YAM env, and an env for a copy of the YAM spec with `physics_dt_s` 0.001 and `decimation` 25. | The physics time step and the decimation of each running env. The YAM env gives 0.00833333333333 s and 4, and the copy gives 0.001 s and 25. These values come from prd T15 and T16. |
| `check_yam_overlays.py` | `capture_placements` of `simscale/evaluation/overlays.py` for the pot task, with instance `000000` and base seed 0. | Each pose in `manifest.json`. Each top camera image renders at least 1 frame. |
| `check_yam_benchmark.py` | `scripts/eval/benchmark_eval_throughput.py` for a few steps, with the tracked pot and cooktop assets of instance `000000` in `objects/`, and 1 captured camera frame. | The exit code is 0, and the captured frame is not empty. It compares no action values. T4 tests the action layout that the script reads after 001.27. |

`scripts/checks/run_yam_baseline.py` runs each available YAM check in a separate process.
Before 001.8, the full baseline runs T11 if its entry file exists. From 001.8 onward, the full baseline requires T11.
Any failure gives a nonzero exit status. `--only` selects comma-separated filenames and skips T11. Unknown or missing selections are errors. `--repeat` applies to each selected YAM check.

`uv run --locked python scripts/checks/run_yam_baseline.py`

The vendored demo data is in `scripts/checks/data/demos/`. It holds 1 teleop demo, 1 annotated demo, and the object assets of instance `000000` of each task. Work item 001.3 copies these files unchanged from the Hugging Face dataset `simscale-agentic/simscale-datasets`, folder `human_source`. Its PR body names the dataset revision. The PR copies these files unchanged, so they count as zero lines.

When a `--repeat` criterion of a baseline work item fails, stop the task. Change this design before any later work item.

## Work items

Each `estimate` counts added and deleted lines, including tests, Isaac Sim checks and `PENDING` edits. File lists name each changed test. Refactor estimates use adjacent stack branches.

Each item from 001.9 through 001.29 runs the baseline, clears its sites and removes the files below from `PENDING`.

Keep every new PR below 500 changed lines. Count additions and deletions, including tests, against the merge base with its target.
Unless the human approves an exception below 500, keep the repository's 300-line limit.
If a change cannot fit, split the behavior and its checks before implementation. Keep all regression inputs.

| Work item | Files that it removes from `PENDING` |
| --- | --- |
| 001.11 | `simscale/envs/yam_bimanual_scene.py` |
| 001.15 | `simscale/sysid/numerics.py`, `simscale/sysid/isaaclab.py`, `scripts/fit_sim_gains_isaaclab.py` |
| 001.17 | `simscale/envs/tasks/yam_bimanual_env_cfg.py` |
| 001.18 | `simscale/sysid/task_settings.py` |
| 001.20 | `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py`, `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`, `simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py`, `simscale/envs/tasks/hang_mug_on_tree_manager.py`, `simscale/envs/tasks/put_charger_in_drawer_manager.py`, `simscale/evaluation/overlays.py`, `simscale/utils/grasp.py`, `simscale/robot/robot.py` |
| 001.22 | `simscale/envs/mimic/yam_mimic_env.py`, `simscale/utils/mimic_patches.py` |
| 001.23 | `scripts/launch_follower.py`, `simscale/teleoperation/portal_server.py`, `simscale/teleoperation/teleop_server.py` |
| 001.24 | `scripts/replay_data.py`, `simscale/utils/perception.py`, `simscale/utils/replay.py`, `simscale/domain_randomization/events.py` |
| 001.25 | `simscale/utils/recorders.py`, `simscale/envs/tasks/yam_bimanual_env.py` |
| 001.26 | `simscale/evaluation/programs/scripted_policy.py`, `simscale/evaluation/yam_policy_wrapper.py` |
| 001.27 | `scripts/eval/benchmark_eval_throughput.py` |
| 001.28 | `simscale/robot/spec.py`, `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py` |
| 001.29 | `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`, `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`, `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`, `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`, `simscale/robot/bimanual_robot.py`, `simscale/utils/physics_events.py` |

Each item that removes a file from `PENDING` also lists `tests/test_no_fixed_robot_names.py`.

### Work item 001.1 Replay check

Branch: `task/001.1-replay-check`

Estimate: 457. [PR #84](https://github.com/Ruofan-AI/simscale/pull/84) records the size exception. `git diff --numstat 816a5f1...c30f75b` shows 456 lines, including 107 test lines. Add one line for replay to pass 14 to the shared reader, which rejects other widths. The runner lists all planned YAM checks from 001.1. Splitting off the helpers or runner leaves them without their first replay against golden files.

Files:

- `scripts/checks/check_common.py`
- `scripts/checks/run_yam_baseline.py`
- `scripts/checks/check_yam_replay.py`
- `scripts/checks/data/golden/yam_replay.hdf5`
- `scripts/checks/data/golden/yam_replay_targets.npz`
- `tests/test_check_common.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.1.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_replay.py --headless --repeat` |
| 001.1.2 | The runner launches replay and the results match the golden files. | `proposed` `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_replay.py` |
| 001.1.3 | The helpers reject invalid inputs and detect changes in recorded values. | `proposed` `uv run --locked python -m unittest discover -s tests -p test_check_common.py` |

### Work item 001.2 LeRobot export check

Branch: `task/001.2-lerobot-check`

Estimate: 150

Action replay restores only the initial state of each episode (`verified` at `2daf695`, `simscale/utils/replay.py:96-102`). For T14, measure the joints in the run that produces the export. The proposed Isaac Sim check tests the saved data against the running simulator, so it needs no separate unit test.

- Use a private copy of the 001.1 recording `yam_replay.hdf5`. Before replay, verify the copy against Git blob `51ff33cc01f18611939bf5f74e061a9d4b9c8a86`. With `--write-golden`, pass the copy's absolute path to the child process that runs the archived `2daf695` code.
- Set both frame discard counts to zero. Require one exported row per source action, in episode and frame order.
- Resolve `joint1` through `joint6` and `left_finger` by name on each arm. Immediately before each replay step, copy their positions directly from the articulations, independently of the recorder.
- Require one Parquet column named `observation.state` with 14 values per row. Read its ordered names from `meta/info.json`. Require each of the 14 expected names exactly once. Map each value to its joint by name and side. Compare it with the live measurement for that episode and frame. The tolerance is 0 rad for arm joints and 0 m for grippers.
- After the live comparison succeeds, save the exported joint positions and T13 data in `yam_lerobot.npz`. In 001.2.1, compare those outputs exactly across both runs. In 001.2.2, compare them exactly with the golden file from `2daf695`.

Files:

- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/data/golden/yam_lerobot.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.2.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless --repeat` |
| 001.2.2 | T13 and T14 pass. | `uv run --locked python scripts/checks/check_yam_lerobot.py --headless` |

### Work item 001.3 Demo data and demo replay check

Branch: `task/001.3-demo-check`

Estimate: 150

Files:

- `scripts/checks/check_yam_demos.py`
- `scripts/checks/data/demos/`
- `scripts/checks/data/golden/yam_demos.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.3.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_demos.py --headless --repeat` |
| 001.3.2 | The check passes against its golden files. | `uv run --locked python scripts/checks/check_yam_demos.py --headless` |

### Work item 001.4 Mimic check

Branch: `task/001.4-mimic-check`

Estimate: 220

Files:

- `scripts/checks/check_yam_mimic.py`
- `scripts/checks/data/golden/yam_mimic.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.4.1 | 2 runs give equal values. | `uv run --locked python scripts/checks/check_yam_mimic.py --headless --repeat` |
| 001.4.2 | The check passes against its golden files. | `uv run --locked python scripts/checks/check_yam_mimic.py --headless` |

### Work item 001.5 Sysid and viewport checks

Branch: `task/001.5-sysid-viewport-checks`

Estimate: 240. The sysid check takes about 130 lines and the viewport check about 110, including the grasp beams.

Files:

- `scripts/checks/check_yam_sysid.py`
- `scripts/checks/check_yam_viewports.py`
- `scripts/checks/data/golden/yam_sysid.npz`
- `scripts/checks/data/golden/yam_viewports.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.5.1 | 2 sysid runs give equal values. | `uv run --locked python scripts/checks/check_yam_sysid.py --headless --repeat` |
| 001.5.2 | The sysid check passes against its golden file. | `uv run --locked python scripts/checks/check_yam_sysid.py --headless` |
| 001.5.3 | Each viewport renders at least 1 frame per step. Each gripper has one beam after a teleoperation step. The randomization targets match the golden file. | `uv run --locked python scripts/checks/check_yam_viewports.py` |

### Work item 001.6 Teleop and policy checks

Branch: `task/001.6-teleop-policy-checks`

Estimate: 210. `check_yam_teleop.py` about 100, and `check_yam_policy.py` about 110.

Files:

- `scripts/checks/check_yam_teleop.py`
- `scripts/checks/check_yam_policy.py`
- `scripts/checks/data/golden/yam_teleop.npz`
- `scripts/checks/data/golden/yam_policy.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.6.1 | 2 runs of each check give equal values. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_teleop.py,check_yam_policy.py --repeat` |
| 001.6.2 | Both checks pass against their golden files. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_teleop.py,check_yam_policy.py` |

### Work item 001.7 Overlay and benchmark checks

Branch: `task/001.7-overlay-benchmark-checks`

Estimate: 150. `check_yam_overlays.py` about 90, and `check_yam_benchmark.py` about 60.

Files:

- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_benchmark.py`
- `scripts/checks/data/golden/yam_overlays.npz`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.7.1 | 2 runs of the overlay check give equal values. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_overlays.py --repeat` |
| 001.7.2 | Both checks pass. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_overlays.py,check_yam_benchmark.py` |

### T11 component work items 001.30 through 001.47

Each row in the first table defines one work item and one PR. The first two parts of each criterion ID identify its item.
The second table adds criteria to those same items.
The estimate includes the tests. Each file list limits that PR to the named files.
Add each behavior with a failing case and an allowed control. Use earlier components through their tested interfaces.
Keep each regression with the behavior it tests. Before each commit, run all earlier suites with root unittest discovery.

Use fixed fixtures in the component tests. Define the inputs for live tests without reading their files.
Do not create `tests/test_no_fixed_robot_names.py`, change the baseline runner or claim that R3 passes.
The baseline starts T11 when that exact file exists. Only 001.8 creates it.
Until 001.8 passes and merges, block 001.9 through 001.29.

| ID | Criterion | Check | Branch | Estimate | Files |
| --- | --- | --- | --- | --- | --- |
| 001.30.1 | Only shared paths produce site reports. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` | `task/001.30-names` | 200 | `tests/t11_sites.py`, `tests/test_t11_sites.py` |
| 001.31.1 | The scan rejects built YAM names. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` | `task/001.31-widths` | 175 | `tests/t11_sites.py`, `tests/test_t11_sites.py` |
| 001.32.1 | A local alias reaches the same definition as a direct use. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` | `task/001.32-bindings` | 225 | `tests/t11_sites.py`, `tests/t11_bindings.py`, `tests/test_t11_bindings.py` |
| 001.33.1 | A branch join retains every reachable definition. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` | `task/001.33-branches` | 225 | `tests/t11_bindings.py`, `tests/test_t11_bindings.py` |
| 001.34.1 | A saved lookup keeps its value after a write. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` | `task/001.34-containers` | 225 | `tests/t11_bindings.py`, `tests/test_t11_bindings.py` |
| 001.35.1 | Positional, keyword and unpacked arguments bind in Python evaluation order. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` | `task/001.35-calls` | 250 | `tests/t11_bindings.py`, `tests/test_t11_bindings.py` |
| 001.36.1 | Only a called helper propagates writes to a shared container. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` | `task/001.36-effects` | 250 | `tests/t11_bindings.py`, `tests/test_t11_bindings.py` |
| 001.37.1 | Direct, relative and wildcard imports resolve through package exports. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` | `task/001.37-exports` | 250 | `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/test_t11_imports.py` |
| 001.38.1 | Stored callbacks resolve to their definitions. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` | `task/001.38-callbacks` | 225 | `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/test_t11_imports.py` |
| 001.39.1 | Direct and indirect in-process YAM loads fail, including saved getters and parent imports. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` | `task/001.39-loads` | 225 | `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/t11_targets.py`, `tests/test_t11_targets.py` |
| 001.40.1 | A review matches only the unchanged loader and specification. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` | `task/001.40-loaders` | 225 | `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/t11_targets.py`, `tests/test_t11_targets.py` |
| 001.41.1 | Read-only access to the sysid table succeeds. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` | `task/001.41-tasks` | 250 | `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/t11_targets.py`, `tests/test_t11_targets.py` |
| 001.42.1 | Rank requires evidence from dimensions or known simulator fields. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` | `task/001.42-dimensions` | 200 | `tests/t11_bindings.py`, `tests/t11_indices.py`, `tests/test_t11_indices.py` |
| 001.43.1 | All six shape rows distinguish robot axes from batch and component axes through direct uses and aliases. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` | `task/001.43-axes` | 225 | `tests/t11_bindings.py`, `tests/t11_indices.py`, `tests/test_t11_indices.py` |
| 001.44.1 | Chained, saved and tuple selectors agree on equivalent selections. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` | `task/001.44-selectors` | 250 | `tests/t11_bindings.py`, `tests/t11_indices.py`, `tests/test_t11_indices.py` |
| 001.45.1 | Shared callers report the four fixed reads and writes through an exempt provider. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` | `task/001.45-providers` | 225 | `tests/t11_bindings.py`, `tests/t11_indices.py`, `tests/test_t11_indices.py`, `tests/t11_imports.py` |
| 001.46.1 | Each exemption requires exactly one matching review. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_reviews.py` | `task/001.46-reviews` | 225 | `tests/t11_reviews.py`, `tests/t11_sites.py`, `tests/t11_targets.py`, `tests/t11_indices.py`, `tests/test_t11_reviews.py` |
| 001.47.1 | The tagged component cases match the published fixed operations exactly. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_coverage.py` | `task/001.47-coverage` | 225 | `tests/t11_sites.py`, `tests/t11_bindings.py`, `tests/t11_imports.py`, `tests/t11_targets.py`, `tests/t11_indices.py`, `tests/t11_reviews.py`, `tests/test_t11_coverage.py`, `tests/test_t11_sites.py`, `tests/test_t11_bindings.py`, `tests/test_t11_imports.py`, `tests/test_t11_targets.py`, `tests/test_t11_indices.py`, `tests/test_t11_reviews.py` |

| ID | Criterion | Check |
| --- | --- | --- |
| 001.30.2 | The scan reports literal YAM names in shared code. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` |
| 001.30.3 | The scan reports fixed arm attributes in shared code. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` |
| 001.31.2 | The scan rejects fixed robot widths outside the documented exceptions. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` |
| 001.31.3 | The scan reports the numeric displays in rule 5. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_sites.py` |
| 001.32.2 | Reassignment affects later uses only. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.32.3 | The scan distinguishes body lookups from configuration keys. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.33.2 | A definite replacement or deletion removes the previous definition. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.33.3 | A pattern capture receives the matched value. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.34.2 | A live reference observes a later write. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.34.3 | Copies and unpacking preserve only shared contents. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.35.2 | A returned container preserves its references. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.36.2 | Mutual recursion terminates in both definition orders. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_bindings.py` |
| 001.37.2 | A changed export affects callers that use it. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` |
| 001.37.3 | A local binding shadows the imported name. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` |
| 001.38.2 | Inherited methods resolve independently of unrelated methods with the same name. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` |
| 001.38.3 | Constructors resolve to their definitions. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_imports.py` |
| 001.39.2 | A proven safe target succeeds. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.39.3 | The scanner reports the unresolved receiver in the published `loader.exec_module(m)` fixture. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.40.2 | An unresolved target fails with the missing proof. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.40.3 | The scanner accepts the reviewed 001.26 loader fixture only when every path validates the imported name and excludes bare and qualified YAM checks. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.40.4 | The scanner rejects a checked loader when a reachable path imports a computed module name without validating it. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.40.5 | The scanner rejects a checked loader when it validates one module name and then imports a different, unvalidated computed name. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.41.2 | Mutations and replacements fail even through module namespaces. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.41.3 | Unproved transfers of the table fail. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.41.4 | An equivalent arm name expression in `resolve_task_settings` preserves the import review. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.41.5 | Changing the source of the imported task name invalidates the review. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_targets.py` |
| 001.42.2 | A fill value adds no dimension. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` |
| 001.44.2 | A selector reflects reassignment and list edits at the time of use. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` |
| 001.44.3 | Masks, paired row indices, ellipses and inserted axes yield the expected axis order. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` |
| 001.45.2 | Runtime selectors remain allowed. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` |
| 001.45.3 | Only the four pose slices in rule 6 or an exact reviewed exemption permit fixed body component slices. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_indices.py` |
| 001.46.2 | Each report identifies its file, line, expression and reason. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_reviews.py` |
| 001.47.2 | The live case definitions retain every published provider operation. | proposed `uv run --locked python -m unittest discover -s tests -p test_t11_coverage.py` |

Tag each published case in the suite that tests it. Compare the original records. Run fixed cases directly from those records.
For each live case, use its original record and occurrence number to select the current check in 001.8.
Keep expected results independent of the scanner. Include generated and repeated cases.
In 001.47, compare the records with the published suite linked under 001.8. Exclude only `test_shared_code`, which 001.8 runs separately.
Count each outermost `scan`, `scan_sources`, `shared` and `Review` operation, including invalid construction and path filters.
Record the original test method, operation and all supplied arguments. Include review fields, caller sources and paths.
For disk inputs, record the path, read method and each replacement pair in order. Keep these records in `tests/test_t11_coverage.py`.
Pin separate counts and digests of the sorted records from the published suite. Check that a missing or substituted record fails.
Record the comparison procedure in the 001.47 PR. Tests need no network or local Git history to compare records.
Put the complete method mapping in the 001.8 activation PR.
The human checks the mapping and changed expectations in 001.8.14.

In 001.32, use the bindings to distinguish root body lookups from configuration keys.
For 001.39.3, keep the published input unchanged. Check the report for the call expression and the unresolved receiver `loader`.
Repeat the call with a known loader targeting a YAM check, then with an unrelated object defining the same method.
Require a YAM target report for the known loader and no loader report for the unrelated object.
In 001.40.1, include the validation in the loader review. Require exactly one matching entry for the computed load.
Test an absent review and a changed validator against the original review. Require rejection in each case.
For 001.40.3, include validators that permit a bare or qualified YAM check. Require the scanner to reject both fixtures.
For each unsafe fixture in 001.40.3 through 001.40.5, supply a review entry matching its loader and validator.
Check the import expression and reason in each report. The validator permits a YAM name, a path skips validation, or the validated name differs from the imported name.
In 001.34, when a write changes the source list, preserve saved selector values.
In 001.41, compare the reviewed table, lookup and import with the definitions that reach each use.
Model both controls on `resolve_task_settings` in `simscale/sysid/task_settings.py`. Keep the import expression unchanged.
In the allowed case, replace only `side + "_arm"` with `f"{side}_arm"`.
In the rejected case, reassign `stem` to an unreviewed value before the import.
In 001.44, check those bindings against the same array layouts as direct selectors.
In 001.45, report an unreviewed `body_pose[:, 1:3]` on batched seven-value poses. Allow `body_pose[:, :3]` on the same layout.

#### Published input counts

The command below `verified` 1,126 fixed operations and 155 live operations in the [published suite](https://github.com/romoya-robotics/simscale/blob/c6d83a367a6b09c0df83a6e0628d132900cf3c77/tests/test_no_fixed_robot_names.py#L1417-L2250).
The same command `verified` 126 in `test_task_table_writes`, 27 in `test_changed_targets` and 2 in `test_loader_chains`.
In that revision, the live inputs use the settings source, changed provider text or provider bytes.
This measurement applies only to that revision. It runs outside the component tests.
From the root of commit `c6d83a367a6b09c0df83a6e0628d132900cf3c77`, run the following command.

```sh
uv run --locked python -B - <<'PY'
import sys
from collections import Counter

sys.path.insert(0, "tests")
import test_no_fixed_robot_names as suite


def measure():
    operations = (suite.scan, suite.scan_sources, suite.shared, suite.Review.__post_init__)
    codes = frozenset(operation.__code__ for operation in operations)
    counts = Counter()

    def count(frame, event, result):
        if event != "call" or frame.f_code not in codes:
            return
        parent = frame.f_back
        while parent:
            if parent.f_code in codes:
                return
            parent = parent.f_back
        sources = frame.f_locals.get("sources", {})
        live = method == "test_changed_targets" or suite.SETTINGS in sources or any(
            isinstance(data, bytes) for data in sources.values()
        )
        counts[method if live else "fixed"] += 1

    for method in sorted(vars(suite.RobotNamesTest)):
        if method.startswith("test_") and method != "test_shared_code":
            sys.setprofile(count)
            try:
                suite.RobotNamesTest(method).debug()
            finally:
                sys.setprofile(None)
    return counts


print(measure())
PY
```

### Work item 001.8 T11 activation

Branch: `task/001.8-activate-t11`

Estimate: 250 lines, including discovery, the repository scan, the removal table check and the activation tests.

Run the complete component suite and the repository scan from the existing T11 command.
For focused discovery, use the unittest `load_tests` protocol to include the component suites.
For root discovery, let unittest collect each test file once.
Require the sites, bindings, imports, targets, indices, reviews and coverage suites.
If a required suite is missing or empty, fail focused discovery.
In 001.8, make the full baseline invoke focused discovery even when the entry file is absent.
In `tests/test_check_common.py`, independently check that discovery loads the repository scan, live case test and all seven component suites.
Require a test from each component. Fail on load errors. Inspect the discovered cases without running them again.
In temporary fixtures, check root discovery and the full baseline with the entry or any component missing or empty.
With all suites present, require success. For each missing or empty suite, require both commands to fail.
With `--only`, continue running just the selected YAM checks.
Before comparing reported paths with `PENDING`, require all six site rules, import checks and task table checks.

In `tests/test_no_fixed_robot_names.py`, supply the repository review entries and temporary loader exceptions to the scanner.
In that file, map each of the 155 original live cases to exactly one current operation.
Initially, each case runs its original operation. Read the current provider for each operation. Check each result.
If a case has no operation, multiple operations or no execution, fail the test.
If any current replacement leaves its input unchanged, fail the test.
Keep the original records and digests unchanged.
When a provider edit makes an operation obsolete, update its mapping in `tests/test_no_fixed_robot_names.py` in the same PR.
Show that the new operation checks the same behavior. Run the new operation in place of the obsolete one.
Only items that list the live test can change this mapping.
In 001.14 and 001.21, preserve the live operations and their review entries. Neither item edits the live test.
In 001.26, remove both temporary exceptions. Map each original caller rejection to its corresponding rejection in 001.26.5. Add the accepted calls in 001.26.4 as separate controls.

Use the [published regression suite](https://github.com/romoya-robotics/simscale/blob/c6d83a367a6b09c0df83a6e0628d132900cf3c77/tests/test_no_fixed_robot_names.py) as the baseline.
Retain every input, including allowed cases and generated variants. Match each original test method to its successor in the activation PR.
Check the source location and reason for each rejection.

When a fixture relies on an implicit layout, keep the original input and add a version with explicit dimensions.
Apply the rules above to both. Do not drop a report to preserve an old count.
In each component PR, record each corrected expectation and its shape evidence.
In the 001.8 activation PR, link those corrections from the method mapping for human review under 001.8.14.

Cover these cases in the component tests. Run them again in 001.8.

- Reject a YAM load and a table write through callbacks assigned to object attributes.
- Reject loader changes through `__init__`, `__setattr__` and `object.__setattr__`.
- Reject table changes through `partial`, `map`, thread arguments and both module namespace forms.
- Check wildcard imports through package exports, changes to `__all__`, inherited methods and module arguments. Distinguish unrelated methods with matching names.
- Reject a parent YAM import through `find_spec`. Allow a reviewed safe target until its loader changes.
- Test reads and writes through getters, copies, saved methods and nested containers. Include conditional changes, scope changes and argument evaluation order.
- Accept `read(*args)` for `args = (TASKS,)` when `read` only returns `len` of its argument. Reject a write through the same argument.
- Accept mutually recursive functions that only slice a string. Check the same calls with the definitions in reverse order.
- For limits, compare `np.zeros((n, 2))` with `np.zeros((b, n, 2))`.
- For poses, compare `np.zeros((n, 3 + 4))` with `np.zeros((b, n, 3 + 4))`.
- Test all six shape rows through aliases and direct indexing. Select a batch row with an integer before testing each unbatched robot selector.
- Use `get_batches()` as a test fixture for both three-selector examples above. Test three axes, four axes, both possible ranks and no layout evidence. Allow only the proven three-axis component selections. Reject a fixed joint or body selector in each layout.
- Start with batch, joint and component axes. Report `bounds = joint_pos_limits[:, :2, :]` and the following `bounds[:, 0]`. Replace the first slice with an integer batch index. Then report only the first line.
- Check aliases, masks, ellipses, reassigned indices and joined pose rows. Compare `actions[:, 1]`, `actions[:, 1, None]` and `actions[:, 1, np.newaxis]` with a variable column.
- Use the simulator layouts for the next three pairs. The pose axes are batch, body and seven pose components. The stiffness and damping axes are batch and joint.
- Reject `arm.data.body_link_pose_w.torch[0, 1, :3]`. Allow `arm.data.body_link_pose_w.torch[0, i, :3]` when `i` comes from a runtime body lookup.
- Reject `arm.data.joint_stiffness.torch[0, 1]`. Allow `arm.data.joint_stiffness.torch[0, i]` when `i` comes from a runtime joint lookup.
- Reject `arm.data.joint_damping.torch[0, 1]`. Allow `arm.data.joint_damping.torch[0, i]` when `i` comes from a runtime joint lookup.
- Repeat each pair through a local alias named `value` that holds the `.torch` value.
- In an exempt robot package, define a class with `COLUMN = 6` and `COLUMNS = slice(0, 6)`. Re-export the class through the package and import it as `Layout` in a shared caller. Read and write both `action_tensor[:, Layout.COLUMN]` and `action[:, Layout.COLUMNS]` on batched actions. Repeat with a column supplied at run time.

Files:

- `tests/test_no_fixed_robot_names.py`
- `scripts/checks/run_yam_baseline.py`
- `tests/test_check_common.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.8.1 | The paths with reported sites, `PENDING` and the removal table contain exactly the same files. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.8.3 | Only shared paths produce site reports. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.4 | An in-process YAM check load fails even in `PENDING`, including through aliases and computed targets. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.5 | A read through a known unpacked argument succeeds. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.6 | Each shape case distinguishes fixed robot positions from permitted component selections. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.7 | Unrelated mutual recursion finishes without a violation in either definition order. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.8 | The name rule distinguishes body lookups from config keys. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.9 | The index rule distinguishes fixed columns from batch rows. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.10 | A new unchecked import target fails. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.11 | A stale review entry fails. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.12 | A task table change fails even in `PENDING`. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.13 | Each rejection identifies the source location and reason. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.14 | The regression suite preserves the coverage of the linked baseline. | human. Compare the test mapping and corrected expectations. A passing suite cannot show whether a rewritten test still checks the same behavior. |
| 001.8.15 | The re-export case reports exactly the four fixed reads and writes in the shared caller. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.16 | T11 reports only the fixed body and joint indices in the three `.torch` cases and their aliases. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.17 | Every published live operation checks its provider at the current revision. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.8.18 | After activation, root discovery fails if the T11 entry or a required component is missing or empty. | `uv run --locked python -m unittest discover -s tests -p test_check_common.py` |
| 001.8.19 | After activation, the full baseline fails if the T11 entry or a required component is missing or empty. | `uv run --locked python -m unittest discover -s tests -p test_check_common.py` |

### Work item 001.9 Gripper direction

Branch: `task/001.9-gripper-direction`

Estimate: 250. `GripperSpec` and its 6 methods about 70, its parse about 30, the 9 direction compares about 50, and the test about 100.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`
- `tests/test_gripper.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.9.1 | T9 and T10 pass. | `uv run --locked python -m unittest discover -s tests -p test_gripper.py` |
| 001.9.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.10 Manipulator table records

Branch: `task/001.10-manipulator-table`

Estimate: 250. The records about 90, the parse and `manipulator_for` about 65, the YAML table about 40, and the tests about 55. The existing arm pose and finger accessors of `RobotSpec` read the new records, so each record has a user outside the tests.

Keep the left manipulator first in the shipped YAM table. In `test_robot_table.py`, pass complete synthetic bimanual tables directly to `RobotSpec`. Use distinct keys for entries that repeat a side.

- Test an empty table, a left-only table, and a right-only table.
- For each side, test two entries on that side with and without an entry on the opposite side.
- Test two left entries and two right entries together.
- For each invalid table, check the single `ValueError` against the expected sets of missing sides and repeated sides.
- Parse the same two keyed records in both orders. Give the left record key `b` and the right record key `a`.
- Check that the parsed keys follow the input order. In both orders, check the `name` of each record that `manipulator_for` returns. Expect `b` for left and `a` for right.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/robot/yam.yaml`
- `tests/test_robot_table.py`
- `tests/test_manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.10.1 | T1, T2, and T3 pass. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.10.2 | T5 passes. | `uv run --locked python -m unittest discover -s tests -p test_manipulator.py` |
| 001.10.3 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.10.4 | For invalid side counts, one `ValueError` identifies the exact missing and repeated sides separately during parsing. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.10.5 | Both valid bimanual tables retain their input order. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.10.6 | For both valid table orders, `manipulator_for` returns the correct manipulator for each side. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |

### Work item 001.11 YAM articulations from the table

Branch: `task/001.11-articulation-builder`

Estimate: 245, including 40 lines for T8 and `PENDING`. Start from `stack/05` without the registry. Check names against each articulation's USD and validate gains and effort limits in `yam.yaml`. The scene imports the YAM builder.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `tests/test_robot_table.py`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

`README.md:635-638` and the `arms:` example at `:877` tell users to set gains under `robot.arms.left`. This work item changes them to the articulation table.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.11.1 | T8 passes. A table with an arm or gripper joint that has no gains or no effort limit is rejected. The error names each such joint. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |
| 001.11.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.12 Runtime arms by name

Branch: `task/001.12-runtime-arms`

Estimate: 225. The `robot.py` part of `stack/07` is 124, less `eef_pose_w` and `measured_action`. `ManipulatorIndices` and `resolve_indices` for all articulations are about 45, and the test is about 65. The runtime robot gives `arm(side)` by `Side`, where `stack/07` gives `arm(arm_name)` by name.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `tests/test_resolve_indices.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.12.1 | T6 passes. A missing PhysX name raises 1 error that names each missing name. | `uv run --locked python -m unittest discover -s tests -p test_resolve_indices.py` |
| 001.12.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.13 Grasp checks by runtime arm

Branch: `task/001.13-grasp-runtime-arm`

Estimate: 80 from `stack/07`. No new test is needed. Viewports cover the beams and demos cover both grasp assists.

Files:

- `simscale/utils/grasp.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.13.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.14 Sysid on table arms

Branch: `task/001.14-sysid-table`

Estimate: 267 from `stack/06`. The same change must delete 217 obsolete lines with their last callers. Keep the CLI options used by the sysid check. No new test is needed. The baseline compares fitted gains, cost and replayed exports.

Files:

- `scripts/fit_sim_gains_isaaclab.py`
- `scripts/replay_data.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/robot/spec.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `simscale/sysid/isaaclab.py`
- `simscale/sysid/task_settings.py`
- `README.md`

`README.md:963` calls `robot.controller_gains(side)`, and `:967` describes it. `stack/06` replaces it with `controller_gains(spec, articulation)` in `simscale/robot/yam/yam.py`, so this work item changes those lines.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.14.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.15 Sysid arm width from the table

Branch: `task/001.15-sysid-width`

Estimate: 215, including 32 input test lines and 3 deletions from `PENDING`. `RobotSpec` reads the two excitation joints, their values and the 12 initial gains from `yam.yaml` under `sysid_test`. Preserve the golden values. Derive the plot grid and `ArmRollout` environment count from the arm width. Name the six fit retries `DAMPING_RETRIES`.

Files:

- `simscale/sysid/isaaclab.py`
- `simscale/sysid/numerics.py`
- `scripts/fit_sim_gains_isaaclab.py`
- `simscale/configs/robot/yam.yaml`
- `simscale/robot/spec.py`
- `tests/test_robot_table.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.15.1 | The baseline check passes. Its sysid check runs each changed production module. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.15.2 | The parser rejects a `sysid_test` joint that the table does not name. | `uv run --locked python -m unittest discover -s tests -p test_robot_table.py` |

### Work item 001.16 Action and observation terms from the table

Branch: `task/001.16-configure-robot`

Estimate: 175 from `stack/08`. `manipulator.py` supplies observation keys. No new test is needed. Replay compares recorded observations and targets.

Files:

- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/utils/perception.py`
- `simscale/robot/manipulator.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.16.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.17 Robot events from the table

Branch: `task/001.17-robot-events`

Estimate: 161 including `PENDING`. Keep the reset order and all eight joints from `2daf695` to preserve seeded object poses. No new test is needed. The demo check compares exports after reset for all three tasks.

Files:

- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.17.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.18 Robot timing

Branch: `task/001.18-robot-timing`

Estimate: 206. `stack/10` includes the config test in 95 lines. Add 95 for the timing check, 15 for sysid and one for `PENDING`. Sysid reads `RobotSpec.simulation` and uses `manipulator_for` instead of building arm names.

Files:

- `scripts/checks/check_robot_timing.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/tasks/yam_bimanual_env_cfg.py`
- `simscale/robot/manipulator.py`
- `simscale/robot/spec.py`
- `simscale/configs/defaults.yaml`
- `simscale/configs/robot/yam.yaml`
- `simscale/configs/schema.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `simscale/sysid/task_settings.py`
- `tests/test_mimic_prebuilt_config.py`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

`README.md:663`, `README.md:687`, and the lines after `:687` tell users to set the simulation rate and the time step in `defaults.yaml`. This work item changes them to `simscale/configs/robot/yam.yaml`.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.18.1 | T15 and T16 pass. | `uv run --locked python scripts/checks/check_robot_timing.py --headless` |
| 001.18.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.19 Env step through the action layout

Branch: `task/001.19-env-step-layout`

Estimate: 240. `stack/11` accounts for 134 lines, `ActionLayout` and `set_mirror_targets` for 56, tests for 40 and the figure for 10. Replace `YamRobot` with `BimanualRobot` and the YAM spec. Update the README and diagram.

Files:

- `simscale/robot/manipulator.py`
- `simscale/robot/robot.py`
- `simscale/robot/spec.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/envs/yam_bimanual_scene.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/yam.py`
- `tests/test_action_layout.py`
- `README.md`
- `media/robot_model.svg`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.19.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.19.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.20 Task managers and Mimic end effectors

Branch: `task/001.20-mimic-eef`

Estimate: 246. Allow 172 lines from `stack/11` to `stack/13`, 66 for adjustments and 8 for `PENDING`. Add `eef_pose_w` and `measured_action` with their first callers. Use `robot.arm(Side.LEFT)` and `robot.arm(Side.RIGHT)` throughout, including the drawer manager. In the mug manager, read the left gripper column through `ActionLayout`. Remove the mug manager from `PENDING`. Remove the fixed quaternion index in `overlays.py`. No new test is needed. Mimic compares trajectories and the overlay check compares poses.

Files:

- `simscale/robot/robot.py`
- `simscale/utils/grasp.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager.py`
- `simscale/evaluation/overlays.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env.py`
- `simscale/configs/tasks/hang_mug_on_tree.yaml`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.20.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.21 Mimic batched IK

Branch: `task/001.21-mimic-batched-ik`

Estimate: 108 from `stack/14`. No new test is needed. Mimic compares batched IK actions.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.21.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.22 Mimic single-env IK and Mimic patches

Branch: `task/001.22-mimic-single-ik`

Estimate: 247, including 2 deletions from `PENDING`. Combine `stack/15` and `stack/36` with `PHYSX_BASE_DOF`. No new test is needed. Mimic compares single-env IK actions and generated trajectories.

Files:

- `simscale/envs/mimic/yam_mimic_env.py`
- `simscale/utils/mimic_patches.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.22.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.23 Teleop RPC through the layout

Branch: `task/001.23-teleop-rpc-layout`

Estimate: 199, including 10 teleop check lines and 3 deletions from `PENDING`. Replace the per-side RPCs and `_joint_positions` with `get_joint_pos` and `measured_action` as in `stack/16`. No new test is needed. The updated teleop check compares the same targets and positions.

Files:

- `scripts/launch_follower.py`
- `simscale/teleoperation/portal_server.py`
- `simscale/teleoperation/teleop_server.py`
- `scripts/checks/check_yam_teleop.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.23.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.24 Viewports, replay, and prim roots by the table

Branch: `task/001.24-viewports-replay`

Estimate: 210, including 4 deletions from `PENDING`. Use `stack/17` and `stack/19` and derive prim roots in `events.py`. No new test is needed. The baseline checks cameras, randomization targets and replayed exports.

Files:

- `scripts/launch_follower.py`
- `simscale/utils/perception.py`
- `scripts/mimic/annotate_demos.py`
- `scripts/replay_data.py`
- `simscale/utils/replay.py`
- `simscale/domain_randomization/events.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.24.1 | The baseline check passes. It includes the viewport check. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.25 LeRobot layout from the table

Branch: `task/001.25-lerobot-layout`

Estimate: 244, including 30 layout test lines and 2 deletions from `PENDING`. Extend `stack/20` with layout names and segments. Clear the remaining environment docstring site.

Files:

- `scripts/replay_data.py`
- `simscale/envs/manipulation_env.py`
- `simscale/envs/tasks/yam_bimanual_env.py`
- `simscale/utils/recorders.py`
- `simscale/robot/manipulator.py`
- `tests/test_action_layout.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.25.1 | T4 and T7 pass. | `uv run --locked python -m unittest discover -s tests -p test_action_layout.py` |
| 001.25.2 | The baseline check passes. It includes T13 and T14. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.26 Policy programs by the layout

Branch: `task/001.26-policy-layout`

Estimate: 248. Allow 190 lines for YAM layout changes including 40 for tests, and 58 for import validation, tests and T11 edits. Both policy entry points use one loader in `protocol.py`. Before import, reject bare or qualified names that resolve to YAM checks. Record the checked loader in T11.

Files:

- `simscale/evaluation/protocol.py`
- `simscale/evaluation/worker.py`
- `simscale/evaluation/programs/scripted_policy.py`
- `simscale/evaluation/yam_policy_wrapper.py`
- `tests/test_policy_wrapper.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.26.1 | The policy wrapper splits and joins YAM actions in the order of T4. | `uv run --locked python -m unittest discover -s tests -p test_policy_wrapper.py` |
| 001.26.2 | The baseline passes with both temporary T11 exceptions removed. | `uv run --locked python scripts/checks/run_yam_baseline.py` |
| 001.26.3 | Policy and model loading reject YAM checks before execution and accept valid plugins. | `uv run --locked python -m unittest discover -s tests -p test_policy_wrapper.py` |
| 001.26.4 | T11 accepts both published callers and the wrapper call with all required arguments through the checked loader. | proposed `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.26.5 | For each of the three callers, T11 reports an import reached without validation in a modified copy of the checked loader. | proposed `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.26.6 | Both replacement cases preserve the published caller checks. | human. A passing replacement can omit a check made by the original. Compare each original case with its replacement, including its caller, rejected import and reason. |

In the live test, scan each published caller from `test_loader_chains` separately.
Add `mod.create_policy(env=env, assets=assets, config=cfg)` as a separate caller for both 001.26.4 and 001.26.5.
Keep `mod.create_policy(config=cfg)` in its published mapping to test static resolution.
Bind all three arguments in the additional fixture. Give `cfg` a valid `MODULE:CLASS` model specification.
For 001.26.4 and 001.26.5, trace each call from `scripts/caller.py` to the import in `protocol.py`.
Require `load(target)` to resolve through `worker._factory`. Require both wrapper calls to resolve through `yam_policy_wrapper.create_policy`.
Check that the scanner resolves each link in that caller's path. Use the repository review entry for 001.26.4.
For 001.26.5, change only the in-memory loader source to skip validation on the path that caller reaches.
Give the modified loader its own matching review entry. Require the report to link the original call location to the import and identify the missing validation there.
In the 001.26 PR, show the mapping and report for each of the two published cases under 001.26.6.

### Work item 001.27 Delete `YamActionLayout`

Branch: `task/001.27-delete-yam-action-layout`

Estimate: 96. Allow 95 lines from `stack/18` and one deletion from `PENDING`. Use `ActionLayout` for both arm slices and both gripper columns in the benchmark. Remove the benchmark from `PENDING`. No new test is needed. The benchmark runs the last caller and T4 checks its layout.

Files:

- `scripts/eval/benchmark_eval_throughput.py`
- `simscale/robot/yam/__init__.py`
- `simscale/robot/yam/action.py`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

`README.md:467` and `:1103` link to `simscale/robot/yam/action.py`, and `:1158` lists it in the file tree. This work item points the links at the manipulator table in `simscale/configs/robot/yam.yaml`, and removes the file tree line.

| ID | Criterion | Check |
| --- | --- | --- |
| 001.27.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.28 Drop the remaining per-side robot keys

Branch: `task/001.28-drop-side-keys`

Estimate: 157, including 2 deletions from `PENDING`. Delete the remaining keys and accessors from `stack/21`. Read the drawer arm with `spec.manipulator_for(Side.RIGHT)` and clear the remaining `spec.py` docstring sites. No new test is needed. Table tests parse the config and demos exercise all three tasks.

Files:

- `simscale/configs/robot/yam.yaml`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/envs/tasks/put_charger_in_drawer_manager_cfg.py`
- `simscale/robot/spec.py`
- `tests/test_no_fixed_robot_names.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.28.1 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

### Work item 001.29 Remaining YAM names

Branch: `task/001.29-no-fixed-names`

Estimate: 175. Allow 140 lines for remaining sites, 20 for strict T11 and 15 for deleting the two arm attributes. Update `is_grasping` and the README. Move `fixed_joint_target` to the drawer YAML as angles by joint name. No new test is needed. T11 rejects remaining sites and Mimic compares the three tasks.

Files:

- `simscale/robot/bimanual_robot.py`
- `simscale/envs/mimic/hang_mug_on_tree_mimic_env_cfg.py`
- `simscale/envs/mimic/put_charger_in_drawer_mimic_env_cfg.py`
- `simscale/envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py`
- `simscale/envs/tasks/hang_mug_on_tree_manager_cfg.py`
- `simscale/utils/physics_events.py`
- `simscale/configs/tasks/put_charger_in_drawer.yaml`
- `tests/test_no_fixed_robot_names.py`
- `README.md`

| ID | Criterion | Check |
| --- | --- | --- |
| 001.29.1 | T11 finds no sites in shared code. | `uv run --locked python -m unittest discover -s tests -p test_no_fixed_robot_names.py` |
| 001.29.2 | The baseline check passes. | `uv run --locked python scripts/checks/run_yam_baseline.py` |

## Child tasks

none

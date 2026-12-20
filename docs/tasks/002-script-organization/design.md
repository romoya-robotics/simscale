# 002 Script organization design

Reviewed against: `docs/tasks/002-script-organization/prd.md` 456e166f2e788515c74617e65b768a595c216f82

## Answer

Keep each command's entry point independent.
Give each shared check one implementation.
Merge the 20 work items in number order.
Keep the current paths and output formats throughout.
Unless marked otherwise, the design and test names below are `proposed`.

## Data shapes

- Keep `Demo` as an enum with one value per demo task.
  Resolve the recording, annotation, and asset paths from the selected value.
- Use a frozen `FrameObservation` with the render product path and the exact render time as a rational number in seconds.
  Keep the observations for the current step within the observer context.
- Keep `Capture` with an owned RGB pixel array and owned poses.
  Use meters for translation, unitless quaternion components, and radians for yaw derived from those poses.
- Use a frozen `ReplayMeasurement` with an ordered tuple of joint names, episode lengths in frames, and an owned position array.
  Use radians for arm joints and meters for finger joints.
  Validate dimensions against the joint names and episode lengths at construction.
- Keep expected outputs as a tuple of basenames.
  Use the existing mutually exclusive parser flags to select compare, repeat, `--output-dir`, or publication.

## Designs compared

`verified` at `cccdb03`. The demo and Mimic parents dispatch when the caller omits `--demo`.
See `scripts/checks/check_yam_demos.py:95–96` and `scripts/checks/check_yam_mimic.py:183–184`.
`verified` at `cccdb03`. The sysid parent dispatches when the caller omits `--side` (`scripts/checks/check_yam_sysid.py:76–78`).

| Design | Cost |
| --- | --- |
| Independent main blocks with shared validation and subprocess helpers | `inferred` from the three dispatch conditions above. Each entry point keeps its worker dispatch. The nine checks with `--output-dir` use the same output directory validator. |
| One driver for the nine checks with array outputs | `inferred` from the same three conditions. The driver needs separate handling for intermediate outputs, parent-only work and app cleanup. Those modes add options to the interface each command uses. |

## Chosen design and why

Use independent command entry points.
Keep argument parsing with each command so its help, flag order, and error paths remain visible together.
Use existing helpers for operations with the same inputs and effects across commands.
Keep demo selection, Mimic operation selection, and sysid worker selection explicit.

Each command has one module-level main block.
Apply the guarded startup and shutdown steps below only to check commands in `scripts/checks/`.
Keep the import-time startup of production replay and Mimic commands when checks load them.
Put simulator imports at module scope inside the guarded block after launch.
Pass loaded modules, objects, or functions to support code that needs them.
Start with a nonzero close status.
After validation and cleanup succeed, set the close status to zero.
When a production command starts the app during import, keep the module object before execution.
If import fails after the module starts the app, close it with the failure status.
Keep replay's early help behavior.
Dispatch golden writes before any production import.

For `--output-dir`, resolve only the parent of the requested directory before launch.
Append the final component without resolving it.
Reject the golden directory and its descendants.
Create the new directory before launch.
Keep the reference's error status for an existing directory.
In 002.2, test a dangling symbolic link as the final component outside the golden directory.
Require the reference's nonzero exit status and no launch.
Check that the link stays unchanged.
Check that the target stays absent.
Let each internal worker declare its intermediate outputs.
Leave final comparisons to the caller.

## Module boundaries

| Path | Ownership |
| --- | --- |
| `scripts/checks/check_common.py` | Common flags, output paths, array validation, golden locking, archive assembly, publication and rollback. Imports no simulator or project production code. |
| `scripts/checks/demo_inputs.py` | Demo selection and paths to current input data. |
| `scripts/checks/frame_observer.py` | Subscribes to render events. Clears observations at step boundaries. Takes the active simulator event interface from the caller. |
| `scripts/checks/check_yam_capture_support.py` | Checks PNGs. Records live scene values. Verifies camera captures and step counts. |
| `scripts/checks/check_yam_replay_support.py` | Measures replay actions and live joints. Validates export metadata and tables. Keeps exported column order when writing comparison arrays. |
| `simscale/configs/appearance.py` | Defines shared replay and Mimic generation options. Reuses the existing material switches. Keeps each command's help text where it differs. |

Treat all support modules as import-only.
Keep helpers with fixed YAM names or positions in direct `check_yam_*_support.py` files.
Only exempt YAM checks import those helpers.
When task 001's T11 scanner is present, it treats the common helper and baseline runner as shared code.
The runner launches commands as subprocesses.

Use one observer implementation for policy, replay, and captures.
Track each required render product during each step.
For terminal and truncated policy steps, keep evidence of a new render across reset.
For those steps, require a positive counter after reset.
On other steps, require each reference frame counter to increase.
Test new render evidence and counter progression independently.
Viewports keep their own frame counter.
At each step, they check the ordered camera paths and USD camera prims.

### Golden publication

Keep the R6 production comparison and all three comparison points.
Assemble the pinned production archive in a private directory.
Copy only current check sources and demo inputs over the archive's check tree.
Use the pinned archive paths for the project and its packages in workers and their children.
Replace the inherited project search paths.
Check import origins with a live checkout and editable install available.
Use a worker bootstrap that removes live project paths and editable project finders before loading a check.
Apply the same bootstrap to child interpreters.
A missing module in the archive must fail without loading the live copy.
For LeRobot, copy the input to a private file.
Before launch, verify the copy.
Use that file for source actions, replay, and the golden worker.

Hold an exclusive directory lock across the production comparisons, worker run, output validation, publication, and any rollback.
Hold a shared lock throughout comparisons with saved outputs.
Check for an existing `.pending` after taking either lock.
Validate every expected output and destination before replacement.
Save each existing destination into the update's own `.pending` before replacing any file.
Keep completed replacements in order so rollback can restore or remove them in reverse order.
If rollback fails, keep the remaining backups.
If rollback fails, report the path to those backups.
If the final comparison succeeds but `.pending` removal fails, keep the new golden files.
In that case, report the `.pending` removal failure.

### Replay and capture validation

Measure replay positions immediately before the step.
Copy each position at the time of measurement.
Read the expected actions from source episodes 0, 1 and 2 in that order.
Build this sequence independently of the replay loop.
Require one step per action in that sequence, with recording active at each step.
Require exactly three cameras with images 64 pixels wide and 48 pixels high.
Resolve metadata paths inside the export.
Check the exact file sets.
Validate the episode tables.
Validate both video metadata records.
Require exactly one `action` column and one `observation.state` column.
Require 14 `float32` values per row in each column.
Match the 14 exported positions to live positions by name.
Keep the file order in the saved arrays.

Require each saved capture to be a nonblack RGB PNG 64 pixels wide and 64 pixels high.
Require each policy camera observation to be nonblack RGB of shape `(1, 64, 64, 3)` on every step.
In each of the 50 overlay episodes, keep the observer subscribed through the last stabilization step.
Keep the observer subscribed through all later renders and the image save for that episode.
At each of the 50 saves, compare the latest top camera render time to simulation time exactly.
Copy live RGB pixels and poses at save.
Compare both the supplied image and the decoded PNG to the copied pixels.
For the instrumented benchmark, copy the top camera pixels at the end of warmup.
Compare them to the decoded PNG.
Request one warmup step followed by two timed steps.
Require exactly three completed environment steps.
Keep the separate standalone capture.
In benchmark repeat mode, require two successful invocations.

## Checks

Each proposed command selects a test method by name or runs its full test file.

In 002.1, set `fetch-depth` to `0` in the CI unit test job.
Before unit test discovery, verify that Git can read the reference and production commits.
Use the full commit IDs from the PRD.
Before unit test discovery, prepare the locked dependencies for both the reference and the revision under test.
For each revision, include the root project and `packages/robot_control`.
Include the build dependencies needed for offline installation in temporary checkouts.
Keep network access in setup only.
Apply the same prerequisites to local runs.
Run unit tests and their child processes offline.
If a required commit or dependency is missing, fail the check.

Validate CLI behavior against the pinned reference in temporary checkouts under matching paths and environments.
Run the real commands when comparing help and observable statuses.
For `scripts/run_yam_hardware.py`, use the `packages/robot_control` project environment in each checkout.
For the other commands, use each checkout's root project environment.
Require both help invocations to exit zero and print nonempty help before comparing their output.
Use controlled launch and subprocess boundaries to record arguments, defaults, launch order, and close statuses.
For an existing directory, require the same nonzero status as the reference and no simulator launch.
Use real NPZ, HDF5, Parquet and PNG fixture files for invalid output tests.

For golden tests, use a temporary checkout with matching production from the pinned revision and the current checks.
Use a child process that writes known outputs and reports its imports.
Use real directory locks and process signals to coordinate competing attempts.
Observe the lock state while paused at comparison, replacement and rollback.
Inject filesystem errors at the named operation.
Compare the bytes and file sets before and after the operation.
After cleanup or rollback failure, run new read and write attempts against the same directory.
Never use the repository's saved files as test destinations.

The render tests change one observation at a time while other observations remain valid.
Include a fresh render with an unchanged counter and an advancing counter without a fresh render.
For save and export checks, change the actual file or the live input at the production boundary.
Run the simulator baseline for successful runs of all ten commands.
Use the affected baseline selection at the base and head of each simulator change.
T20 names every required check so a missing command causes failure.
The selected baseline excludes task 001's T11 test.
When task 001's T11 test is present, run it separately for each change to shared code.

| ID | Check |
| --- | --- |
| T1 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_help` |
| T2 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_arguments` |
| T3 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_status` |
| T4 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_main_blocks` |
| T5 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_support_imports` |
| T6 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_check_imports` |
| T7 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_shared_operations` |
| T8 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_new_directory` |
| T9 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_existing_directory` |
| T10 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_golden_directory` |
| T11 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_module_scope` |
| T12 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_import_order` |
| T13 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_failed_import` |
| T14 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_successful_close` |
| T15 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_current_checks` |
| T16 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_pinned_imports` |
| T17 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_change_before_launch` |
| T18 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_change_after_replace` |
| T19 | proposed `uv run --locked python -m unittest discover -s tests -p test_recording_options.py` |
| T20 | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_replay.py,check_yam_lerobot.py,check_yam_demos.py,check_yam_mimic.py,check_yam_sysid.py,check_yam_viewports.py,check_yam_teleop.py,check_yam_policy.py,check_yam_overlays.py,check_yam_benchmark.py` |
| T21 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_repeat_difference` |
| T22 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_missing_render` |
| T23 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_time` |
| T24 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_pose` |
| T25 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_failed_check` |
| T26 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_common_imports` |
| T27 | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_module_globals` |
| T28 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_stale_counter` |
| T29 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_positive_reset_counter` |
| T30 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_nonpositive_reset_counter` |
| T31 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_saved_difference` |
| T32 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_benchmark_repeat` |
| T33 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_parent_imports` |
| T34 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_publish_missing_and_existing` |
| T35 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_image_at_save` |
| T36 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_overlay_png_pixels` |
| T37 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_warmup_png_pixels` |
| T38 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_repeat_ignores_goldens` |
| T39 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_output_ignores_goldens` |
| T40 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_change_after_worker` |
| T41 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_invalid_destinations` |
| T42 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_reverted_edit` |
| T43 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_black_png` |
| T44 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_invalid_png` |
| T45 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_policy_images` |
| T46 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_invalid_arrays` |
| T47 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_invalid_worker_outputs` |
| T48 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_restore_replaced_files` |
| T49 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_remove_new_files` |
| T50 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_failed_rollback` |
| T51 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_shared_lock` |
| T52 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_exclusive_lock` |
| T53 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_blocks_compare` |
| T54 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_blocks_publish` |
| T55 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_resolution` |
| T56 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_camera_count` |
| T57 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_black_replay_image` |
| T58 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_video_metadata` |
| T59 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_invalid_joint_names` |
| T60 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_reordered_joint_names` |
| T61 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_exported_position_difference` |
| T62 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_backups_before_replace` |
| T63 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_remove_own_pending` |
| T64 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_after_failed_rollback` |
| T65 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_policy_camera_count` |
| T66 | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_reject_changed_recording` |
| T67 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_inactive_recording` |
| T68 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_source_action_difference` |
| T69 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_wrong_step_count` |
| T70 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_parquet_paths` |
| T71 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_export_totals` |
| T72 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_episode_rows` |
| T73 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_column_names` |
| T74 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_column_types` |
| T75 | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_video_count` |
| T76 | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_video_paths` |
| T77 | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_empty_export_file` |
| T78 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_failed_pending_removal` |
| T79 | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_after_failed_removal` |
| T80 | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_replay_uses_snapshot` |
| T81 | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_worker_uses_snapshot` |
| T82 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_camera_count` |
| T83 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_missing_top_camera` |
| T84 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_viewport_count` |
| T85 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_viewport_camera_order` |
| T86 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_missing_usd_camera` |
| T87 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_invalid_manifest` |
| T88 | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_benchmark_step_contract` |

## Work items

Estimates include added and deleted lines and tests.
After each merge, check the work item on current main.
In 002.8, test both replay commands before moving the shared measurement function.
In 002.10, rerun both replay cases after the move.
In 002.14, test requested counts in `test_benchmark_steps_requested`.
Test the completed count independently in `test_benchmark_steps_completed`.
For T88, run both named test methods from `test_benchmark_step_contract`.
If either method is missing, T88 must fail.
Extend the missing-render and stale-counter cases in 002.14 and 002.16 to cover each new caller.
In 002.7, 002.10, and 002.14, write the import tests before breaking the check command dependencies.
Write new or changed render tests before moving or changing the render checks they cover.
Verify each test fails on the behavior it must reject.

### 002.1 Record the command interface

Branch `task/002.1-command-interface`. Estimate 250 lines.

Files:

- `.github/workflows/ci.yml`
- `tests/test_script_cli.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.1.1 | T1. At each original path, help succeeds and matches the reference in the environments under Checks. Include replay's `--write-golden --help`. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_help` |
| 002.1.2 | T2. The parsed arguments for public and hidden options match R1, including defaults. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_arguments` |
| 002.1.3 | T3. Exit statuses match R1 for success, argument errors, existing directories and subprocess failures. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_status` |
| 002.1.4 | Git can read both pinned commits without network access. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_pinned_commits` |
| 002.1.5 | In each command checkout, the root and hardware environments load that checkout's packages offline. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_cli.py -k test_offline_projects` |

### 002.2 Share output directory validation

Branch `task/002.2-output-directories`. Estimate 165 lines.

Files:

- `scripts/checks/check_common.py`
- `scripts/checks/check_yam_demos.py`
- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/check_yam_mimic.py`
- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_policy.py`
- `scripts/checks/check_yam_replay.py`
- `scripts/checks/check_yam_sysid.py`
- `scripts/checks/check_yam_teleop.py`
- `scripts/checks/check_yam_viewports.py`
- `tests/test_check_output_paths.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.2.1 | T8. Each of the nine checks accepts a new output directory outside the golden directory. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_new_directory` |
| 002.2.2 | T9. Each of the nine checks rejects an existing output directory before launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_existing_directory` |
| 002.2.3 | T10. Each of the nine checks rejects an output path inside the golden directory before launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_golden_directory` |
| 002.2.4 | Each of the nine checks rejects a dangling final symbolic link outside the golden directory before launch. The link stays unchanged. The target stays absent. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_output_paths.py -k test_dangling_link` |

### 002.3 Isolate golden workers

Branch `task/002.3-golden-worker`. Estimate 225 lines.

Files:

- `scripts/checks/check_common.py`
- `scripts/checks/check_yam_demos.py`
- `scripts/checks/check_yam_mimic.py`
- `tests/test_golden_worker.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.3.1 | T15. With production code matching R6, golden workers resolve the current support modules and demo inputs. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_current_checks` |
| 002.3.2 | T16. Golden workers and their children load project production modules only from the pinned archive, even when live modules are available. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_pinned_imports` |
| 002.3.3 | T33. The `--write-golden` parent process imports no project production modules, including during Mimic startup. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_worker.py -k test_parent_imports` |

### 002.4 Validate golden publication inputs

Branch `task/002.4-publication-inputs`. Estimate 230 lines.

Files:

- `scripts/checks/check_common.py`
- `tests/test_golden_publication.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.4.1 | T17. A production difference before launch prevents worker startup and leaves the golden files unchanged on nonzero exit. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_change_before_launch` |
| 002.4.2 | T34. Under the R6 test conditions, publication creates missing files and replaces existing files with the worker's outputs, then exits zero. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_publish_missing_and_existing` |
| 002.4.3 | T40. A production difference when the worker finishes causes a nonzero exit without replacing any golden files. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_change_after_worker` |
| 002.4.4 | T41. Each invalid destination in R6 causes a nonzero exit without changing any golden file, even when the worker succeeds. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_invalid_destinations` |
| 002.4.5 | T47. If a worker succeeds with an output that violates the R8 array rules, publication fails before the first replacement. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_publication.py -k test_invalid_worker_outputs` |

### 002.5 Verify golden rollback and cleanup

Branch `task/002.5-golden-rollback`. Estimate 245 lines.

Files:

- `scripts/checks/check_common.py`
- `tests/test_golden_rollback.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.5.1 | T18. With a working file system, a difference at the final R6 comparison restores the previous golden files and causes a nonzero exit. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_change_after_replace` |
| 002.5.2 | T42. Under the R6 test conditions, a production edit made and undone between replacements leaves all worker outputs published with exit status zero. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_reverted_edit` |
| 002.5.3 | T48. If a later replacement fails and rollback succeeds, the command restores every original file and exits nonzero. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_restore_replaced_files` |
| 002.5.4 | T49. Successful rollback removes all newly created golden files after either a failed replacement or a final production difference. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_remove_new_files` |
| 002.5.5 | T50. A failed rollback causes a nonzero exit, keeps `.pending` with the remaining backups and reports its location. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_failed_rollback` |
| 002.5.6 | T62. Before the first replacement, `.pending` exists and contains a backup of every existing destination. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_backups_before_replace` |
| 002.5.7 | T63. After successful publication, failure before replacement or successful rollback, the writer removes its own `.pending` before unlocking if the file system permits removal. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_remove_own_pending` |
| 002.5.8 | T78. If `.pending` removal fails after the final comparison succeeds, the writer keeps the published outputs, releases the lock and exits nonzero. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_rollback.py -k test_failed_pending_removal` |

### 002.6 Verify golden lock and pending behavior

Branch `task/002.6-golden-locks`. Estimate 235 lines.

Files:

- `scripts/checks/check_common.py`
- `scripts/checks/check_yam_replay.py`
- `tests/test_golden_lock.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.6.1 | T51. During a normal comparison, another reader can compare saved outputs while a writer must wait. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_shared_lock` |
| 002.6.2 | T52. From the first production comparison through publication or rollback, competing golden comparisons and writes wait for the writer to release its lock. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_exclusive_lock` |
| 002.6.3 | T53. With an unfinished update, normal mode exits nonzero before comparison and preserves the golden files and `.pending` contents. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_blocks_compare` |
| 002.6.4 | T54. With an unfinished update, a golden write exits nonzero before worker launch and preserves the golden files and `.pending` contents. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_blocks_publish` |
| 002.6.5 | T64. After a failed rollback, later comparisons and writes fail as specified in T53 and T54 until recovery clears `.pending`. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_after_failed_rollback` |
| 002.6.6 | T79. While `.pending` remains after failed removal, comparisons and writes fail as specified in T53 and T54. | proposed `uv run --locked python -m unittest discover -s tests -p test_golden_lock.py -k test_pending_after_failed_removal` |

### 002.7 Move demo input paths

Branch `task/002.7-demo-inputs`. Estimate 140 lines.

Files:

- `scripts/checks/demo_inputs.py`
- `scripts/checks/check_yam_demos.py`
- `scripts/checks/check_yam_mimic.py`
- `tests/test_demo_inputs.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.7.1 | Both commands resolve the original input directory and files for each demo from one enum. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_inputs.py -k test_demo_paths` |
| 002.7.2 | Mimic resolves demo inputs without importing the demo check. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_inputs.py -k test_mimic_demo_dependency` |
| 002.7.3 | Importing the demo input module starts no command. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_inputs.py -k test_demo_import_without_startup` |
| 002.7.4 | The Mimic worker loads simulator-dependent modules after launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_inputs.py -k test_mimic_import_order` |
| 002.7.5 | The Mimic worker injects no simulator imports into another module's globals. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_inputs.py -k test_mimic_module_globals` |

### 002.8 Share render observation and verify policy frames

Branch `task/002.8-render-observation`. Estimate 245 lines.

Files:

- `scripts/checks/frame_observer.py`
- `scripts/checks/check_yam_policy.py`
- `scripts/checks/check_yam_lerobot.py`
- `tests/test_check_render.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.8.1 | Policy, LeRobot replay and demo replay each reject a missing camera render, even when the frame counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_missing_render` |
| 002.8.2 | Policy, LeRobot replay and demo replay require each camera frame counter to increase except on terminal or truncated policy steps. On those steps, require a positive counter after reset. Verify counter behavior with a fresh render. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_stale_counter` |
| 002.8.3 | T29. On a terminal or truncated policy step, any positive frame counter passes the counter check, including a reset from 50 to 1. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_positive_reset_counter` |
| 002.8.4 | T30. On a terminal or truncated policy step, a nonpositive frame counter fails the check. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_nonpositive_reset_counter` |
| 002.8.5 | T45. The policy check requires nonblack RGB of shape `(1, 64, 64, 3)` from every camera, including on terminal and truncated steps. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_policy_images` |
| 002.8.6 | T65. The policy check rejects any camera count other than three. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_policy_camera_count` |

### 002.9 Share replay export validation

Branch `task/002.9-export-validation`. Estimate 245 lines.

Files:

- `scripts/checks/check_yam_replay_support.py`
- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/check_yam_demos.py`
- `tests/test_check_replay_export.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.9.1 | T58. Both commands require `video_info` and `info` to match the feature dimensions and channel count. Each video frame rate must equal the dataset frame rate in frames per second. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_video_metadata` |
| 002.9.2 | T59. Both replay commands reject missing, duplicate or unknown joint names. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_invalid_joint_names` |
| 002.9.3 | T60. With `--output-dir`, both replay commands accept correctly reordered position columns with matching names and values. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_reordered_joint_names` |
| 002.9.4 | T61. Both replay commands exit nonzero for any exported position that differs from its live R8 value, including with `--output-dir`. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_exported_position_difference` |
| 002.9.5 | T70. Both replay commands reject missing or unexpected Parquet files under the R8 data directory. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_parquet_paths` |
| 002.9.6 | T71. Both replay commands reject metadata with an incorrect episode or frame count. The episode count must equal the source episode count. The total frame count must equal the sum of the source action counts. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_export_totals` |
| 002.9.7 | T72. Both replay commands reject an episode table unless it has one row per source action. Each `episode_index` must equal the zero-based episode number. Each `frame_index` must start at zero for that episode and increase by one per row. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_episode_rows` |
| 002.9.8 | T73. Both replay commands reject missing or duplicate `action` or `observation.state` columns. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_column_names` |
| 002.9.9 | T74. Both replay commands require 14 `float32` values per row in each `action` and `observation.state` column. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_export.py -k test_column_types` |

### 002.10 Share live replay measurement

Branch `task/002.10-replay-measurement`. Estimate 250 lines.

Files:

- `scripts/checks/check_yam_replay_support.py`
- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/check_yam_demos.py`
- `tests/test_check_replay_measurement.py`
- `tests/test_check_render.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.10.1 | T55. LeRobot and demo replay both request images 64 pixels wide and 48 pixels high. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_resolution` |
| 002.10.2 | T56. LeRobot and demo replay each reject any camera count other than three. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_camera_count` |
| 002.10.3 | T57. Both replay commands reject an all-black observation on any step, even when all three frame counters advance. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_black_replay_image` |
| 002.10.4 | T67. Both replay commands reject any step outside an active recording. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_inactive_recording` |
| 002.10.5 | T68. Both replay commands require exact action equality in source episode order 0, 1, and 2. The test swaps episodes with distinct fixture actions and requires failure. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_source_action_difference` |
| 002.10.6 | T69. Both replay commands reject missing or extra replay steps. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_wrong_step_count` |
| 002.10.7 | Neither replay check imports the other. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_command_dependency` |
| 002.10.8 | Neither replay check injects simulator imports into the replay support module's globals. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_module_globals` |
| 002.10.9 | Both replay checks load simulator-dependent modules after launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_replay_measurement.py -k test_replay_import_order` |
| 002.10.10 | Both replay commands reject a missing camera render on any step, even if its counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_missing_render` |
| 002.10.11 | Both replay commands reject any camera counter that stays constant or decreases, even with a fresh render. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_stale_counter` |

### 002.11 Pass the verified LeRobot recording to the worker

Branch `task/002.11-recording-snapshot`. Estimate 150 lines.

Files:

- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/check_common.py`
- `tests/test_lerobot_recording.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.11.1 | T66. LeRobot requires blob `51ff33cc01f18611939bf5f74e061a9d4b9c8a86` before replay or golden worker launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_reject_changed_recording` |
| 002.11.2 | T80. If the original recording changes after verification, LeRobot still reads source actions from the verified bytes and replays those bytes. | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_replay_uses_snapshot` |
| 002.11.3 | T81. If the original recording changes after verification, the LeRobot golden worker receives the verified bytes. | proposed `uv run --locked python -m unittest discover -s tests -p test_lerobot_recording.py -k test_worker_uses_snapshot` |

### 002.12 Verify demo export files

Branch `task/002.12-demo-export-files`. Estimate 145 lines.

Files:

- `scripts/checks/check_yam_demos.py`
- `tests/test_demo_exports.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.12.1 | T75. Demo export collection rejects any video feature count other than three. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_video_count` |
| 002.12.2 | T76. Demo export collection rejects missing or unexpected MP4 files for any episode or video feature. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_video_paths` |
| 002.12.3 | T77. Demo export collection rejects any empty export file, including a file outside the MP4 set. | proposed `uv run --locked python -m unittest discover -s tests -p test_demo_exports.py -k test_empty_export_file` |

### 002.13 Share PNG validation

Branch `task/002.13-png-validation`. Estimate 120 lines.

Files:

- `scripts/checks/check_yam_capture_support.py`
- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_benchmark.py`
- `tests/test_check_captures.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.13.1 | T43. Each R8 check of a saved capture rejects all-black images, even when pixel comparisons would succeed. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_black_png` |
| 002.13.2 | T44. Each saved capture check requires an RGB PNG 64 pixels wide and 64 pixels high. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_invalid_png` |

### 002.14 Share capture step checks

Branch `task/002.14-capture-step-checks`. Estimate 250 lines.

Files:

- `scripts/checks/frame_observer.py`
- `scripts/checks/check_yam_capture_support.py`
- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_benchmark.py`
- `tests/test_check_captures.py`
- `tests/test_check_render.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.14.1 | T32. Benchmark repeat mode exits zero exactly when two runs succeed, regardless of timing differences. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_benchmark_repeat` |
| 002.14.2 | T37. The instrumented benchmark rejects any decoded PNG pixel difference from the warmup snapshot. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_warmup_png_pixels` |
| 002.14.3 | T82. The overlay check and the instrumented benchmark reject any camera count other than three. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_camera_count` |
| 002.14.4 | T83. With three cameras, the overlay check and the instrumented benchmark reject a missing `top_camera`. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_missing_top_camera` |
| 002.14.5 | T88. The instrumented benchmark requests one warmup step and two timed steps. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_benchmark_steps_requested` |
| 002.14.6 | T22. Overlay and instrumented benchmark reject a missing render for any required camera on any step, even if its counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_missing_render` |
| 002.14.7 | T28. Overlay and instrumented benchmark reject a counter that stays constant or decreases, even when the camera renders a new frame. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_stale_counter` |
| 002.14.8 | The overlay and instrumented benchmark checks run without importing each other. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_command_dependency` |
| 002.14.9 | The overlay and instrumented benchmark checks inject no simulator imports into a support module's globals. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_module_globals` |
| 002.14.10 | The overlay and instrumented benchmark checks load simulator-dependent modules after launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_import_order` |
| 002.14.11 | T88. The instrumented benchmark rejects any total other than three completed environment steps. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_benchmark_steps_completed` |

### 002.15 Consolidate the overlay main block

Branch `task/002.15-overlay-main`. Estimate 215 lines.

Files:

- `scripts/checks/check_yam_overlays.py`
- `tests/test_check_captures.py`
- `tests/test_script_structure.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.15.1 | T23. The overlay check rejects any difference between the top camera render time and simulation time at capture, in seconds. Test all 50 saves. For each episode in turn, change only the top camera render time after its last stabilization step and before save. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_time` |
| 002.15.2 | T24. The overlay check requires exact equality with live poses at capture for position in meters, unitless quaternion components and yaw in radians. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_capture_pose` |
| 002.15.3 | T35. The overlay check rejects any pixel difference at save even when the render time and frame counter are correct. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_image_at_save` |
| 002.15.4 | T36. The overlay check rejects any decoded PNG pixel difference from the live capture. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_overlay_png_pixels` |
| 002.15.5 | T87. The overlay check rejects any manifest violation even when saved pixels and poses match. The `episodes` list in `manifest.json` must have exactly 50 entries. Each `episode_index` and `seed` must equal the entry's zero-based position. Each `image` must match its ordered path from `top_camera/episode_000.png` through `top_camera/episode_049.png`. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_captures.py -k test_invalid_manifest` |
| 002.15.6 | One module-level main block controls the overlay command. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_overlay_main` |

### 002.16 Verify ordered viewport renders

Branch `task/002.16-viewport-renders`. Estimate 140 lines.

Files:

- `scripts/checks/check_yam_viewports.py`
- `tests/test_check_viewports.py`
- `tests/test_check_render.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.16.1 | T84. The viewport check rejects any viewport count other than three. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_viewport_count` |
| 002.16.2 | T85. Each step requires the reference camera paths in top, left wrist and right wrist order, even when every counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_viewport_camera_order` |
| 002.16.3 | T86. The viewport check rejects a missing USD camera even when the viewport reports the correct path and its frame counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_viewports.py -k test_missing_usd_camera` |
| 002.16.4 | T22. A missing new render for any required camera or viewport fails the step, even when its counter advances. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_missing_render` |
| 002.16.5 | T28. The policy, LeRobot and demo replay, overlay, instrumented benchmark, and viewport checks require each reference frame counter to increase. The sole exception applies on terminal or truncated policy steps. On those steps, require a positive counter after reset. Verify counter behavior with a fresh render. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_render.py -k test_stale_counter` |

### 002.17 Share replay and generation options

Branch `task/002.17-recording-options`. Estimate 150 lines.

Files:

- `simscale/configs/appearance.py`
- `scripts/replay_data.py`
- `scripts/mimic/generate_dataset.py`
- `tests/test_recording_options.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.17.1 | T19. Both commands use one definition for each option in R7. | proposed `uv run --locked python -m unittest discover -s tests -p test_recording_options.py` |

### 002.18 Verify simulator launch and shutdown

Branch `task/002.18-check-lifecycle`. Estimate 245 lines.

Files:

- `scripts/checks/check_yam_benchmark.py`
- `scripts/checks/check_yam_demos.py`
- `scripts/checks/check_yam_lerobot.py`
- `scripts/checks/check_yam_mimic.py`
- `scripts/checks/check_yam_overlays.py`
- `scripts/checks/check_yam_policy.py`
- `scripts/checks/check_yam_replay.py`
- `scripts/checks/check_yam_sysid.py`
- `scripts/checks/check_yam_teleop.py`
- `scripts/checks/check_yam_viewports.py`
- `tests/test_check_launch.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.18.1 | T12. Each check command loads modules that require a running simulator only after launch. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_import_order` |
| 002.18.2 | T13. On import failure after launch, the app receives a nonzero close status. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_failed_import` |
| 002.18.3 | T14. On success, the app receives a zero close status. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_successful_close` |
| 002.18.4 | T25. On check failure after launch, the app receives a nonzero close status. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_launch.py -k test_failed_check` |

### 002.19 Verify array output modes

Branch `task/002.19-check-output-modes`. Estimate 230 lines.

Files:

- `scripts/checks/check_common.py`
- `tests/test_check_modes.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.19.1 | T21. For each of the nine checks, repeat mode exits nonzero on any R8 array difference between the two runs. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_repeat_difference` |
| 002.19.2 | T31. In normal mode, each of the nine checks exits nonzero on any R8 array difference from the saved golden files. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_saved_difference` |
| 002.19.3 | T38. Each of the nine checks exits zero when both repeat runs succeed and their arrays match, even if saved values differ. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_repeat_ignores_goldens` |
| 002.19.4 | T39. With valid inputs and `--output-dir`, each of the nine checks writes the expected outputs without comparing them with saved values. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_output_ignores_goldens` |
| 002.19.5 | T46. In each of the four modes, a violation of the R8 array rules causes a nonzero exit without changing any golden file. | proposed `uv run --locked python -m unittest discover -s tests -p test_check_modes.py -k test_invalid_arrays` |

### 002.20 Verify script structure and the full baseline

Branch `task/002.20-script-structure`. Estimate 230 lines.

Files:

- `tests/test_script_structure.py`

| ID | Criterion | Check |
| --- | --- | --- |
| 002.20.1 | T4. The main block count is one per command and zero per support module. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_main_blocks` |
| 002.20.2 | T5. Importing a support module starts no command. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_support_imports` |
| 002.20.3 | T6. No check command loads another check command in its process. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_check_imports` |
| 002.20.4 | T7. Each shared operation in R3 and R4 has one implementation used by all its callers. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_shared_operations` |
| 002.20.5 | T11. Each import in `scripts/checks/` is at module scope. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_module_scope` |
| 002.20.6 | T26. Importing `check_common` loads none of `pxr`, `torch` or `simscale`. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_common_imports` |
| 002.20.7 | T27. No check command injects simulator imports into another module's globals. | proposed `uv run --locked python -m unittest discover -s tests -p test_script_structure.py -k test_module_globals` |
| 002.20.8 | T20. All ten baseline checks succeed. | `uv run --locked python scripts/checks/run_yam_baseline.py --only check_yam_replay.py,check_yam_lerobot.py,check_yam_demos.py,check_yam_mimic.py,check_yam_sysid.py,check_yam_viewports.py,check_yam_teleop.py,check_yam_policy.py,check_yam_overlays.py,check_yam_benchmark.py` |

## Child tasks

None.

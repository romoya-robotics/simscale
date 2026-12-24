# Isaac Sim

## Install

- Install Isaac Sim only with `uv`, from `pyproject.toml` and `uv.lock`.
- In `pyproject.toml`, allow only Python 3.12. Isaac Sim needs it.
- Isaac Sim starts only after the human accepts the NVIDIA EULA in their own environment. The acceptance is the `OMNI_KIT_ACCEPT_EULA` variable, or the `EULA_ACCEPTED` file of the `isaacsim` package. Each checkout and each git worktree has its own project environment. Before you run Isaac Sim in a checkout or worktree, check that the acceptance holds there. When it is not accepted, ask the human to accept it. Never accept it for anyone, and never commit the acceptance.

## Code

- Run each process that uses Isaac Sim with the Python of the project environment. A scenario run is one example.
- To check how an Isaac Sim, Isaac Lab, Kit, or OpenUSD API behaves, run code in that environment. These APIs change between releases.
- Import no module from the `isaacsim/extsDeprecated` folder.

## Isaac Sim checks

- An Isaac Sim check is a run of a script in the repo. The run steps the simulation and checks the result. The repo tracks no list of Isaac Sim checks yet.
- Make each Isaac Sim check exit with a non-zero status when it fails. Pass that status to `SimulationApp.close`, because its fast shutdown ends the process.
- When a check keeps a value from a simulation buffer, copy it in the statement that reads it. Use a copy that owns its memory, such as one from `Tensor.clone`. A tensor, a Warp array, and their NumPy arrays can share the memory of the buffer. A later write to the buffer then changes the kept value.
- When the changed code uses rendered images, the check renders. It asserts that each step rendered at least one frame.
- When the changed code opens or binds a viewport, the check runs with that viewport. It asserts that each viewport rendered at least one frame per step.
- When a change affects how Isaac Sim environments restore saved settings, run the following Isaac Sim check before each commit.
  1. Start one environment with the requested settings. For a second environment, apply the saved settings to a configuration with different initial values before startup. Use the same seed.
  2. In each environment, read each affected value immediately after startup, before the first separate reset or step. Fail if either value differs from the requested value or if the values differ from each other. Apply the specified tolerance to each comparison.
  3. When saved settings can change a default and override it, change both values for the same setting. Give the override a different value. Expect the override in both environments.
  4. When restoration can add or remove sensors, test each supported change. After the first reset, fail if the active sensors or their data differ from the requirements.
- Use Isaac Sim checks to test the code that imports Isaac Sim or Isaac Lab modules, and each asset that Isaac Sim loads. Assert the units and the up axis of each asset.
- An Isaac Sim check can read each NVIDIA asset that the code or an asset under test loads from a URL. Examples are the Isaac Lab ground plane and the MDL materials of the workstation asset. This is an exception to "Use no network" in `AGENTS.md` and to `docs/agents/websites.md`.
- Before each commit that changes such code or asset, run the Isaac Sim checks that use it.
- Run each of these checks at the base commit too, with the same arguments and seeds. In the PR body, explain each result that differs.
- When the base commit lacks the check, or an argument that it takes, say so in the PR body.
- When an acceptance criterion needs Isaac Sim, make its command run an Isaac Sim check.
- Run each Isaac Sim check on a GPU that the locked Isaac Sim version supports.
- With the output of each Isaac Sim check, give the Isaac Sim version and the GPU model.

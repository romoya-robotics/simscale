# Python

## Code and tests

- Keep imports at module scope, outside functions and classes.
- Unless `docs/agents/isaac-sim.md` requires a later import, put imports at the top of the module.
- During review, check the placement of each import inside a block at module scope. Ruff can miss late imports inside these blocks.
- Write each record as a frozen dataclass. Put the value checks that `AGENTS.md` asks for in `__post_init__`. Raise `ValueError` for a bad value.
- Write an Isaac Lab config as a `configclass`, as the repo does. This is an exception to the immutable-record rule of `AGENTS.md`, because Isaac Lab and the repo change configs after they build them.
- Write each test as a method of a `unittest.TestCase` subclass.
- In a test, make each temporary folder with `tempfile.TemporaryDirectory`.

## Scripts that edit Markdown files

- Give the script the git blob id of each file before and after its edits. Compute each id as the git blob id of the file bytes, with no git filters. Use `none` for a file that does not exist.
- When a file already has its after id, the script skips it.
- Otherwise, when a file has its before id, the script edits it. After the edit, when the file does not have its after id, the script fails.
- Otherwise, the script fails.

## Tools

- A folder with its own `uv.lock`, such as `packages/robot_control`, is its own uv project. Run its checks from that folder, with its `pyproject.toml` and `uv.lock`. The rules below apply to each uv project.
- Keep the settings of each Python tool in the `pyproject.toml` of its uv project. Add no other config file, such as `pyrightconfig.json`.
- In `pyproject.toml`:
  - For Ruff and Pyright, set no `include` or `exclude` list, or any other setting that changes which files they check.
  - List each tool that you start with `uv run` as a development dependency.
- Commit each `uv.lock`.
- Run each `uv` command from the root of its uv project, in the checkout that holds your change. Otherwise, a check can leave files unchecked.

## Checks before each commit

- Run the unit tests with unittest discovery on the `tests` folder of the uv project.
- When the uv project tracks no test file, skip unittest. Write "not run: the uv project tracks no test file" as its result. Otherwise discovery runs the `tests` package of a dependency.
- Run Ruff with only `E9`, `F`, `E402`, and `PLC0415` on each tracked Python file. Add no finding that the base commit does not have. To count the findings of the base commit, run Ruff on the text of each file at that commit.
- Run each check except Ruff through `uv run` with its `--locked` option. Without it, `uv run` can update an out-of-date `uv.lock` and report no error.
- Ruff is not a project dependency. Run Ruff 0.17.7 as a `uv` tool.
- Check that each run imports the code of your checkout. The editable install of a project environment can point at another checkout. When it does, put the package folders of your checkout first on the import path.
- Each tool skips some files. Check what these runs cover. Ruff must check each tracked Python file. Unittest must run each tracked test.
  - Name each test file `test_<name>.py`, and put it directly in the `tests` folder at the root of its uv project. Unittest discovery collects only files whose names match `test*.py`.

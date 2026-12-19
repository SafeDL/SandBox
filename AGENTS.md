# Repository Guidelines

## Project Structure & Module Organization

This repository integrates CARLA, Autoware, ROS 2 tooling, experiment scripts, and a small Electron GUI. Core runtime scripts live under `experiment/_Sys/`, with vehicle launchers in `experiment/_Sys/car/` and bridge/helper nodes in `experiment/_Sys/tools/`. Experiment-specific analysis and validation code is under `experiment/Case/` and `experiment/Validation/`. GUI code is split into `GUI/backend/` for Python orchestration plugins, `GUI/frontend/` for static UI assets, and `GUI/electron/` for the desktop shell. External CARLA/Autoware bridge assets and maps are kept in `external/`; avoid editing vendored or generated assets unless the change is intentional.

## Build, Test, and Development Commands

Create the Python environment with:

```bash
conda env create -f environment_mmrhp.yml
conda activate mmrhp
```

Configure machine-local paths with:

```bash
cp environment.example environment.local
source environment.local
```

Validate path resolution without launching CARLA or ROS nodes:

```bash
MMRHP_VALIDATE_ONLY=1 ./experiment/_Sys/car/test_run_car.sh
```

Build bundled ROS plugins when needed:

```bash
cd external/op_ros_plugins
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

Run the Electron GUI from `GUI/electron/` with `npm install`, then `npm run dev`; package it with `npm run build`.

## Coding Style & Naming Conventions

Use Python 3.10-compatible code, four-space indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Keep ROS topic names, launch file names, and shell script names descriptive and stable because other launchers reference them. Prefer repository-relative paths over user-specific absolute paths; local overrides belong in `environment.local`.

## Testing Guidelines

Python tests are currently colocated with subsystem code, notably `SYS/carla_autoware_brige/test/` and launcher test scripts in `experiment/_Sys/car/`. Name new tests `test_*.py` and keep hardware/CARLA-dependent tests clearly separated from offline unit tests. Run targeted tests with:

```bash
python -m pytest SYS/carla_autoware_brige/test
```

For launchers, run validation mode first before starting CARLA, Autoware, or ROS graph processes.

## Commit & Pull Request Guidelines

This checkout has no existing commit history, so no repository-specific commit convention is established yet. Use concise imperative subjects such as `Add path validation for V2R launcher`. Pull requests should describe the affected subsystem, list commands or scenarios tested, mention required external services or hardware, and include screenshots for GUI changes. Link related issues or experiment notes when applicable.

## Security & Configuration Tips

Do not commit `environment.local`, credentials, machine-specific paths, ROS bags, logs, or generated experiment outputs. Large map assets such as point clouds should stay managed through Git LFS as documented in `docs/README.md`.

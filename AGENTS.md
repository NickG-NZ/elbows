# elbows

Robotics monorepo: simulation environments, policy training, and a Rust real-time runtime that runs learned
policies on real robots. Many coding agents work here in parallel, locally and in the cloud. `CLAUDE.md` is a
symlink to this file; edit `AGENTS.md`.

## Everywhere
- Python ≥ 3.11 with uv (no bare `pip install`); lint and format with ruff, test with pytest (dev group).
- Readable code: descriptive names, small modules, modern typing. No code in `__init__.py` beyond re-exports.
- Stay within your task's scope: other agents are editing other parts of the tree.
- Commits use Nick <nickmgoodson@gmail.com> as author and committer, with no agent identities or trailers.
  Interactive sessions commit and push to `main` (rebase first, never force-push). Autonomous agents (lanes,
  batch cloud sessions) branch, push and open a PR.
- Secrets live in Doppler (project `elbows`); never print, log or commit them, and no `.env` files.
- Never change a README without asking. Committed docs (`docs/`, READMEs) describe what exists, generically;
  status, plans, surveys and lessons go in `.notes/`. Read the relevant notes before related work, and add to
  `.notes/lessons.md` when you learn something the hard way.

## Modules
- **`elbows_sim/`: environments and tasks.** Shared task behavior, episode adapters, and simulator backends
  behind one `Sim` interface. Task behavior and core utilities also serve hardware deployment without constructing
  a simulator. Only `backends/` imports a simulator; a new backend must pass the backend contract tests.
- **`elbows_learn/`: training and deployment.** Generic methods, each with its recipes (how to learn each
  task, e.g. `rl/recipes/`), and `deploy/` (inference servers and concrete policy nodes for model/robot
  pairings; goals are runtime inputs, not deployment types). Policy nodes translate model observations/actions to the robot's supported command
  format; do not impose a universal joint-position controller interface. Depends on `elbows_sim`,
  never the reverse. In interactive sessions, ask before starting training runs. GPU work goes through Modal;
  cloud VMs have no GPU.
- **`elbows_rt/`: Rust real-time runtime.** `robotd` (the only process touching hardware), `robotctl`,
  `robotview`, device drivers, and Python bindings (`rt-py`, opt-in via the `robot` extra because it compiles
  Rust). Every process talks through an `rt-node` Node. The RT thread never allocates, locks, logs or blocks;
  every `unsafe` block gets a `// SAFETY:` comment. Run fmt, clippy and tests before committing. Design:
  `docs/middleware.md`, `docs/realtime-control.md`.
- **`hardware/`: real robots.** Each setup's `setup.toml` (`hardware/setups/<setup>/`) is committed; its
  calibration data and recordings are local, and rig notes go in its local `notes.md`. Nothing moves a robot
  without the user present and asking for it; never write servo settings (EEPROM) unprompted. Record commanded
  and measured state on hardware runs.
- **`autoresearch/`: autonomous research loops.** If you were launched as a lane, follow
  `autoresearch/program.md` exactly; it overrides this file.
- **`infra/`:** cloud session setup and network allowlist (`infra/cloud/`); one-time secrets bootstrap for
  humans (`infra/secrets/`). Agent infrastructure guide: `docs/agent-infra.md`.
- **`.notes/`:** committed working notes (status, plans, surveys, `lessons.md`).

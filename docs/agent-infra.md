# Running many agents: setup runbook

The setup has three layers:

```
 you / routines ──launch──▶ Claude Code cloud sessions (1 per lane or task; 4 vCPU, 16 GB, no GPU)
                               │   secrets: DOPPLER_TOKEN → SessionStart hook → env
                               ├──▶ Modal GPU containers (one per experiment, per-second billing)
                               └──▶ shared ledger (Modal Dict) + git branches on GitHub
```

Claude Code cloud is the agent runtime. It's good at running many long-lived sessions, but its VMs
have no GPU, so heavy compute goes to Modal. Doppler holds the secrets. Each cloud environment
holds exactly one secret, a read-only Doppler service token scoped to an agents-only config.

## One-time setup

### 1. GitHub
Push this repo to GitHub and install the Claude GitHub App on it (claude.ai/code prompts you).
Cloud sessions clone from GitHub and push their `ar/...` branches back.

### 2. Modal (GPU compute)
```bash
uv run modal setup                      # browser login
infra/secrets/bootstrap_modal.sh        # creates the holdout-salt secret + cache volume
```
Then, in the Modal dashboard, create an API token for agents and **set a workspace spend limit**.
Fifty lanes running H100s overnight costs real money.

### 3. Doppler (secrets)
elbows lives in its own Doppler workspace, separate from any other Doppler account you use. Log in
with a token scoped to the repo directory, so `doppler` inside `elbows/` uses that workspace and
everywhere else keeps your default login:
```bash
doppler login --scope "$(git rev-parse --show-toplevel)" --yes   # sign in with the elbows account
doppler me                                                        # inside the repo: shows the elbows workspace
doppler setup -p elbows -c dev --no-interactive                   # local dev: `doppler run -- <cmd>`
```
Pass `--scope` an absolute path; a typo there makes the CLI silently fall back to the global login.

```bash
infra/secrets/bootstrap_doppler.sh      # project `elbows`, config `dev_agents`, service token
doppler secrets set -p elbows -c dev MODAL_TOKEN_ID MODAL_TOKEN_SECRET   # shared infra → root `dev`
doppler secrets set -p elbows -c dev_agents AR_LEDGER=modal              # agent-only settings
```
Configs are organised by **infrastructure, not by who uses it**:

| config | holds | used by |
|---|---|---|
| `dev` (root) | shared dev infra credentials: Modal and other shared services | humans (`doppler run -- …`), manual training |
| `dev_agents` (branch of `dev`) | inherits all of `dev`, plus agent-only settings (`AR_*`) | Claude Code cloud sessions, via the `DOPPLER_TOKEN` service token |
| `stg` / `prd` | anything touching real robots or production | never agents |

`dev_agents` gets a secret when it's *written* to `dev`. If you delete a secret in `dev_agents`, it
stays deleted there until it's next written in `dev`. Because everything in `dev` flows to agents,
and agents (or a prompt injection) can read their whole environment, keep anything agents
shouldn't have out of `dev` (`dev_personal`, or `stg`/`prd`).

### 4. Claude Code cloud environment
At claude.ai/code, open the environment selector → **Add environment**, name it `elbows-agents`:

| field | value |
|---|---|
| Network access | **Custom**: paste `infra/cloud/allowed_domains.txt`, tick "include default list" |
| Setup script | paste `infra/cloud/setup.sh` (installs Doppler CLI + Modal; needs no secrets) |
| Environment variables | `DOPPLER_TOKEN=dp.st.dev_agents.…` (only this) |
| Network secrets | optional, see below |

Then run `/remote-env` in the CLI and make `elbows-agents` the default.

### 5. Repo settings (needs your approval)
Copy `infra/cloud/claude-settings.proposed.json` to `.claude/settings.json`. It wires the
SessionStart hook that loads Doppler secrets, raises the Bash timeout to 15 min (experiments are
long-running foreground commands), and pre-approves the `ar`/git commands the loop uses. Hooks in
your personal `~/.claude/settings.json` don't reach cloud sessions; this file does.

### How secrets flow
1. The setup script runs before env vars exist, so it only installs the `doppler` binary.
2. On session start, `infra/cloud/session_start.sh` runs `doppler secrets download` with
   `$DOPPLER_TOKEN` and appends `export KEY=…` lines to `$CLAUDE_ENV_FILE`. Claude Code sources that
   file before every Bash command. Values are never printed into the transcript.
3. Rotating a secret in Doppler takes effect in new sessions. Revoking the service token cuts off
   every environment at once.

## Launching work

**Research lanes** (see `autoresearch/README.md`):
```bash
autoresearch/scripts/launch.sh <task> "a:focus…" "b:focus…" "c:focus…"
```

**General coding tasks:** one cloud session per independent task, from any terminal:
```bash
claude --cloud "Implement X per docs/specs/x.md; open a PR"
claude --cloud "Fix flaky test in …; open a PR"
claude --teleport            # pull a cloud session into your local terminal
```
Locally, `claude -w <name> --tmux` gives each session its own git worktree.

**Recurring work:** `/schedule` creates routines (cron, GitHub-event, or API-triggered cloud
sessions), e.g. a daily run of `autoresearch/prompts/review.md` (the research director).


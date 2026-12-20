#!/usr/bin/env bash
# Launch autoresearch lanes in parallel, one session per lane using the calling agent itself
# (Antigravity `agy`, Codex `codex`, or Claude Code `claude`).
#
#   autoresearch/scripts/launch.sh [--local|--cloud] [--agent auto|agy|codex|claude] [--model <model>] [--dry-run] \
#     <task> <lane>[:<focus>] [<lane>[:<focus>] ...]
#
#   autoresearch/scripts/launch.sh so101-righting \
#     "ppo:train multi-shape righting from scratch with PPO" \
#     "dapg:bootstrap from scripted expert demos with DAPG"
#
# Agent selection (--agent auto, the default):
#   - Detects the calling agent from its runtime env vars (ANTIGRAVITY_* -> agy, CODEX_* -> codex,
#     CLAUDECODE / CLAUDE_CODE_* -> claude), so whichever agent starts lanes spawns instances of itself.
#   - Outside an agent session, falls back to the first available CLI (claude, agy, codex).
# Mode selection:
#   - `claude`: defaults to cloud (`claude --cloud`); --local uses `claude -w ... --tmux --permission-mode auto`.
#   - `agy`:    defaults to local worktree + tmux (`agy --mode auto --dangerously-skip-permissions -p`);
#               --cloud uses `agy --remote-agent`.
#   - `codex`:  local worktree + tmux (`codex exec --dangerously-bypass-approvals-and-sandbox`).
set -euo pipefail

mode=auto
agent="${AR_AGENT:-auto}"
model=""
dry_run=0

while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --local) mode=local; shift ;;
    --cloud) mode=cloud; shift ;;
    --agent) agent="${2:?--agent needs a value (auto|agy|codex|claude)}"; shift 2 ;;
    --model) model="${2:?--model needs a value}"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

task="${1:?usage: launch.sh [--local|--cloud] [--agent auto|agy|codex|claude] [--model <model>] <task> <lane>[:<focus>] ...}"; shift
[[ $# -gt 0 ]] || { echo "give at least one lane" >&2; exit 2; }
root="$(git rev-parse --show-toplevel)"
[[ -f "$root/autoresearch/tasks/$task/task.toml" ]] || { echo "no such task: $task" >&2; exit 2; }

detect_agent() {
  if [[ "$agent" != "auto" ]]; then
    echo "$agent"
    return
  fi
  if [[ -n "${ANTIGRAVITY_AGENT:-}${ANTIGRAVITY_CONVERSATION_ID:-}${ANTIGRAVITY_APP_DATA_DIR:-}" ]]; then
    echo "agy"
  elif [[ -n "${CODEX_THREAD_ID:-}${CODEX_SANDBOX:-}${CODEX_CI:-}${OPENAI_CODEX:-}" ]]; then
    echo "codex"
  elif [[ -n "${CLAUDECODE:-}${CLAUDE_CODE_ENTRYPOINT:-}${CLAUDE_CODE_SESSION_ID:-}" ]]; then
    echo "claude"
  else
    for candidate in claude agy codex; do
      if command -v "$candidate" >/dev/null 2>&1; then
        echo "$candidate"
        return
      fi
    done
    echo "error: could not detect agent CLI (tried claude, agy, codex); pass --agent" >&2
    exit 1
  fi
}

resolved_agent="$(detect_agent)"
case "$resolved_agent" in
  agy|codex|claude) ;;
  *) echo "unknown agent: $resolved_agent (expected agy, codex, or claude)" >&2; exit 2 ;;
esac

if [[ "$mode" == "auto" ]]; then
  if [[ "$resolved_agent" == "claude" ]]; then
    mode=cloud
  else
    mode=local
  fi
fi

if [[ "$resolved_agent" == "codex" && "$mode" == "cloud" ]]; then
  echo "codex has no --cloud mode in launch.sh; use --local" >&2
  exit 2
fi

if [[ "$mode" == "cloud" ]]; then
  branch="$(git rev-parse --abbrev-ref HEAD)"
  if ! git diff --quiet HEAD || [[ -n "$(git log "origin/$branch..HEAD" 2>/dev/null)" ]]; then
    echo "warning: local changes or unpushed commits; cloud sessions clone origin/$branch" >&2
  fi
fi

ensure_worktree() {
  local lane="$1"
  local wt="$root/autoresearch/.worktrees/ar-$task-$lane"
  local br="ar/$task/$lane"
  if [[ -d "$wt" ]]; then
    echo "$wt"
    return
  fi
  mkdir -p "$root/autoresearch/.worktrees"
  if git -C "$root" show-ref --verify --quiet "refs/heads/$br"; then
    git -C "$root" worktree add "$wt" "$br" >&2
  elif git -C "$root" show-ref --verify --quiet "refs/remotes/origin/$br"; then
    git -C "$root" worktree add --track -b "$br" "$wt" "origin/$br" >&2
  else
    git -C "$root" worktree add -b "$br" "$wt" HEAD >&2
  fi
  echo "$wt"
}

run_or_echo() {
  if [[ "$dry_run" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

for spec in "$@"; do
  lane="${spec%%:*}"
  focus=""; [[ "$spec" == *:* ]] && focus="${spec#*:}"
  session="ar-${task}-${lane}"
  prompt="You are an autoresearch lane. TASK=$task LANE=$lane FOCUS=${focus:-none}.
Read autoresearch/program.md and follow it exactly, starting with Setup. Run experiments with \`uv run ar run\`.
Never stop to ask whether to continue; loop until interrupted."

  if [[ "$resolved_agent" == "claude" ]]; then
    model_args=()
    [[ -n "$model" ]] && model_args=(--model "$model")
    if [[ "$mode" == "cloud" ]]; then
      echo ">> claude cloud lane $lane"
      run_or_echo claude --cloud ${model_args[@]+"${model_args[@]}"} "$prompt"
    else
      echo ">> claude local lane $lane (worktree ar-$task-$lane)"
      if [[ "$dry_run" -eq 1 ]]; then
        run_or_echo claude -w "ar-$task-$lane" --tmux --permission-mode auto ${model_args[@]+"${model_args[@]}"} "$prompt"
      else
        (cd "$root" && env -u CLAUDECODE claude -w "ar-$task-$lane" --tmux --permission-mode auto ${model_args[@]+"${model_args[@]}"} "$prompt") &
        sleep 2
      fi
    fi

  elif [[ "$resolved_agent" == "agy" ]]; then
    model_args=()
    [[ -n "$model" ]] && model_args=(--model "$model")
    if [[ "$mode" == "cloud" ]]; then
      echo ">> agy remote lane $lane"
      run_or_echo env -u ANTIGRAVITY_CONVERSATION_ID -u ANTIGRAVITY_ROOT_CONVERSATION_ID -u ANTIGRAVITY_TRAJECTORY_ID \
        agy --remote-agent --mode auto --dangerously-skip-permissions ${model_args[@]+"${model_args[@]}"} -p "$prompt"
    else
      wt="$root/autoresearch/.worktrees/ar-$task-$lane"
      [[ "$dry_run" -eq 0 ]] && wt="$(ensure_worktree "$lane")"
      mkdir -p "$root/autoresearch/.ledger"
      log_file="$root/autoresearch/.ledger/lane-${task}-${lane}.log"
      echo ">> agy local lane $lane (worktree $wt, tmux $session)"
      cmd_str="env -u ANTIGRAVITY_CONVERSATION_ID -u ANTIGRAVITY_ROOT_CONVERSATION_ID -u ANTIGRAVITY_TRAJECTORY_ID -u ANTIGRAVITY_SOURCE_METADATA agy --mode auto --dangerously-skip-permissions"
      [[ -n "$model" ]] && cmd_str+=" --model $(printf '%q' "$model")"
      cmd_str+=" --log-file $(printf '%q' "$log_file") -p $(printf '%q' "$prompt")"
      if tmux has-session -t "$session" 2>/dev/null; then
        echo "tmux session $session already exists; attach with: tmux attach -t $session" >&2
      else
        run_or_echo tmux new-session -d -s "$session" -c "$wt" "$cmd_str"
      fi
    fi

  elif [[ "$resolved_agent" == "codex" ]]; then
    wt="$root/autoresearch/.worktrees/ar-$task-$lane"
    [[ "$dry_run" -eq 0 ]] && wt="$(ensure_worktree "$lane")"
    echo ">> codex local lane $lane (worktree $wt, tmux $session)"
    cmd_str="env -u CODEX_THREAD_ID codex exec --dangerously-bypass-approvals-and-sandbox -C $(printf '%q' "$wt")"
    [[ -n "$model" ]] && cmd_str+=" -m $(printf '%q' "$model")"
    cmd_str+=" $(printf '%q' "$prompt")"
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "tmux session $session already exists; attach with: tmux attach -t $session" >&2
    else
      run_or_echo tmux new-session -d -s "$session" -c "$wt" "$cmd_str"
    fi
  fi
done
wait

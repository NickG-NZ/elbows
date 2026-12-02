# Agent infra: notes

From docs/agent-infra.md, 2026-12-01.

## Known limits (as of Nov 2026, check the docs as they change)
- Cloud VMs: about 4 vCPU / 16 GB / 30 GB disk, no GPU. Org-level cap on concurrent sessions
  (undocumented number). Usage counts against your Claude plan's rate limits.
- Setup script: < 5 min, cached ~7 days, no env vars.
- Idle sessions pause and lose background processes. This is why `ar run` is a blocking
  foreground command, not a background job.
- No public API for creating ad-hoc sessions other than `claude --cloud` and routine `/fire`
  triggers. For >20 lanes, or GPU-colocated agents, use self-hosted environments
  (`claude --cloud --environment ccpool_…`) or run Claude Code headless inside your own containers.

## Why Doppler

**Why Doppler, and what else to consider.** Doppler is a good choice: service tokens per config,
audit logs, one-click rotation, and syncs to GitHub Actions, Modal, AWS and others. **Infisical** is
the open-source near-equivalent if you want to self-host. **1Password service accounts** suit you
if the team already lives in 1Password. Claude Code also has **network secrets**: the proxy injects
a header for listed hosts, so the agent never sees the key. Use those for plain-HTTPS APIs (W&B,
Hugging Face, internal APIs) on top of Doppler. They can't carry Modal's credentials, which travel
over gRPC rather than a simple header, and they don't apply to setup scripts.


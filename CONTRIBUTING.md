# Contributing to dr_forge

Thanks for your interest! A few conventions keep this codebase coherent.

## Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
bash scripts/install-git-hooks.sh   # pre-commit secret scan
```

## Ground rules

- **Never commit secrets.** API keys live in `~/.anthropic_key` or an untracked `.env`, never in the
  repo. The pre-commit hook (`scripts/check_secrets.sh`) blocks `sk-ant-…` and similar; don't bypass
  it with `--no-verify` unless you're certain.
- **Tests first, GPU-free.** Core logic must be unit-testable without Isaac Lab or a GPU — keep
  container-coupled work behind injectable seams (see `RewardStage`/`RappStage`'s `*_runner` params).
  Run `pytest` before pushing.
- **New tasks are data, not code.** Add a `TaskSpec` under `src/dr_forge/specs/`; do not special-case
  a task inside the framework core.
- **Style.** `ruff` (line length 120), type hints on signatures, small focused modules (<800 lines),
  prefer immutable dataclasses. Don't introduce mutation where a copy will do.

## Validating against hardware

The GPU stages (`reward`, `rapp`) run inside the cf_lab Isaac Lab container via the compose override.
Validate with a tiny config first (small `--k/--iters/--num-envs`) before full-size runs, and confirm
no run artifacts leak into the target task repo.

## Commits / PRs

Conventional-commit style (`feat:`, `fix:`, `test:`, `docs:`). Describe what was validated and how.

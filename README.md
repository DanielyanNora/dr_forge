# dr_forge

**Universal LLM-guided sim-to-real RL automation for NVIDIA Isaac Lab.**

`dr_forge` is an independent reimplementation of the [DrEureka](https://github.com/eureka-research/DrEureka)
algorithm for the *modern* stack — **Isaac Lab 2.3.x / Isaac Sim 5.1, manager-based environments,
rsl_rl PPO** — driven by the **Anthropic Claude** API (Opus 4.8 by default). Point it at a task spec
and it runs the three DrEureka stages end to end:

1. **Reward generation** — Claude writes and evolves a reward function over `N` rounds of
   "generate `K` candidates → train → score by a task oracle → reflect on the best".
2. **RAPP (Reward-Aware Physics Prior)** — sweep each physics parameter, hold it constant, roll out
   the Stage-1 policy, and measure the *feasible window* where the policy still succeeds.
3. **Domain-randomization generation** — Claude picks which parameters to randomize and how wide,
   bounded by the RAPP windows; train the final deployable policies.

It is **task-agnostic**: every robot/task detail lives in one `TaskSpec`; the core never changes
between tasks. Shipped examples: `recovery_ayg` (quadruped fall-recovery) and `velocity_ayg`
(velocity tracking) — the latter onboarded as pure data with a different oracle strategy.

## Design principles

- **Non-invasive.** `dr_forge` is its own repo. It never edits your task package — it imports it
  read-only (so `gym.register` fires) and shells out to your existing `train.py` / eval scripts.
- **No monkeypatching.** Reward injection swaps `env_cfg.rewards` **before `gym.make`** via a thin
  train shim; DR/RAPP edit `env_cfg.events`. Nothing rewrites your env source.
- **Subprocess-per-candidate.** Each candidate trains in its own process pinned to a GPU
  (`CUDA_VISIBLE_DEVICES`); parallel multi-GPU fan-out and crash isolation come for free.
- **Pluggable oracle.** Fitness is either parsed from an eval script's stdout (`EVAL_SCRIPT`) or read
  from a TensorBoard scalar (`REWARD_TERM`) — reward-independent and robust.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest        # 66 GPU-free unit tests
bash scripts/install-git-hooks.sh # optional: pre-commit secret scan
```

`dr_forge`'s orchestrator runs on the host Python and shells out to the Isaac Lab container; it does
**not** import `isaaclab`/`torch` itself.

## Bring your own Anthropic key

The LLM stages (reward-gen, DR-gen) need an Anthropic API key — **yours**, billed to **your** account
(separate from any Claude subscription; the API needs its own credit). RAPP and all training/eval need
no key.

```bash
# put your key in a private file (dr_forge reads ~/.anthropic_key if ANTHROPIC_API_KEY is unset):
read -rs KEY && printf '%s' "$KEY" > ~/.anthropic_key && unset KEY
chmod 600 ~/.anthropic_key
```

The key is **never** stored in the repo. Cloning this project gives you code with no key; each user
supplies their own, and their usage bills their own account.

## Usage

```bash
# Stage 1 — evolve a reward (needs API key + GPU container)
dr_forge reward  --spec recovery_ayg --k 16 --iters 5 --num-envs 4096 --gpus 0

# Stage 2 — RAPP feasible windows for a trained policy (no API key)
dr_forge rapp    --spec recovery_ayg --checkpoint /path/to/model.pt --gpus 0

# Stage 3 — DR generation: LLM picks ranges within the RAPP windows, trains final policies
dr_forge dr      --spec recovery_ayg --windows runs/<...>/rapp/windows.json --rewards runs/<...>/reward/best

# All three chained in one run
dr_forge run-all --spec recovery_ayg --gpus 0,1,2,3 --per-gpu 1
```

Outputs land under `runs/<task_id>/<timestamp>/` (gitignored): generated candidate code, fitness,
RAPP `windows.json`/`windows.md`, and LLM transcripts.

## Onboarding a new task

Write one `TaskSpec` (see `src/dr_forge/specs/recovery_ayg.py`). You provide: the gym ids, a task
description + safety instruction, a `RewardContext` (the safe env-attribute surface + reusable
helpers shown to the LLM), an `OracleSpec` (how success is measured), and the randomizable
`ParamSpec`s (grids + how each maps onto an Isaac Lab event term). No framework code changes.

## Project status

**v0.1.0** — all three stages GPU-validated end-to-end (real Claude Opus 4.8 + Isaac Sim), 79 tests.

| Stage / milestone | Status |
|---|---|
| M0 contracts + utilities | done |
| M1 execution + reward injection | **GPU-validated** |
| M2 Claude client + prompts | done |
| M3 reward generation (Stage 1) | **GPU-validated** |
| M4 RAPP (Stage 2) | **GPU-validated** |
| M5 DR generation (Stage 3) | **GPU-validated** |
| M6 packaging + 2nd example spec | done |
| `run-all` (chain all three) | done (unit-tested) |

## Attribution

Reimplements the DrEureka method (MIT) and adapts small utilities from NVIDIA's
[IsaacLabEureka](https://github.com/isaac-sim/IsaacLabEureka) (Apache-2.0). See `NOTICE`. Licensed MIT.

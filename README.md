# dr_forge

**Universal LLM-guided sim-to-real RL automation for NVIDIA Isaac Lab.**

`dr_forge` is an independent reimplementation of the [DrEureka](https://github.com/eureka-research/DrEureka)
algorithm for the *modern* stack — **Isaac Lab 2.3.x / Isaac Sim 5.1, manager-based environments,
rsl_rl PPO** — driven by the **Anthropic Claude** API (Opus 4.8 by default). Point it at a task
spec and it runs the three DrEureka stages end to end:

1. **Reward generation** — an LLM writes and evolves a reward function over `N` iterations of
   "generate `K` candidates → train → score by a task oracle → reflect on the best".
2. **RAPP (Reward-Aware Physics Prior)** — sweep each physics parameter, hold it constant, roll out
   the Stage-1 policy, and measure the *feasible window* where the policy still succeeds.
3. **Domain-randomization generation** — the LLM picks which parameters to randomize and how wide,
   bounded by the RAPP windows; train the final deployable policies.

It is **task-agnostic**: every robot/task detail lives in one `TaskSpec`; the core never changes
between tasks. The first shipped example targets the Ayg quadruped fall-recovery task in `cf_lab`.

## Design principles

- **Non-invasive.** `dr_forge` is its own repo. It never edits your task package — it imports it
  read-only (so `gym.register` fires) and shells out to your existing `train.py` / eval scripts.
- **No monkeypatching.** Reward injection swaps `env_cfg.rewards` **before `gym.make`** via a thin
  train shim; DR/RAPP edit `env_cfg.events`. Nothing rewrites your env source.
- **Subprocess-per-candidate.** Each candidate trains in its own process pinned to a GPU
  (`CUDA_VISIBLE_DEVICES`), enabling parallel multi-GPU fan-out and crash isolation.
- **Pluggable oracle.** Fitness comes from running your eval script and parsing one stdout line —
  reward-independent and robust.

## Status

Early development. **M0 (contracts + GPU-free utilities + first task spec + tests)** is complete and
unit-tested. See `dr_forge/` source and `tests/`.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest        # GPU-free unit tests
```

## Attribution

Reimplements the DrEureka method (MIT) and adapts small utilities from NVIDIA's
[IsaacLabEureka](https://github.com/isaac-sim/IsaacLabEureka) (Apache-2.0). See `NOTICE`.
Licensed MIT.

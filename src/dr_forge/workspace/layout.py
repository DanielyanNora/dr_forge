"""Run-directory layout: where generated code, logs, windows, and transcripts land.

    runs/<task_id>/<timestamp>/
      reward/iter{i}/cand{k}/   (gen_rewards_mdp.py, gen_rewards_cfg.py, fitness.json)
      reward/best/
      rapp/                     (windows.json, windows.md, <param>/...)
      dr/                       (llm_choice.json, cand{k}/, best/)
      llm/                      (raw prompts + replies + token ledger)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """Filesystem layout for one dr_forge run. ``timestamp`` is supplied by the caller."""

    root: Path
    task_id: str
    timestamp: str

    @classmethod
    def create(cls, runs_root: str | Path, task_id: str, timestamp: str) -> "RunLayout":
        # Absolute so paths handed to the container (events.json, rewards_dir, logdir) translate via
        # the launcher's mount map -- a relative path would not match any mount prefix and would fail
        # inside the container (cwd /workspace/cf_lab).
        root = (Path(runs_root).resolve()) / task_id / timestamp
        layout = cls(root=root, task_id=task_id, timestamp=timestamp)
        for sub in (layout.reward_dir, layout.rapp_dir, layout.dr_dir, layout.llm_dir):
            sub.mkdir(parents=True, exist_ok=True)
        return layout

    @property
    def reward_dir(self) -> Path:
        return self.root / "reward"

    @property
    def rapp_dir(self) -> Path:
        return self.root / "rapp"

    @property
    def dr_dir(self) -> Path:
        return self.root / "dr"

    @property
    def llm_dir(self) -> Path:
        return self.root / "llm"

    def candidate_dir(self, iteration: int, candidate: int) -> Path:
        d = self.reward_dir / f"iter{iteration}" / f"cand{candidate}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def reward_best_dir(self) -> Path:
        d = self.reward_dir / "best"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def candidate_run_name(self, iteration: int, candidate: int) -> str:
        """Deterministic rsl_rl run_name so the TB log dir is unambiguous."""
        return f"{self.task_id}_i{iteration}_c{candidate}"

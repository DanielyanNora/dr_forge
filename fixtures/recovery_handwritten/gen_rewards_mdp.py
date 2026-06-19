# Copyright (c) 2026 Nora. MIT License.
"""Hand-written reward helpers for the M1 injection smoke test (stand-in for LLM output).

Exercises the generated-helper (``g.*``) import path. Uses ONLY the documented safe env API.
"""

from __future__ import annotations

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg


def height_above_feet(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Tiny dense shaping: clamped base height above the mean foot height (terrain-relative)."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_ids, _ = asset.find_bodies(".*_Foot")
    foot_z = asset.data.body_pos_w[:, foot_ids, 2].mean(dim=1)
    h = asset.data.root_pos_w[:, 2] - foot_z
    return torch.clamp(h, min=0.0, max=0.4)

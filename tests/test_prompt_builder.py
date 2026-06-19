"""Unit tests for prompt rendering and Claude payload assembly."""

import pytest

from dr_forge.llm import prompt_builder as pb
from dr_forge.spec import get_spec

pytestmark = pytest.mark.unit


def test_reward_system_blocks_have_cached_context():
    spec = get_spec("recovery_ayg")
    blocks = pb.reward_system_blocks(spec)
    assert len(blocks) == 2
    # the big context block is cache-controlled; the system block is not
    assert "cache_control" not in blocks[0]
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}
    # safety lands in the system prompt; task + safe API land in the context block
    assert "real" in blocks[0]["text"].lower()
    ctx = blocks[1]["text"]
    assert "belly-up" in ctx
    assert "projected_gravity_b" in ctx
    assert "SUCCESS" in ctx or "recover" in ctx


def test_initial_user_is_short_and_asks_for_two_blocks():
    text = pb.reward_initial_user()
    assert "two" in text.lower()
    assert "python" in text.lower()


def test_reflection_renders_metrics():
    text = pb.reward_reflection_user(
        fitness=42.5, fitness_units="%", component_lines="base_height: [..]",
        global_lines="Train/mean_reward: [..]", train_iters=1500, log_every=150,
    )
    assert "42.500" in text
    assert "base_height" in text and "Train/mean_reward" in text
    assert "1500" in text


def test_dr_user_includes_windows_menu():
    spec = get_spec("recovery_ayg")
    text = pb.dr_user(spec, windows_menu="- friction: feasible [0.1, 5.0]")
    assert "friction: feasible [0.1, 5.0]" in text
    assert "json" in text.lower()

"""Unit tests for code/JSON extraction from LLM responses."""

import pytest

from dr_forge.llm.extract import extract_json_block, extract_last_python_block, extract_python_blocks

pytestmark = pytest.mark.unit


def test_extracts_multiple_python_blocks_in_order():
    text = "first:\n```python\na = 1\n```\nthen:\n```python\nb = 2\n```"
    blocks = extract_python_blocks(text)
    assert blocks == ["a = 1", "b = 2"]
    assert extract_last_python_block(text) == "b = 2"


def test_handles_unlabeled_fence():
    assert extract_python_blocks("```\nx = 3\n```") == ["x = 3"]


def test_no_block_returns_empty_and_none():
    assert extract_python_blocks("no code here") == []
    assert extract_last_python_block("no code here") is None


def test_extract_fenced_json():
    text = 'reasoning...\n```json\n{"randomize": [{"param": "friction", "lo": 0.3, "hi": 3.0}]}\n```'
    obj = extract_json_block(text)
    assert obj["randomize"][0]["param"] == "friction"


def test_extract_bare_json():
    obj = extract_json_block('here it is {"a": 1, "b": [2, 3]} done')
    assert obj == {"a": 1, "b": [2, 3]}


def test_no_json_raises():
    with pytest.raises(ValueError):
        extract_json_block("nothing structured here")

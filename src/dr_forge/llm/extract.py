"""Extract code / JSON from an LLM response.

The ```python ... ``` fence convention works identically for Claude and GPT. Adapted from
IsaacLabEureka's ``extract_code_from_response`` (Apache-2.0): we return ALL python blocks (the
reward stage may emit a helpers block + a cfg block) and provide a JSON extractor for the DR stage.
"""

from __future__ import annotations

import json
import re
from typing import Any

_PY_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BARE_JSON = re.compile(r"(\{.*\})", re.DOTALL)


def extract_python_blocks(text: str) -> list[str]:
    """Return every fenced code block's body, in order. Empty list if none."""
    return [m.group(1).strip() for m in _PY_FENCE.finditer(text)]


def extract_last_python_block(text: str) -> str | None:
    """Return the last fenced code block (convention: the final/most-complete answer)."""
    blocks = extract_python_blocks(text)
    return blocks[-1] if blocks else None


def extract_json_block(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response (fenced first, then bare).

    Raises ``ValueError`` if no parseable JSON object is found.
    """
    for pattern in (_JSON_FENCE, _BARE_JSON):
        match = pattern.search(text)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
    raise ValueError("No parseable JSON object found in LLM response.")

"""Stage 3 -- LLM domain-randomization generation: validate chosen ranges, build the DR config, train."""

from dr_forge.dr.apply import DrChoice, DrConfig, validate_and_build

__all__ = ["DrChoice", "DrConfig", "validate_and_build"]

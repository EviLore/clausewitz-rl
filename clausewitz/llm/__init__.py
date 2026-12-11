"""Open-weight LLM (Qwen3 / MLX) General Staff, LoRA-GRPO, and Continual RL modules."""

from clausewitz.llm.prompting import (
    OPERATIONAL_POSTURES,
    OPERATIONAL_SECTORS,
    OperationalOrder,
    parse_operational_order,
    serialize_staff_briefing,
)

__all__ = [
    "OPERATIONAL_POSTURES",
    "OPERATIONAL_SECTORS",
    "OperationalOrder",
    "parse_operational_order",
    "serialize_staff_briefing",
]

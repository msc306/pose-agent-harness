"""Hard limits for one run. The harness checks them, the model cannot change them."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Limits:
    max_steps: int = 12                 # model requests per run
    max_seconds: float = 600.0          # active time, summed over resumes
    max_cost_usd: float = 0.25          # model cost plus booked tool cost
    max_retries: int = 2                # retries after a transient tool or model error
    max_invalid_calls: int = 4          # rejected tool calls before the run stops
    max_calls_per_tool: dict[str, int] = field(default_factory=dict)

    def exceeded(self, *, steps: int, seconds: float, cost_usd: float) -> str | None:
        """Return the name of the first limit that is used up, or None."""
        if steps >= self.max_steps:
            return "max_steps"
        if seconds >= self.max_seconds:
            return "max_seconds"
        if cost_usd >= self.max_cost_usd:
            return "max_cost_usd"
        return None

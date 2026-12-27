"""Configuration schema and YAML loading helpers for LoopGuard."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """Per-1K-token pricing for a model."""

    input_per_1k: float = Field(ge=0.0)
    output_per_1k: float = Field(ge=0.0)


def _default_pricing() -> dict[str, ModelPricing]:
    return {
        "gpt-4o": ModelPricing(input_per_1k=0.0025, output_per_1k=0.010),
        "gpt-4o-mini": ModelPricing(input_per_1k=0.00015, output_per_1k=0.0006),
        "claude-3-5-sonnet": ModelPricing(input_per_1k=0.003, output_per_1k=0.015),
        "claude-3-7-sonnet": ModelPricing(input_per_1k=0.003, output_per_1k=0.015),
        "default": ModelPricing(input_per_1k=0.0025, output_per_1k=0.010),
    }


_FALLBACK_PRICING = ModelPricing(input_per_1k=0.0025, output_per_1k=0.010)


class LoopGuardConfig(BaseModel):
    """Runtime configuration for LoopGuard circuit breaker and proxy."""

    repeat_threshold: int = Field(default=3, ge=2)
    thrashing_window: int = Field(default=6, ge=4)
    window_size: int = Field(default=20, ge=4)
    error_streak_limit: int = Field(default=3, ge=1)
    max_session_tokens: int = Field(default=50_000, ge=1)
    max_session_cost_usd: float = Field(default=1.00, gt=0.0)
    estimated_runaway_calls_prevented: int = Field(default=12, ge=1)
    db_path: str = "loopguard.db"
    upstream_url: str = "https://api.openai.com"
    pricing: dict[str, ModelPricing] = Field(default_factory=_default_pricing)

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate USD cost for token usage using exact, prefix, or default pricing."""
        model_key = model.lower()
        normalized = {k.lower(): v for k, v in self.pricing.items()}

        if model_key in normalized:
            price = normalized[model_key]
        else:
            prefix_matches = [
                (k, v) for k, v in normalized.items() if k != "default" and model_key.startswith(k)
            ]
            if prefix_matches:
                # Choose longest prefix so e.g. "gpt-4o-mini-2024-07-18" matches "gpt-4o-mini".
                _, price = max(prefix_matches, key=lambda item: len(item[0]))
            else:
                price = normalized.get("default", _FALLBACK_PRICING)

        in_tokens = max(0, prompt_tokens)
        out_tokens = max(0, completion_tokens)
        return (in_tokens / 1000.0) * price.input_per_1k + (
            out_tokens / 1000.0
        ) * price.output_per_1k


DEFAULT_CONFIG_YAML = """\
# LoopGuard configuration
repeat_threshold: 3
thrashing_window: 6
window_size: 20
error_streak_limit: 3
max_session_tokens: 50000
max_session_cost_usd: 1.00
estimated_runaway_calls_prevented: 12
db_path: loopguard.db
upstream_url: https://api.openai.com
pricing:
  gpt-4o:
    input_per_1k: 0.0025
    output_per_1k: 0.010
  gpt-4o-mini:
    input_per_1k: 0.00015
    output_per_1k: 0.0006
  claude-3-5-sonnet:
    input_per_1k: 0.003
    output_per_1k: 0.015
  claude-3-7-sonnet:
    input_per_1k: 0.003
    output_per_1k: 0.015
  default:
    input_per_1k: 0.0025
    output_per_1k: 0.010
"""


def load_config(path: str | Path | None = None) -> LoopGuardConfig:
    """Load and validate LoopGuardConfig from a YAML file.

    When ``path`` is ``None``, checks ``loopguard.yaml`` in the current working directory
    and returns default configuration if it does not exist. When an explicit ``path`` is
    given and missing, raises ``FileNotFoundError``.
    """
    if path is None:
        default_path = Path("loopguard.yaml")
        if not default_path.exists():
            return LoopGuardConfig()
        target = default_path
    else:
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Config file not found: {target}")

    raw_text = target.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if data is None:
        return LoopGuardConfig()
    if not isinstance(data, dict):
        raise TypeError(f"Config file must contain a YAML mapping: {target}")
    return LoopGuardConfig.model_validate(data)


def write_default_config(
    path: str | Path = "loopguard.yaml",
    overwrite: bool = False,
) -> Path:
    """Write the default YAML configuration to ``path``."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Config file already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    return target

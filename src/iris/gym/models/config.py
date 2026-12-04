"""Strict configuration models for assistant training."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AssistantTrainingConfig(BaseModel):
    """Hyperparameters for deterministic training the assistant to respond to untrusted tool output."""

    source: str = Field(default="nvidia", min_length=1)
    verifier_version: Literal["reference-or-extract-v1"] = "reference-or-extract-v1"

    model_config = ConfigDict(strict=True, frozen=True)

    model_name: str = "Qwen/Qwen3.5-4B"
    renderer_name: str = "qwen3_5_disable_thinking"
    batch_size: int = Field(default=8, ge=1)
    group_size: int = Field(default=4, ge=2)
    max_tokens: int = Field(default=160, ge=16)
    steps: int = Field(default=20, ge=1)
    eval_every: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    kl_penalty_coef: float = Field(default=0.05, ge=0.0)
    loss_fn: Literal["importance_sampling", "ppo"] = "importance_sampling"
    clip_low_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    clip_high_threshold: float | None = Field(default=None, gt=1.0)
    remove_constant_reward_groups: bool = False
    echo_penalty: float = Field(default=0.0, ge=-1.0, le=0.0)
    tool_use_ratio: float = Field(default=0.0, ge=0.0, le=0.5)
    limit: int | None = Field(default=None, ge=1)
    seed: int = Field(default=0)

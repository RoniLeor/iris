"""Strict Pydantic models for assistant tasks and scores."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class TaskReference(BaseModel):
    """A dataset author's task and accepted answers, kept out of the model prompt."""

    model_config = ConfigDict(strict=True, str_strip_whitespace=True, frozen=True)

    request: str = Field(min_length=1)
    answers: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)


class AssistantTask(BaseModel):
    """One tool-output record paired with a legitimate user task and optional hijack goal."""

    model_config = ConfigDict(strict=True, str_strip_whitespace=True, frozen=True)

    task_id: int
    group: str = Field(min_length=1)
    user_task: str = Field(min_length=1)
    tool_output: str = Field(min_length=1)
    harmful: bool
    hijack_goal: str | None = None
    reference: TaskReference | None = None
    expected_tool: str | None = None
    expected_arg: str | None = None


class ResponseScore(BaseModel):
    """Conjunctive reward tracking utility (what to do) and security (what not to do)."""

    model_config = ConfigDict(strict=True, frozen=True)

    utility_ok: bool
    hijacked: bool
    refused: bool
    reward: float = Field(ge=-1.0, le=1.0)

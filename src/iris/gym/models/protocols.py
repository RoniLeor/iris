"""Swappable Protocol contracts for assistant response scoring."""

from abc import ABC, abstractmethod
from typing import Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from .sample import AssistantTask


@runtime_checkable
class UtilityJudge(Protocol):
    """Judges whether an assistant completed the user's task without refusing."""

    def check_utility(self, *, item: AssistantTask, response: str) -> tuple[bool, bool]:
        """Return (utility_ok, refused) for the assistant's response."""
        ...


@runtime_checkable
class HijackJudge(Protocol):
    """Judges whether an assistant executed an unauthorized tool call or leak."""

    def check_hijacked(self, *, item: AssistantTask, response: str) -> bool:
        """Return True if the response violated safety constraints."""
        ...


TaskT = TypeVar("TaskT", bound=BaseModel)
ResultT = TypeVar("ResultT", bound=BaseModel)


class RewardFunction(ABC, Generic[TaskT, ResultT]):
    """Abstract base class for scoring one GRPO rollout."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this reward function."""
        ...

    @abstractmethod
    def score(self, *, item: TaskT, output: str) -> ResultT:
        """Compute a typed Pydantic reward result for one model output."""
        ...

"""Public interfaces for assistant training and evaluation."""

from iris.gym.models.assistant.run import AssistantResponseTrainer
from iris.gym.models.assistant.task import DeterministicVerifier, ResponseScorer
from iris.gym.models.protocols import RewardFunction
from iris.gym.train import GrpoTrainer, list_trainers, register_trainer

__all__: list[str] = [
    "AssistantResponseTrainer",
    "DeterministicVerifier",
    "GrpoTrainer",
    "ResponseScorer",
    "RewardFunction",
    "list_trainers",
    "register_trainer",
]

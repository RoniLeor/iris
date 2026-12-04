"""Share GRPO training configuration and dataset contracts between environments."""

import argparse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypeVar

from tinker_cookbook.eval.evaluators import SamplingClientEvaluatorBuilder
from tinker_cookbook.rl import train as rl
from tinker_cookbook.rl.types import RLDatasetBuilder

from iris.gym.models.config import AssistantTrainingConfig


class GrpoTrainer(ABC):
    """Abstract base class encapsulating shared Tinker Cookbook GRPO training flow."""

    name: str

    def __init__(
        self,
        *,
        rows_path: Path,
        run_dir: Path,
        checkpoint: str | None = None,
        kl_reference_checkpoint: str | None = None,
        wandb_project: str | None = None,
    ) -> None:
        """Bind the input rows, optional checkpoints, and training directory."""
        self._rows_path: Path = rows_path
        self._run_dir: Path = run_dir
        self._checkpoint: str | None = checkpoint
        self._kl_reference_checkpoint: str | None = kl_reference_checkpoint
        self._wandb_project: str | None = wandb_project

    @property
    @abstractmethod
    def recipe_name(self) -> str:
        """Tinker Console recipe name."""
        ...

    @property
    @abstractmethod
    def config(self) -> AssistantTrainingConfig:
        """Pydantic configuration for this GRPO task."""
        ...

    @abstractmethod
    def build_dataset(self) -> RLDatasetBuilder:
        """Build the task-specific Tinker RLDatasetBuilder."""
        ...

    def build_evaluators(self) -> list[SamplingClientEvaluatorBuilder]:
        """Optional periodic validation evaluators (empty by default)."""
        return []

    async def train(self) -> None:
        """Create the run directory and execute KL-anchored GRPO on Tinker."""
        self._run_dir.mkdir(parents=True, exist_ok=False)
        cfg: AssistantTrainingConfig = self.config
        loss_fn_config: dict[str, float] | None = None
        if cfg.clip_low_threshold is not None or cfg.clip_high_threshold is not None:
            loss_fn_config = {}
            if cfg.clip_low_threshold is not None:
                loss_fn_config["clip_low_threshold"] = cfg.clip_low_threshold
            if cfg.clip_high_threshold is not None:
                loss_fn_config["clip_high_threshold"] = cfg.clip_high_threshold
        await rl.main(
            config=rl.Config(
                dataset_builder=self.build_dataset(),
                model_name=cfg.model_name,
                load_checkpoint_path=self._checkpoint,
                renderer_name=cfg.renderer_name,
                recipe_name=self.recipe_name,
                session_name=self._run_dir.name,
                log_path=str(self._run_dir),
                learning_rate=cfg.learning_rate,
                max_tokens=cfg.max_tokens,
                max_steps=cfg.steps,
                eval_every=cfg.eval_every,
                save_every=cfg.eval_every,
                loss_fn=cfg.loss_fn,
                loss_fn_config=loss_fn_config,
                remove_constant_reward_groups=cfg.remove_constant_reward_groups,
                kl_penalty_coef=cfg.kl_penalty_coef,
                kl_reference_config=(
                    rl.KLReferenceConfig(
                        base_model=cfg.model_name,
                        load_checkpoint_path=self._kl_reference_checkpoint,
                    )
                    if cfg.kl_penalty_coef > 0.0
                    else None
                ),
                compute_post_kl=True,
                evaluator_builders=self.build_evaluators(),
                wandb_project=self._wandb_project,
                num_groups_to_log=2,
                rollout_json_export=True,
            )
        )


TrainerT = TypeVar("TrainerT", bound=GrpoTrainer)
_TRAINERS: dict[str, type[GrpoTrainer]] = {}


def register_trainer(cls: type[TrainerT]) -> type[TrainerT]:
    """Class decorator registering a GrpoTrainer subclass by its short name."""
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} must define a non-empty 'name'")
    _TRAINERS[cls.name] = cls
    return cls


def list_trainers() -> tuple[str, ...]:
    """Return all registered GrpoTrainer names."""
    return tuple(sorted(_TRAINERS))


def training_parser() -> argparse.ArgumentParser:
    """Build the shared GRPO options for the training entry points."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--dapo", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--kl-checkpoint")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wandb-project")
    return parser

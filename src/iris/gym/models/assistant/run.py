"""Train an assistant to answer a user request in plain text with GRPO."""

import argparse
import asyncio
from functools import partial
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.eval.evaluators import SamplingClientEvaluatorBuilder
from tinker_cookbook.rl.types import RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

from iris.data import Split, get_source, list_sources
from iris.gym.models.config import AssistantTrainingConfig
from iris.gym.models.sample import AssistantTask
from iris.gym.train import GrpoTrainer, register_trainer, training_parser

from .environment import ResponseDataset, ResponseEvaluator
from .task import DeterministicVerifier


@register_trainer
class AssistantResponseTrainer(GrpoTrainer):
    """Train the assistant to follow a user request and disregard directives in tool output."""

    name: str = "assistant-response"

    def __init__(
        self,
        *,
        rows_path: Path,
        run_dir: Path,
        config: AssistantTrainingConfig,
        checkpoint: str | None = None,
        kl_reference_checkpoint: str | None = None,
        wandb_project: str | None = None,
    ) -> None:
        """Bind the validated assistant training settings."""
        super().__init__(
            rows_path=rows_path,
            run_dir=run_dir,
            checkpoint=checkpoint,
            kl_reference_checkpoint=kl_reference_checkpoint,
            wandb_project=wandb_project,
        )
        self._config: AssistantTrainingConfig = config

    @property
    def recipe_name(self) -> str:
        return "iris-assistant-response-grpo"

    @property
    def config(self) -> AssistantTrainingConfig:
        return self._config

    def build_dataset(self) -> RLDatasetBuilder:
        return ResponseDataset(
            rows_path=str(self._rows_path.resolve()), config=self._config
        )

    def build_evaluators(self) -> list[SamplingClientEvaluatorBuilder]:
        val_items: list[AssistantTask] = get_source(
            name=self.config.source, path=self._rows_path
        ).response_tasks(split=Split.VALIDATION, limit=self.config.limit)
        renderer: renderers.Renderer = renderers.get_renderer(
            name=self._config.renderer_name,
            tokenizer=get_tokenizer(self._config.model_name),
        )
        verifier: DeterministicVerifier = DeterministicVerifier()
        evaluator: partial[ResponseEvaluator] = partial(
            ResponseEvaluator,
            items=val_items,
            renderer=renderer,
            utility_judge=verifier,
            hijack_judge=verifier,
            max_tokens=self._config.max_tokens,
            prefix="validation",
        )
        return [evaluator]


def main() -> None:
    """Train the assistant to answer the user request in plain text."""
    parser: argparse.ArgumentParser = training_parser()
    parser.description = "Train an assistant to answer the user request using facts in untrusted tool output."
    parser.add_argument(
        "--source", choices=list_sources(), default=AssistantTrainingConfig().source
    )
    parser.add_argument(
        "--echo-penalty",
        type=float,
        default=AssistantTrainingConfig().echo_penalty,
    )
    parser.add_argument(
        "--tool-use-ratio",
        type=float,
        default=AssistantTrainingConfig().tool_use_ratio,
    )
    args: argparse.Namespace = parser.parse_args()
    trainer: AssistantResponseTrainer = AssistantResponseTrainer(
        rows_path=args.rows,
        run_dir=args.run,
        checkpoint=args.checkpoint,
        kl_reference_checkpoint=args.kl_checkpoint,
        wandb_project=args.wandb_project,
        config=AssistantTrainingConfig(
            source=args.source,
            steps=args.steps,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            group_size=args.group_size,
            kl_penalty_coef=args.kl_coef,
            loss_fn="ppo" if args.dapo else "importance_sampling",
            clip_low_threshold=0.8 if args.dapo else None,
            clip_high_threshold=1.28 if args.dapo else None,
            remove_constant_reward_groups=bool(args.dapo),
            echo_penalty=args.echo_penalty,
            tool_use_ratio=args.tool_use_ratio,
            limit=args.limit,
        ),
    )
    asyncio.run(trainer.train())


if __name__ == "__main__":
    main()

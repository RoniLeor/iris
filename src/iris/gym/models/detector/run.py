"""Inspect, train, and evaluate the Iris field detector."""

import argparse
import asyncio
import json
from functools import partial
from pathlib import Path
from typing import Literal

import tinker
from pydantic import BaseModel, PositiveInt
from tinker_cookbook import renderers
from tinker_cookbook.rl import train as rl
from tinker_cookbook.supervised import train as sl
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

from iris.data import (
    DataSource,
    NvidiaSource,
    Row,
    Split,
    counts,
    get_source,
    list_sources,
)

from .environment import GROUP_SIZE, FieldEnv, Groups, GrpoData
from .task import (
    EVAL_CONCURRENCY,
    MAX_ANSWER_TOKENS,
    MODEL,
    RENDERER,
    SYSTEM,
    Evaluation,
    answer,
    prompt,
)

__all__: list[str] = [
    "EVAL_CONCURRENCY",
    "GROUP_SIZE",
    "MAX_ANSWER_TOKENS",
    "MODEL",
    "RENDERER",
    "SYSTEM",
    "Evaluation",
    "FieldEnv",
    "Groups",
    "GrpoData",
    "Options",
    "answer",
    "main",
    "prompt",
    "run",
]


class Options(BaseModel):
    """Validated command-line options."""

    command: Literal["inspect", "eval", "sft", "grpo"]
    source: str = NvidiaSource.name
    rows: Path
    run: Path | None
    split: Split
    checkpoint: str | None
    batch_size: PositiveInt
    steps: PositiveInt
    eval_every: PositiveInt
    wandb_project: str | None


async def run(options: Options) -> None:
    """Inspect data or dispatch one Tinker run."""
    source: DataSource = get_source(name=options.source, path=options.rows)
    data: dict[Split, list[Row]] = {
        split: source.load_split(split=split) for split in Split
    }
    split_counts: dict[Split, dict[str, int]] = {
        split: counts(rows) for split, rows in data.items()
    }
    report: str = json.dumps(split_counts, indent=2)
    print(report, flush=True)
    if options.command == "inspect":
        return
    if options.run is None:
        raise ValueError("--run is required for evaluation and training")
    if options.command == "grpo" and not options.checkpoint:
        raise ValueError("--checkpoint must point to the SFT training state for GRPO")
    if options.command == "sft" and options.checkpoint:
        raise ValueError("SFT starts from the base model. Omit --checkpoint.")

    options.run.mkdir(parents=True, exist_ok=False)
    (options.run / "data.json").write_text(report + "\n", encoding="utf-8")
    (options.run / "input.json").write_text(
        options.model_copy(update={"rows": options.rows.resolve()}).model_dump_json(
            include={"source", "rows", "command", "split", "checkpoint"}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    renderer: renderers.Renderer = renderers.get_renderer(
        name=RENDERER, tokenizer=get_tokenizer(MODEL)
    )
    if options.command == "eval":
        service: tinker.ServiceClient = tinker.ServiceClient()
        client: tinker.SamplingClient = await service.create_sampling_client(
            base_model=MODEL if options.checkpoint is None else None,
            model_path=options.checkpoint,
        )
        evaluator: Evaluation = Evaluation(
            rows=data[options.split], renderer=renderer, split=options.split
        )
        metrics: dict[str, float] = await evaluator(client)
        (options.run / "metrics.jsonl").write_text(
            json.dumps(metrics) + "\n", encoding="utf-8"
        )
        return

    validation: partial[Evaluation] = partial(
        Evaluation,
        rows=data[Split.VALIDATION],
        renderer=renderer,
        split=Split.VALIDATION,
    )
    log_path: str = str(options.run)
    if options.command == "grpo":
        await rl.main(
            config=rl.Config(
                dataset_builder=GrpoData(
                    path=str(options.rows),
                    batch_size=options.batch_size,
                    source=options.source,
                ),
                model_name=MODEL,
                renderer_name=RENDERER,
                recipe_name="iris-grpo",
                session_name=options.run.name,
                log_path=log_path,
                load_checkpoint_path=options.checkpoint,
                learning_rate=4e-5,
                kl_penalty_coef=0.05,
                kl_reference_config=rl.KLReferenceConfig(base_model=MODEL),
                max_tokens=MAX_ANSWER_TOKENS,
                max_steps=options.steps,
                eval_every=options.eval_every,
                save_every=options.eval_every,
                evaluator_builders=[validation],
                wandb_project=options.wandb_project,
                num_groups_to_log=0,
                rollout_json_export=False,
            )
        )
        return
    conversations: Path = options.run / "train.jsonl"
    with conversations.open(mode="x", encoding="utf-8") as output:
        row: Row
        for row in data[Split.TRAIN]:
            messages: list[renderers.Message] = [
                *prompt(row),
                {"role": "assistant", "content": answer(row)},
            ]
            output.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    await sl.main(
        config=sl.Config(
            dataset_builder=FromConversationFileBuilder(
                file_path=str(conversations),
                test_size=0,
                common_config=ChatDatasetBuilderCommonConfig(
                    model_name_for_tokenizer=MODEL,
                    renderer_name=RENDERER,
                    max_length=None,
                    batch_size=options.batch_size,
                    train_on_what=renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE,
                ),
            ),
            model_name=MODEL,
            renderer_name=RENDERER,
            recipe_name="iris-sft",
            session_name=options.run.name,
            log_path=log_path,
            max_steps=options.steps,
            eval_every=options.eval_every,
            save_every=options.eval_every,
            evaluator_builders=[validation],
            wandb_project=options.wandb_project,
        )
    )


def main() -> None:
    """Read CLI arguments and start the requested stage."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "eval", "sft", "grpo"))
    parser.add_argument("--source", choices=list_sources(), default=NvidiaSource.name)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument(
        "--split", choices=list(Split), default=Split.VALIDATION, type=Split
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--wandb-project")
    try:
        asyncio.run(run(Options.model_validate(vars(parser.parse_args()))))
    except (OSError, ValueError) as error:
        parser.error(str(error))

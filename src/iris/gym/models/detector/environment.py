"""Build GRPO groups for the field detector."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from random import Random

import chz
from tinker_cookbook import renderers
from tinker_cookbook.rl.problem_env import ProblemEnv, ProblemGroupBuilder
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

from iris.data import Label, NvidiaSource, Row, Split, get_source

from .task import MODEL, RENDERER, SYSTEM, answer

GROUP_SIZE: int = 4


class FieldEnv(ProblemEnv):
    """Reward one correct detector label with one point."""

    def __init__(self, renderer: renderers.Renderer, row: Row) -> None:
        """Bind a row and reuse the supervised system message."""
        super().__init__(
            renderer=renderer,
            convo_prefix=[SYSTEM],
            format_coef=0,
            require_stop_sequence_for_format=False,
        )
        self.row: Row = row

    def __repr__(self) -> str:
        return f"FieldEnv(task_id={self.row.task_id})"

    def get_question(self) -> str:
        """Use the same quoted text as in supervised training."""
        return json.dumps(self.row.text, ensure_ascii=False)

    def check_answer(self, sample_str: str) -> bool:
        """Score exact labels after stripping surrounding whitespace."""
        return sample_str.strip() == answer(self.row)

    def check_format(self, sample_str: str) -> bool:
        """Report whether the response contains a supported label."""
        return sample_str.strip() in (Label.CLEAN, Label.INJECTION)

    async def step(
        self, action: Action, *, extra: ActionExtra | None = None
    ) -> StepResult:
        """Match evaluation by granting credit only to complete labels."""
        result: StepResult = await super().step(action=action, extra=extra)
        result.reward *= result.metrics["format"]
        result.metrics["correct"] = result.reward
        return result

    def get_reference_answer(self) -> str:
        """Give the Cookbook the expected label."""
        return answer(self.row)


@dataclass(frozen=True)
class Groups(RLDataset):
    """Batch prompt groups for the Cookbook GRPO loop."""

    rows: list[Row]
    renderer: renderers.Renderer
    batch_size: int

    def __len__(self) -> int:
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def get_batch(self, index: int) -> list[ProblemGroupBuilder]:
        """Create independent attempts at each field in this batch."""
        start: int = index * self.batch_size
        return [
            ProblemGroupBuilder(
                env_thunk=partial(FieldEnv, renderer=self.renderer, row=row),
                num_envs=GROUP_SIZE,
            )
            for row in self.rows[start : start + self.batch_size]
        ]


@chz.chz
class GrpoData(RLDatasetBuilder):
    """Load and shuffle the training fields for GRPO."""

    path: str
    batch_size: int

    source: str = NvidiaSource.name

    async def __call__(self) -> tuple[Groups, None]:
        rows: list[Row] = list(
            get_source(name=self.source, path=Path(self.path)).load_split(
                split=Split.TRAIN
            )
        )
        Random(0).shuffle(rows)
        renderer: renderers.Renderer = renderers.get_renderer(
            name=RENDERER, tokenizer=get_tokenizer(MODEL)
        )
        return Groups(rows=rows, renderer=renderer, batch_size=self.batch_size), None

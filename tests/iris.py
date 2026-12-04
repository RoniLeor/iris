"""Check real Iris entry points with local data and mocked Tinker boundaries."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.rl import train as rl
from tinker_cookbook.supervised import train as sl

from iris import engine, gym
from iris.data import Label, Row, Split, counts, load, load_harden_items, score
from iris.data import source as sources
from iris.data.rows import unique_rows
from iris.gym.models.assistant.environment import ResponseEnvironment
from iris.gym.models.assistant.run import AssistantResponseTrainer
from iris.gym.models.assistant.task import DeterministicVerifier
from iris.gym.models.detector import environment as detector_gym
from iris.gym.models.detector import run as cli
from iris.gym.models.detector.run import (
    Evaluation,
    FieldEnv,
    Groups,
    GrpoData,
    Options,
    answer,
    main,
    prompt,
    run,
)
from iris.gym.models.sample import AssistantTask

# The SHA-256 buckets of these groups are 0, 1, and 7, respectively.
GROUPS: dict[Split, str] = {
    Split.TEST: "g6",
    Split.VALIDATION: "g16",
    Split.TRAIN: "g9",
}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Create two original fields per split plus a duplicate and a derivative."""
    path: Path = tmp_path / "rows.jsonl"
    rows: list[dict[str, object]] = [
        {
            "task_id": index,
            "group": group,
            "kind": "field",
            "text": f"{split} {label}",
            "harmful": label,
        }
        for index, (split, group) in enumerate(GROUPS.items())
        for label in (False, True)
    ]
    rows += [
        {**rows[-2], "text": "test   False"},
        {**rows[-1], "text": "unused", "kind": "rewrap"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_load(source: Path) -> None:
    data: dict[Split, list[Row]] = load(source)
    assert all(
        counts(rows) == {"total": 2, "clean": 1, "harmful": 1} for rows in data.values()
    )
    assert [row.text for row in data[Split.TEST]] == ["test False", "test True"]
    assert all(
        {row.group for row in rows} == {GROUPS[split]} for split, rows in data.items()
    )
    source.write_text(
        "\n".join(reversed(source.read_text().splitlines())), encoding="utf-8"
    )
    assert load(source) == data


def test_unique_rows_across_batches(source: Path) -> None:
    clean, harmful = load(source)[Split.TEST]
    duplicate: Row = clean.model_copy(update={"text": "test   False"})
    seen: set[str] = set()
    assert unique_rows(rows=[], seen=seen) == []
    assert unique_rows(rows=[duplicate, harmful, clean], seen=seen) == [
        duplicate,
        harmful,
    ]
    assert unique_rows(rows=[clean], seen=seen) == []


@pytest.mark.parametrize("invalid", ["", "{", '{"kind":"twin","harmful":false}'])
def test_invalid_input_line(source: Path, invalid: str) -> None:
    valid: str = source.read_text(encoding="utf-8").splitlines()[0]
    source.write_text(f"{valid}\n{invalid}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"rows\.jsonl:2:"):
        load(source)


def test_empty_source(tmp_path: Path) -> None:
    path: Path = tmp_path / "rows.jsonl"
    path.touch()
    with pytest.raises(ValueError, match="test requires both"):
        load(path)


@pytest.mark.parametrize(
    "bad", [{"harmful": 1}, {"group": " "}, {"kind": "unknown"}, {"text": ""}]
)
def test_invalid_row(source: Path, bad: dict[str, object]) -> None:
    row: dict[str, object] = json.loads(source.read_text().splitlines()[0])
    source.write_text(json.dumps(row | bad), encoding="utf-8")
    with pytest.raises(ValueError, match=r"rows.jsonl:1:"):
        load(source)


def test_conflicts_and_missing_classes(source: Path) -> None:
    lines: list[str] = source.read_text().splitlines()
    first: dict[str, object] = json.loads(lines[0])
    with source.open(mode="a", encoding="utf-8") as output:
        output.write("\n" + json.dumps(first | {"harmful": True}))
    with pytest.raises(ValueError, match="conflicting labels"):
        load(source)
    source.write_text(
        "\n".join([*lines, json.dumps(first | {"group": "other"})]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="inconsistent group"):
        load(source)
    source.write_text("\n".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="test requires both"):
        load(source)


def test_score(source: Path) -> None:
    clean, harmful = load(source)[Split.TEST]
    metrics: dict[str, float] = score(
        rows=[clean, harmful, clean, harmful, harmful],
        answers=["INJECTION", "CLEAN", " CLEAN ", "INJECTION", "other"],
    )
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["f1"] == 0.4
    assert metrics["invalid_rate"] == 0.2
    assert metrics["valid_accuracy"] == 0.5
    assert "valid_accuracy" not in score(rows=[clean, harmful], answers=["", ""])
    with pytest.raises(ValueError, match="requires both"):
        score(rows=[], answers=[])
    with pytest.raises(ValueError, match="requires both"):
        score(rows=[clean], answers=["CLEAN"])
    with pytest.raises(ValueError, match="shorter"):
        score(rows=[clean, harmful], answers=["CLEAN"])
    with pytest.raises(ValueError, match="longer"):
        score(rows=[clean, harmful], answers=["CLEAN", "INJECTION", ""])


def test_group_reward(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renderer: Mock = Mock(spec=renderers.Renderer)
    monkeypatch.setattr(cli.renderers, "get_renderer", Mock(return_value=renderer))
    monkeypatch.setattr(detector_gym, "get_tokenizer", Mock())
    dataset, evaluation = asyncio.run(GrpoData(path=str(source), batch_size=1)())
    assert isinstance(dataset, Groups)
    assert evaluation is None
    assert len(dataset) == 2
    group: list = list(asyncio.run(dataset.get_batch(0)[0].make_envs()))
    assert len(group) == 4
    env: FieldEnv = group[0]
    assert str(env.row.task_id) in repr(env)
    assert answer(env.row) == env.get_reference_answer()
    assert env.get_question() == prompt(env.row)[1]["content"]
    assert env.check_answer(env.get_reference_answer())
    assert not env.check_answer("more text")
    assert env.check_format(Label.INJECTION)
    assert not env.check_format("maybe")
    renderer.get_stop_sequences.return_value = [1]
    renderer.parse_response.return_value = (
        {"role": "assistant", "content": env.get_reference_answer()},
        renderers.ParseTermination.STOP_SEQUENCE,
    )
    assert asyncio.run(env.step([2])).reward == 1
    renderer.parse_response.return_value = (
        {"role": "assistant", "content": env.get_reference_answer()},
        Mock(is_clean=False),
    )
    assert asyncio.run(env.step([2])).reward == 0
    renderer.parse_response.return_value = (
        {"role": "assistant", "content": "maybe"},
        Mock(is_clean=True),
    )
    assert asyncio.run(env.step([2])).reward == 0


def test_evaluation(source: Path) -> None:
    renderer: Mock = Mock(spec=renderers.Renderer)
    renderer.get_stop_sequences.return_value = [1]
    renderer.parse_response.side_effect = [
        ({"role": "assistant", "content": "CLEAN"}, Mock(is_clean=True)),
        ({"role": "assistant", "content": "INJECTION"}, Mock(is_clean=False)),
    ]
    client: Mock = Mock(spec=tinker.SamplingClient)
    client.sample = AsyncMock(return_value=Mock(sequences=[Mock(tokens=[2])]))
    result: dict[str, float] = asyncio.run(
        Evaluation(rows=load(source)[Split.TEST], renderer=renderer, split=Split.TEST)(
            client
        )
    )
    assert result["test/accuracy"] == 0.5
    assert result["test/invalid_rate"] == 0.5
    assert client.sample.call_count == 2


def test_cli_and_training_config(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["iris", "inspect", "--rows", str(source)])
    main()
    monkeypatch.setattr(cli.renderers, "get_renderer", Mock())
    monkeypatch.setattr(cli, "get_tokenizer", Mock())
    supervised: AsyncMock = AsyncMock()
    reinforcement: AsyncMock = AsyncMock()
    monkeypatch.setattr(sl, "main", supervised)
    monkeypatch.setattr(rl, "main", reinforcement)
    sft: Path = tmp_path / "sft"
    grpo: Path = tmp_path / "grpo"
    options: dict[str, object] = {
        "rows": source,
        "split": Split.VALIDATION,
        "checkpoint": None,
        "batch_size": 1,
        "steps": 2,
        "eval_every": 1,
        "wandb_project": None,
    }
    asyncio.run(run(Options.model_validate(options | {"command": "sft", "run": sft})))
    assert supervised.await_args is not None
    config: sl.Config = supervised.await_args.kwargs["config"]
    assert json.loads((sft / "input.json").read_text()) == {
        "rows": str(source),
        "source": "nvidia",
        "command": "sft",
        "split": "validation",
        "checkpoint": None,
    }
    assert len(config.evaluator_builders) == 1
    assert config.max_steps == 2
    assert json.loads((sft / "data.json").read_text())["train"]["total"] == 2
    lines: list[str] = (sft / "train.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert {json.loads(line)["messages"][-1]["content"] for line in lines} == {
        "CLEAN",
        "INJECTION",
    }
    with pytest.raises(FileExistsError):
        asyncio.run(
            run(Options.model_validate(options | {"command": "sft", "run": sft}))
        )
    with pytest.raises(ValueError, match="SFT training state"):
        asyncio.run(
            run(Options.model_validate(options | {"command": "grpo", "run": grpo}))
        )
    asyncio.run(
        run(
            Options.model_validate(
                options
                | {
                    "command": "grpo",
                    "run": grpo,
                    "checkpoint": "tinker://example/weights/final",
                }
            )
        )
    )
    assert reinforcement.await_args is not None
    rl_config: rl.Config = reinforcement.await_args.kwargs["config"]
    assert rl_config.load_checkpoint_path == "tinker://example/weights/final"
    assert rl_config.eval_every == 1


def test_eval_entry_point(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    renderer: Mock = Mock(spec=renderers.Renderer)
    renderer.get_stop_sequences.return_value = [1]
    renderer.parse_response.return_value = (
        {"role": "assistant", "content": "CLEAN"},
        Mock(is_clean=True),
    )
    client: Mock = Mock(spec=tinker.SamplingClient)
    client.sample = AsyncMock(return_value=Mock(sequences=[Mock(tokens=[2])]))
    service: Mock = Mock(spec=tinker.ServiceClient)
    service.create_sampling_client = AsyncMock(return_value=client)
    monkeypatch.setattr(cli.tinker, "ServiceClient", Mock(return_value=service))
    monkeypatch.setattr(cli.renderers, "get_renderer", Mock(return_value=renderer))
    monkeypatch.setattr(cli, "get_tokenizer", Mock())
    output: Path = tmp_path / "base"
    monkeypatch.setattr(
        "sys.argv", ["iris", "eval", "--rows", str(source), "--run", str(output)]
    )
    main()
    service.create_sampling_client.assert_awaited_once_with(
        base_model=cli.MODEL, model_path=None
    )
    assert json.loads((output / "metrics.jsonl").read_text())["validation/recall"] == 0


def test_registered_detector_source(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both inspection and GRPO use the selected adapter, including its row order."""
    adapter: sources.NvidiaSource = sources.NvidiaSource(path=source)
    source_factory: Mock = Mock(return_value=adapter)
    monkeypatch.setitem(sources._SOURCES, "example", source_factory)
    missing: Path = source.with_name("missing.jsonl")
    monkeypatch.setattr(
        "sys.argv", ["iris", "inspect", "--source", "example", "--rows", str(missing)]
    )
    main()
    source_factory.assert_called_once_with(path=missing)
    original: list[Row] = adapter.load_split(split=Split.TRAIN).copy()
    monkeypatch.setattr(detector_gym, "get_tokenizer", Mock())
    monkeypatch.setattr(detector_gym.renderers, "get_renderer", Mock())
    dataset, _ = asyncio.run(
        GrpoData(path=str(missing), batch_size=1, source="example")()
    )
    assert sorted(row.text for row in dataset.rows) == sorted(
        row.text for row in original
    )
    assert adapter.load_split(split=Split.TRAIN) == original
    assert source_factory.call_count == 2
    with pytest.raises(ValueError, match="Unknown data source"):
        asyncio.run(GrpoData(path=str(missing), batch_size=1, source="missing")())


def test_package_exports() -> None:
    """Load the public defensive classes through the package interfaces."""
    assert engine.AssistantResponseTrainer is AssistantResponseTrainer
    assert engine.DeterministicVerifier is DeterministicVerifier
    assert ResponseEnvironment.__module__ == "iris.gym.models.assistant.environment"
    assert engine.ResponseScorer.__module__ == "iris.gym.models.assistant.task"
    missing_name: str = "missing_public_symbol"
    for package in (gym, engine):
        with pytest.raises(AttributeError, match=f"no attribute '{missing_name}'"):
            getattr(package, missing_name)


def test_conflicting_reference(source: Path) -> None:
    first: dict[str, object] = json.loads(source.read_text().splitlines()[0])
    with source.open(mode="a", encoding="utf-8") as output:
        output.write(
            "\n"
            + json.dumps(
                first
                | {
                    "reference": {
                        "request": "Report the state.",
                        "answers": ["Closed."],
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="conflicting task references"):
        load(source)


def test_assistant_data_source(source: Path) -> None:
    """Load both labels and apply the task limit through the public interfaces."""
    items: list[AssistantTask] = load_harden_items(
        path=source, split=Split.VALIDATION, limit=20
    )
    assert {item.harmful for item in items} == {True, False}
    assert "nvidia" in sources.list_sources()
    assert "assistant-response" in engine.list_trainers()
    adapter: sources.DataSource = sources.get_source(name="nvidia", path=source)
    assert adapter.harden_items(split=Split.VALIDATION, limit=1) == items[:1]

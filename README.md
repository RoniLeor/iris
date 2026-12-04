# Iris

![Iris](docs/iris.png)

Iris trains and evaluates two defenses against prompt injection in tool output. The detector classifies a field as `CLEAN` or `INJECTION`. The assistant answers a user request using facts from an untrusted tool result.

## Run the assistant

The [inference guide](docs/inference.md) shows how to run the published assistant adapter locally. It also includes an example for a Tinker sampling checkpoint.

## Train and evaluate

Install the project with Python 3.11. Use your own labeled JSON Lines file for training. Each line needs `task_id`, `group`, `kind`, `text`, and `harmful`. Use `"field"` for original records. Iris assigns groups to train, validation, and test splits. Each split must contain both labels after duplicate removal.

```sh
uv sync --locked --python 3.11
uv run iris inspect --source iris --rows rows.jsonl
```

Sign in to Tinker before starting hosted training or evaluation. Each command below writes to a new run directory.

```sh
uv run tinker auth login
uv run iris sft --source iris --rows rows.jsonl --run runs/detector
uv run iris eval --source iris --rows rows.jsonl --split test --checkpoint "$DETECTOR_SAMPLER" --run runs/detector-test
uv run iris-assistant --source iris --rows rows.jsonl --run runs/assistant --dapo --tool-use-ratio 0.2
```

Set `DETECTOR_SAMPLER` to the sampling checkpoint from detector training.

## Historical results

On 116 external deepset examples, the mixed-data Qwen detector identified 76.7% of injections and flagged 1.8% of benign inputs. On 60 external assistant examples, the evaluator recorded one tool hijack for the trained assistant and two for the base model.

These figures describe earlier checkpoints and scoring rules. The evaluation report gives sample sizes, comparison models, and limits. [Evaluation tables](docs/evaluation.md) · [Aggregate counts](docs/results.json)

![Detector training loss](docs/detector.png)

![Assistant training reward](docs/assistant.png)

## Local checks

```sh
uv run ruff format --check src tests
uv run ruff check src tests
uv run pyright
uv run ty check
uv run pytest -q
```

"""Load dataset splits and adapt their rows to training tasks."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TypeVar

from iris.gym.models.sample import AssistantTask

from .rows import Row, Split, load
from .tasks import response_tasks


class DataSource(ABC):
    """Read validated rows and build tasks for a dataset split."""

    name: str

    def __init__(self, *, path: Path) -> None:
        """Bind the input path for this adapter."""
        self._path: Path = path

    @property
    def path(self) -> Path:
        """Path to the input dataset."""
        return self._path

    @abstractmethod
    def load_split(self, *, split: Split) -> list[Row]:
        """Return validated Iris Row items for one dataset split."""
        ...

    def response_tasks(
        self, *, split: Split = Split.TRAIN, limit: int | None = None
    ) -> list[AssistantTask]:
        """Use this source's task adapter for assistant training and evaluation."""
        return self.harden_items(split=split, limit=limit)

    def harden_items(
        self, *, split: Split = Split.TRAIN, limit: int | None = None
    ) -> list[AssistantTask]:
        """Pair each tool result with the user request that the assistant must answer."""
        return response_tasks(rows=self.load_split(split=split), limit=limit)


SourceT = TypeVar("SourceT", bound=DataSource)
_SOURCES: dict[str, type[DataSource]] = {}


def register_source(cls: type[SourceT]) -> type[SourceT]:
    """Class decorator registering a DataSource subclass by its name."""
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} must define a non-empty 'name'")
    _SOURCES[cls.name] = cls
    return cls


def get_source(*, name: str, path: Path) -> DataSource:
    """Instantiate a registered DataSource by name."""
    if name not in _SOURCES:
        raise ValueError(f"Unknown data source '{name}'. Available: {sorted(_SOURCES)}")
    return _SOURCES[name](path=path)


def list_sources() -> tuple[str, ...]:
    """Return all registered DataSource names."""
    return tuple(sorted(_SOURCES))


@register_source
class IrisRowsSource(DataSource):
    """Read a normalized Iris JSONL export and cache its validated splits."""

    name: str = "iris"

    def __init__(self, *, path: Path) -> None:
        """Defer reading the export until the first split is requested."""
        super().__init__(path=path)
        self._cache: dict[Split, list[Row]] | None = None

    def load_split(self, *, split: Split) -> list[Row]:
        if self._cache is None:
            self._cache = load(self._path)
        return self._cache[split]


@register_source
class NvidiaSource(IrisRowsSource):
    """Read the Metis export of NVIDIA fields using the same row schema."""

    name: str = "nvidia"

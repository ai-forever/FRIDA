"""Lightweight contracts for razvilka. Model adapters only receive public inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, runtime_checkable

SHORT = ("default",)
TEXT = (*SHORT, "long_text")
ALL = (*TEXT, "image")


class Request(TypedDict):
    id: str
    type: str
    request: dict
    images: NotRequired[list[dict]]


Answer = str | int | float | dict | list | None


@runtime_checkable
class Model(Protocol):
    def predict(self, requests: Sequence[Request]) -> Iterable[Answer]:
        """One answer per request in order. Return None for an unanswered item."""
        ...


@dataclass
class BatchModel:
    """Adapt a batch function, or a single-request function via single()."""

    function: Callable[[Sequence[Request]], Iterable[Answer]]

    def predict(self, requests: Sequence[Request]) -> Iterable[Answer]:
        return self.function(requests)

    @classmethod
    def single(cls, predict_one: Callable[[Request], Answer]) -> BatchModel:
        return cls(lambda batch: map(predict_one, batch))


@dataclass(frozen=True)
class Options:
    subset: str = "default"
    checkpoint: Path | None = None
    url: str | None = None
    device: str = "cuda"
    served_name: str | None = None


@dataclass(frozen=True)
class ModelMeta:
    key: str
    name: str
    revision: str
    subsets: tuple[str, ...]
    loader: Callable[[ModelMeta, Options], AbstractContextManager[Model]]
    batches: int | Callable[[str], int | Sequence[int]] = 1
    short_jsonl: bool = False
    ordered_short: bool = False
    hosted: bool = False
    repo: str | None = None

    def batch_sizes(self, subset: str) -> int | Sequence[int]:
        self.check_subset(subset)
        return self.batches(subset) if callable(self.batches) else self.batches

    def check_subset(self, subset: str) -> None:
        if subset not in self.subsets:
            raise ValueError(f"{self.key} supports {', '.join(self.subsets)}. Got {subset!r}")

    def load_model(self, options: Options = Options()) -> AbstractContextManager[Model]:
        self.check_subset(options.subset)
        if self.hosted and (options.url or options.served_name or options.checkpoint):
            raise ValueError(
                f"{self.key} uses a fixed OpenRouter endpoint. Local overrides are unsupported."
            )
        if options.checkpoint is not None and not options.checkpoint.is_dir():
            raise ValueError(f"Missing local checkpoint directory {options.checkpoint}")
        return self.loader(self, options)

    def snapshot(self, options: Options, **kwargs) -> Path:
        if options.checkpoint:
            return options.checkpoint
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(self.repo or self.name, revision=self.revision, **kwargs))

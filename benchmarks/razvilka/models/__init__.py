"""Discover razvilka models without importing their inference dependencies."""

from . import (
    chat,
    frida_v1,
    http,
    jina,
    knowline,
    nemotron,
    peers,
    pplx,
    ru_decision,
    t_decision,
)
from .base import ALL, SHORT, TEXT, BatchModel, Model, ModelMeta, Options, Request

__all__ = [
    "ALL",
    "SHORT",
    "TEXT",
    "BatchModel",
    "Model",
    "ModelMeta",
    "Options",
    "Request",
    "MODEL_REGISTRY",
    "get_model_meta",
    "get_model",
]

MODEL_REGISTRY: dict[str, ModelMeta] = {}
for family in (chat, frida_v1, http, jina, knowline, nemotron, peers, pplx, ru_decision, t_decision):
    for meta in family.MODELS:
        if meta.key in MODEL_REGISTRY:
            raise ValueError(f"Duplicate model key {meta.key}")
        MODEL_REGISTRY[meta.key] = meta

_ALIASES = {"jina": "jina_decision_v1", "nemotron": "nemotron_35_decision_8b", "pplx": "pplx_decider_v13"}


def get_model_meta(key: str) -> ModelMeta:
    try:
        return MODEL_REGISTRY[_ALIASES.get(key, key)]
    except KeyError:
        raise ValueError(f"Unknown model {key!r}. Use --list to see available models.") from None


def get_model(key: str, **kwargs):
    """Use as 'with get_model(key, subset=...) as model: ...'."""
    return get_model_meta(key).load_model(Options(**kwargs))

"""Pinned Nemotron 3.5 Decision 8B Transformers adapter."""

from contextlib import contextmanager

import razvilka_eval as rz

from .base import TEXT, BatchModel, ModelMeta
from .decision import payload, validate


@contextmanager
def load(meta, options):
    import torch
    from transformers import AutoModelForDecision, AutoTokenizer

    path = meta.snapshot(options)
    tokenizer = AutoTokenizer.from_pretrained(path)

    engine = (
        AutoModelForDecision.from_pretrained(
            path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )

    def predict(items):
        for item in items:
            key, _ = rz.question(item)
            yield engine.predict_decisions(payload(item), tokenizer=tokenizer)[key]

    def checked(items):
        with torch.inference_mode():
            return [validate(item, answer) for item, answer in zip(items, predict(items), strict=True)]

    yield BatchModel(checked)


MODELS = [
    ModelMeta(
        "nemotron_35_decision_8b",
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "cb83b363e8cbef0b2345a5f656eee0c5fc820146",
        TEXT,
        load,
        32,
    )
]

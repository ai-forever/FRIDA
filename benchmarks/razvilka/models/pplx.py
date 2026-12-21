"""Perplexity's reference runtime, including the recorded batch boundaries."""

import io
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import razvilka_eval as rz

from .base import ALL, BatchModel, ModelMeta


def batch_sizes(subset):
    if subset == "image":
        return 1
    plan = Path(__file__).with_name("pplx_batches.json")
    return json.loads(plan.read_text())[subset]


def payload(item):
    key, q = rz.question(item)
    if q["type"] == "ranking":
        q = dict(q, type="choice")
    if q["type"] == "noul" and q.get("criteria") == {}:
        q = dict(q, criteria=None)
    request = dict(state=item["request"]["state"], questions={key: q})
    if item.get("images"):
        from PIL import Image

        request["images"] = []
        for image in item["images"]:
            with Image.open(io.BytesIO(image["bytes"])) as im:
                request["images"].append(im.convert("RGB"))
    return request


def adapter(decide):
    def predict(items):
        responses = decide([payload(item) for item in items])
        for item, response in zip(items, responses, strict=True):
            key, _ = rz.question(item)
            answer = response["answers"][key]
            if rz.decide(item, answer) not in rz.options(item):
                raise ValueError(f"{item['id']}: invalid decision")
            yield answer

    return BatchModel(predict)


@contextmanager
def load(meta, options):
    checkpoint = meta.snapshot(options)
    sys.path.insert(0, str(checkpoint / "source/src"))
    from pplx_decider import Decider

    model = Decider.from_pretrained(checkpoint, fast=False, locate=False)
    yield adapter(model.decide)


MODELS = [
    ModelMeta(
        "pplx_decider_v13",
        "perplexity-ai/pplx-decider-v1.3",
        "1e8da83870a39a7213293b152d895c69ca8182e1",
        ALL,
        load,
        batch_sizes,
    )
]

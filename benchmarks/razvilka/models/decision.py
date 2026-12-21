"""Shared top-one wire format and validation for the local decision checkpoints."""

import razvilka_eval as rz


def payload(item):
    key, q = rz.question(item)
    if q["type"] == "ranking":
        q = dict(q, type="choice")
    return dict(item["request"], questions={key: q})


def validate(item, answer):
    if item["type"] != "noul":
        probs = answer["probabilities"]
        if (
            set(probs) != set(rz.options(item))
            or any(not 0 <= v <= 1 for v in probs.values())
            or abs(sum(probs.values()) - 1) > 1e-4
        ):
            raise ValueError(f"{item['id']}: invalid probabilities")
    key = rz.decide(item, answer)
    if key is None:
        raise ValueError(f"{item['id']}: missing decision")
    return answer

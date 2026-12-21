"""Run the released open-jev encoder and count requests over its input limit as unanswered."""

import sys

import torch

import razvilka_eval as rz


def load(folder):
    sys.path.insert(0, str(folder))
    from typed_decisions.open_jev import OpenJev

    model = OpenJev.from_pretrained(str(folder), device="cuda")

    @torch.inference_mode()
    def predict(item):
        _, q = rz.question(item)
        spec = {
            "type": "choice" if q["type"] == "ranking" else q["type"],
            "instructions": q["instructions"],
        }
        if q["type"] != "noul":
            spec["options"] = [text for _, text in rz._candidates(item)]
        question = model._question(0, spec)
        try:
            batch = model.collator([(item["request"]["state"], [question])], model.device)
        except ValueError as exc:
            if "max_len" in str(exc):
                return None
            raise
        logits = model.model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["opt_pos"],
            batch["opt_mask"],
            batch["q_pos"],
            batch["seg"],
        ).float()
        probs = (logits / model.model.temperature).softmax(-1)[0, 0, : len(question.options)].tolist()
        if q["type"] == "noul":
            return rz.decide(item, probs[1])
        return rz.argmax(dict(zip(rz.options(item), probs, strict=True)))

    return predict

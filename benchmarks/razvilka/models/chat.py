"""Pinned OpenRouter chat prompts and the original Jev 1.13 tie break."""

import json
import os
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace

import razvilka_eval as rz

from .base import SHORT, BatchModel, ModelMeta

LLM_SYSTEM = "Ты точный классификатор. Отвечай только JSON-объектом, без пояснений."


def _llm_prompt(request, question) -> tuple[str, dict[str, str]]:
    """The user message for one question and {option id: option text} in compile order."""
    state = (
        request.state
        if isinstance(request.state, str)
        else json.dumps(request.state, ensure_ascii=False, sort_keys=True)
    )
    criteria = question.criteria
    lines = ["Текст:", state, "", f"Вопрос: {question.instructions}", ""]
    if question.type == "noul":
        criteria = criteria or {}
        if criteria.get("true") or criteria.get("false"):
            lines.append(f"Ответ «да» означает: {criteria.get('true', '')}")
            lines.append(f"Ответ «нет» означает: {criteria.get('false', '')}")
            lines.append("")
        lines.append('Ответь JSON-объектом {"answer": "да"} или {"answer": "нет"}.')
        return "\n".join(lines), {"true": "да", "false": "нет"}
    if isinstance(criteria, list):
        criteria = {str(i): text for i, text in enumerate(criteria)}
    keys = {str(k): ("" if v is None else str(v)) for k, v in criteria.items()}
    if question.type == "score":
        lines.append("Шкала (от меньшего к большему):")
        lines += [f"{k}: {v}" for k, v in criteria.items()]
        lines += ["", 'Выбери один уровень шкалы. Ответь JSON-объектом {"answer": <номер уровня>}.']
    else:
        lines.append("Кандидаты:" if question.type == "ranking" else "Варианты:")
        lines += [f"{k}: {v}" if v is not None else f"{k}" for k, v in criteria.items()]
        what = (
            "кандидата, который лучше всего подходит"
            if question.type == "ranking"
            else "ровно один вариант"
        )
        lines += [
            "",
            f'Выбери {what}. Ответь JSON-объектом {{"answer": "<ключ>"}}, где ключ стоит перед двоеточием.',
        ]
    return "\n".join(lines), keys


def _llm_pick(content: str, kind: str, keys: dict[str, str]) -> str | None:
    """The option id an answer names, or None when it names none.

    gpt-oss now and then breaks its JSON or names the option by its text
    rather than its key; both fall back to matching a quoted string in the
    answer against the keys and then the option texts.
    """
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    value = None
    if start != -1 and end > start:
        try:
            value = json.loads(text[start : end + 1]).get("answer")
        except (ValueError, AttributeError):
            value = None
    if value is None:
        import re

        for quoted in re.findall(r'"([^"\\]{1,300})"', text):
            hit = _llm_pick(json.dumps({"answer": quoted}, ensure_ascii=False), kind, keys)
            if hit is not None:
                return hit
        if kind == "score":
            bare = re.findall(r":\s*(\d+)\s*[}\n]", text)
            if len(bare) == 1 and bare[0] in keys:
                return bare[0]
        return None
    raw = str(value).strip().strip('"').strip()
    if kind == "noul":
        low = raw.lower()
        if low in {"да", "yes", "true", "1"}:
            return "true"
        if low in {"нет", "no", "false", "0"}:
            return "false"
        return None
    if raw in keys:
        return raw
    head = raw.split(":", 1)[0].strip()
    if head in keys:
        return head
    lowered = {k.lower(): k for k in keys}
    if head.lower() in lowered:
        return lowered[head.lower()]
    by_text = {v.strip().lower(): k for k, v in keys.items() if v.strip()}
    return by_text.get(raw.lower())


def headers():
    return {
        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
        "Content-Type": "application/json",
    }


@contextmanager
def chat(meta, options):
    model = meta.revision
    max_tokens, reasoning = {
        "qwen_35b": (200, {"enabled": False}),
        "gpt_oss_20b": (4000, {"effort": "low"}),
    }[meta.key]
    auth = headers()

    def predict(item):
        _, q = rz.question(item)
        question = SimpleNamespace(
            type=q["type"], instructions=q["instructions"], criteria=q.get("criteria")
        )
        prompt, keys = _llm_prompt(SimpleNamespace(state=item["request"]["state"]), question)
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning": reasoning,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers=auth,
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            reply = json.load(response)
        if reply["model"] != model:
            raise ValueError(f"Service returned {reply['model']!r} for {model}")
        picked = _llm_pick(reply["choices"][0]["message"].get("content"), question.type, keys)

        return picked

    yield BatchModel.single(predict)


@contextmanager
def jev(meta, options):
    auth = headers()

    def predict(item):
        qid, q = rz.question(item)
        wire = {
            "type": "choice" if q["type"] == "ranking" else q["type"],
            "instructions": q["instructions"],
        }
        if q.get("criteria") is not None:
            wire["criteria"] = q["criteria"]
        body = {"model": "typesafe/jev-1.13", "state": item["request"]["state"], "questions": {qid: wire}}
        request = urllib.request.Request(
            "https://openrouter.ai/api/alpha/decisions",
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers=auth,
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            reply = json.load(response)
        if reply["model"] != meta.revision:
            raise ValueError(f"Unexpected model version: {reply['model']}")
        answer = reply["answers"][qid]
        picked = rz.decide(item, answer)
        if answer["type"] == "choice":
            preferred, probs = answer["choice"], answer["probabilities"]
            if probs[preferred] == max(probs.values()):
                picked = preferred

        return picked

    yield BatchModel.single(predict)


MODELS = [
    ModelMeta(
        "qwen_35b",
        "Qwen/Qwen3.5-35B-A3B (LLM classifier)",
        "qwen/qwen3.5-35b-a3b",
        SHORT,
        chat,
        short_jsonl=True,
        hosted=True,
    ),
    ModelMeta(
        "gpt_oss_20b",
        "openai/gpt-oss-20b (LLM classifier)",
        "openai/gpt-oss-20b",
        SHORT,
        chat,
        short_jsonl=True,
        hosted=True,
    ),
    ModelMeta(
        "jev_1_13",
        "typesafe/jev-1.13-20260917",
        "typesafe/jev-1.13-20260917",
        SHORT,
        jev,
        short_jsonl=True,
        hosted=True,
    ),
]

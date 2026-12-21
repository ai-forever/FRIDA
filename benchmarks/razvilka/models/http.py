"""Local and hosted decision servers. Bound concurrency and preserve input order."""

import asyncio
import base64
import io
import json
import math
import mimetypes
import os
from contextlib import contextmanager

import razvilka_eval as rz

from .base import ALL, TEXT, BatchModel, ModelMeta
from .decision import payload


def request_for(item):
    qid, _ = rz.question(item)
    request = payload(item)
    if item.get("images"):
        images = []
        for image in item["images"]:
            raw = image["bytes"]
            if not raw:
                raise ValueError(f"{item['id']}: image bytes are missing")
            mime = mimetypes.guess_type(image.get("path") or "")[0]
            if mime is None:
                from PIL import Image

                with Image.open(io.BytesIO(raw)) as im:
                    mime = Image.MIME[im.format]
            images.append("data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii"))
        request["images"] = images

    return qid, request


def async_adapter(runner, client):
    async def predict_one(item):
        qid, request = request_for(item)
        response = await client.adecide(request)
        return response["answers"][qid]

    async def predict(batch):
        return await asyncio.gather(*(predict_one(item) for item in batch))

    return BatchModel(lambda batch: runner.run(predict(batch)))


def image_asset(uri):
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        image.load()
        fmt = "png" if image.format == "PNG" else "jpg"
        w, h = image.size
        scale = max(min(1.0, 1568 / max(w, h), math.sqrt(1638400 / (w * h))), 280 / min(w, h))
        size = min(1568, max(280, round(w * scale))), min(1568, max(280, round(h * scale)))
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        out = io.BytesIO()
        if fmt == "png":
            image.save(out, format="PNG")
        else:
            image.convert("RGB").save(out, format="JPEG", quality=95)
    return {"type": "image", "format": fmt, "data_base64": base64.b64encode(out.getvalue()).decode("ascii")}


class HostedDecision:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    async def adecide(self, request):
        (qid,) = request["questions"]
        q = {k: v for k, v in request["questions"][qid].items() if v is not None}
        body = dict(model=self.model, state=request["state"], questions={qid: q})
        if request.get("images"):
            assets = {f"image-{i}": image_asset(uri) for i, uri in enumerate(request["images"], 1)}
            state = body["state"]
            state = dict(state) if isinstance(state, dict) else {"text": state}
            if len(assets) == 1:
                state["image"] = next(iter(assets))
            else:
                state["images"] = list(assets)
            body.update(state=state, assets=assets)
        for attempt in range(4):
            res = await self.client.post("https://openrouter.ai/api/alpha/decisions", json=body)
            if res.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                await asyncio.sleep(2**attempt)
                continue
            if res.status_code == 400:
                message = res.text.lower()
                if any(
                    s in message for s in ("context length", "context_length", "too long", "input blocked")
                ):
                    return {"answers": {qid: {"type": "refusal", "http_status": 400}}}
            res.raise_for_status()
            payload = res.json()
            if payload.get("model") != self.model:
                raise ValueError(f"Service returned {payload.get('model')!r} for {self.model}")
            return payload


@contextmanager
def hosted(meta, options):
    import httpx

    key = os.environ["OPENROUTER_API_KEY"]
    headers = {
        "Authorization": "Bearer " + key,
        "TypeSafe-Danger-Zone-Long-Context": "true",
        "TypeSafe-Danger-Zone-Images": "true",
    }
    proxy = os.environ.get("FDD_LLM_PROXY") or os.environ.get("VPN_PROXY")

    with asyncio.Runner() as runner:
        client = httpx.AsyncClient(headers=headers, proxy=proxy, timeout=120)
        try:
            yield async_adapter(runner, HostedDecision(client, meta.name))
        finally:
            runner.run(client.aclose())


class LocalClient:
    def __init__(self, http, alias, frida, image=False, short=False):
        self.http = http
        self.alias = alias
        self.frida = frida
        self.image = image
        self.short = short

    async def adecide(self, request):
        if self.image:
            images = [uri.split(",", 1)[1] for uri in request["images"]]
            body = dict(request, images=images)
            response = await self.http.post("/pooling", json={"model": self.alias, "data": body})
            response.raise_for_status()
            return response.json()["data"]
        state = request["state"]
        if not isinstance(state, str):
            state = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        body = dict(request, state=state)
        if body.get("images"):
            raise ValueError("This entry point measures the text-only long track")
        route = "/pooling" if self.frida else "/v1/systemone"
        payload = {"model": self.alias, "data": body} if self.frida else dict(model=self.alias, **body)
        res = await self.http.post(route, json=payload)
        (qid,) = request["questions"]
        if res.status_code == 400 and any(
            x in res.text.lower() for x in ("context", "too long", "maximum", "tokens")
        ):
            if not self.short:
                return {
                    "answers": {qid: {"type": "refusal", "reason": "context limit", "http_status": 400}}
                }
        res.raise_for_status()
        reply = res.json()
        if self.frida:
            return reply["data"]
        if reply["usage"]["input_tokens"] >= 16384:
            if self.short:
                raise ValueError(f"{self.alias} reached its context cap")
            return {"answers": {qid: {"type": "refusal", "reason": "context limit"}}}
        return reply


class StartLux:
    def __init__(self, http):
        self.http = http

    async def adecide(self, request):
        response = await self.http.post("/v1/systemone", json=request)
        if response.status_code == 422 and "maximum context length" in response.text:
            (qid,) = request["questions"]
            return {"answers": {qid: {"type": "refusal", "reason": "context limit"}}}
        response.raise_for_status()
        return response.json()


PLUGIN = "f081ff143392d19b4c0a428015daea14a07c1fa3"


@contextmanager
def local(meta, options):
    import httpx

    startlux = meta.key == "startlux_4b"
    url = options.url or ("http://127.0.0.1:8090" if startlux else "http://127.0.0.1:8000")
    with asyncio.Runner() as runner:
        client = httpx.AsyncClient(base_url=url, timeout=300, trust_env=False)
        try:
            if startlux:
                health = runner.run(client.get("/health"))
                health.raise_for_status()
                info = health.json()
                if info.get("model") != meta.revision or info.get("kind") != "instant":
                    raise ValueError(
                        "Start the pinned StartLux Instant snapshot under its revision directory"
                    )
                adapter = StartLux(client)
            else:
                aliases = {
                    "frida_18b": "frida-18",
                    "frida_28b": "frida-28",
                    "clef": "clef",
                    "clef_flash": "clef-flash",
                }
                alias = options.served_name or aliases[meta.key]
                res = runner.run(client.get("/v1/models"))
                res.raise_for_status()
                if alias not in {m["id"] for m in res.json()["data"]}:
                    raise ValueError(f"Expected served model {alias!r}")
                adapter = LocalClient(
                    client,
                    alias,
                    meta.key.startswith("frida_"),
                    options.subset == "image",
                    options.subset == "default",
                )
            yield async_adapter(runner, adapter)
        finally:
            runner.run(client.aclose())


def local_batches(subset):
    return 1 if subset == "default" else 12


MODELS = [
    ModelMeta(
        "frida_18b",
        "ai-forever/FRIDA-Decisions-V2-1.8B",
        "30dc5a7fe217d9b11a61866059c0d059ecb7cd38",
        ALL,
        local,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "frida_28b",
        "ai-forever/FRIDA-Decisions-V2-28B-A2.5B",
        "877bbc0d3d4250ffcd848b997de628fd3e8fa6b1",
        ALL,
        local,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "clef",
        "Cloudflare/clef",
        "171287b2571042abec9e7b99752aee58216b0ed0",
        TEXT,
        local,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "clef_flash",
        "Cloudflare/clef-flash",
        "22b75507981345858dd152fbd9a6f8c0c4068b0a",
        TEXT,
        local,
        local_batches,
        ordered_short=True,
    ),
    ModelMeta(
        "startlux_4b",
        "startlux-models/StartLux-Decision-v1.1-4B-Instant",
        "416088f77cfce09633906a3675c7cd2e5dabcf10",
        ALL,
        local,
        12,
    ),
    ModelMeta(
        "jev_1_14", "typesafe/jev-1.14-20261014", "typesafe/jev-1.14-20261014", ALL, hosted, 12, hosted=True
    ),
    ModelMeta(
        "gemini_decision_1",
        "google/gemini-decision-1-20261111",
        "google/gemini-decision-1-20261111",
        ALL,
        hosted,
        12,
        hosted=True,
    ),
    ModelMeta(
        "gpt_6_luna_decisions",
        "openai/gpt-6-luna-decisions-20261006",
        "openai/gpt-6-luna-decisions-20261006",
        ALL,
        hosted,
        12,
        hosted=True,
    ),
]

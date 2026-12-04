"""Replay a pinned hosted decision model with its native OpenRouter wire format."""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path

from decision_rows import run


def image_asset(uri):
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        image.load()
        fmt = "png" if image.format == "PNG" else "jpg"
        w, h = image.size
        scale = max(min(1.0, 1568 / max(w, h), math.sqrt(1638400 / (w*h))), 280 / min(w, h))
        size = min(1568, max(280, round(w*scale))), min(1568, max(280, round(h*scale)))
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        out = io.BytesIO()
        if fmt == "png":
            image.save(out, format="PNG")
        else:
            image.convert("RGB").save(out, format="JPEG", quality=95)
    return {"type":"image", "format":fmt, "data_base64":base64.b64encode(out.getvalue()).decode("ascii")}


class HostedDecision:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    async def adecide(self, request):
        qid, = request["questions"]
        q = {k:v for k,v in request["questions"][qid].items() if v is not None}
        body = dict(model=self.model, state=request["state"], questions={qid:q})
        if request.get("images"):
            assets = {f"image-{i}":image_asset(uri) for i,uri in enumerate(request["images"],1)}
            state = body["state"]
            state = dict(state) if isinstance(state,dict) else {"text":state}
            if len(assets)==1:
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
                if any(s in message for s in ("context length","context_length","too long","input blocked")):
                    return {"answers":{qid:{"type":"refusal","http_status":400}}}
            res.raise_for_status()
            payload = res.json()
            if payload.get("model") != self.model:
                raise ValueError(f"Service returned {payload.get('model')!r} for {self.model}")
            return payload


def main(model):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",nargs="+",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    key=os.environ.get("OPENROUTER_API_KEY")
    if not key:
        cli.error("Set OPENROUTER_API_KEY")
    import httpx
    async def collect():
        headers={"Authorization":"Bearer "+key,"TypeSafe-Danger-Zone-Long-Context":"true",
                 "TypeSafe-Danger-Zone-Images":"true"}
        proxy=os.environ.get("FDD_LLM_PROXY") or os.environ.get("VPN_PROXY")
        async with httpx.AsyncClient(headers=headers,proxy=proxy,timeout=120) as client:
            return await run(HostedDecision(client,model),args.data,args.output)
    summary=asyncio.run(collect())
    inputs=[]
    for path in args.data:
        with path.open("rb") as f:
            inputs.append(dict(file=path.name,sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    summary.update(model=model,inputs=inputs)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

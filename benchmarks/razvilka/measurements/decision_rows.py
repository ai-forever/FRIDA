"""Read local subset files, submit requests and retain exact top-one decisions."""
import asyncio
import base64
import json
import mimetypes
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import razvilka_eval as rz


def examples(paths):
    for path in paths:
        if path.suffix==".jsonl":
            with path.open(encoding="utf-8") as f:
                for line in f:
                    yield rz._parse(json.loads(line))
        else:
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
                for item in batch.to_pylist():
                    yield rz._parse(item)


async def run(client, paths, output):
    seen=set()
    counts=dict(correct=0,answered=0,total=0)

    async def predict(item):
        qid,q=rz.question(item)
        if q["type"]=="ranking":
            q=dict(q,type="choice")
        request=dict(item["request"],questions={qid:q})
        if item.get("images"):
            images=[]
            for image in item["images"]:
                raw=image["bytes"]
                if not raw:
                    raise ValueError(f"{item['id']}: image bytes are missing")
                mime=mimetypes.guess_type(image.get("path") or "")[0]
                if mime is None:
                    import io
                    from PIL import Image
                    with Image.open(io.BytesIO(raw)) as im:
                        mime=Image.MIME[im.format]
                images.append("data:"+mime+";base64,"+base64.b64encode(raw).decode("ascii"))
            request["images"]=images
        response=await client.adecide(request)
        answer=response["answers"][qid]
        prediction=None if answer.get("type")=="refusal" else rz.decide(item,answer)
        if prediction is None and answer.get("type")!="refusal":
            raise ValueError(f"{item['id']}: invalid answer")
        return dict(id=item["id"],gold=rz.gold_key(item),prediction=prediction,answer=answer)

    with output.open("x",encoding="utf-8") as sink:
        batch=[]
        async def flush():
            for row in await asyncio.gather(*(predict(item) for item in batch)):
                sink.write(json.dumps(row,ensure_ascii=False)+"\n")
                counts["total"]+=1
                counts["answered"]+=row["prediction"] is not None
                counts["correct"]+=row["prediction"]==row["gold"]
            sink.flush()
            batch.clear()
        for item in examples(paths):
            if item["id"] in seen:
                raise ValueError(f"Duplicate item {item['id']}")
            seen.add(item["id"])
            batch.append(item)
            if len(batch)==12:
                await flush()
        await flush()
    return counts

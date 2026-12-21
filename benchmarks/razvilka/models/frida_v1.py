"""Score Short text against a V1 vLLM pooling server with eight concurrent cold requests.

Install the V1 vLLM plugin and start the server with:

FRIDA_DECISIONS_STATE_MAX=512 vllm serve ai-forever/FRIDA-Decisions \
  --revision e8fc105679af2ab44e4c2e52b65d29db58166083 --dtype bfloat16 \
  --hf-overrides '{"architectures":["FridaDecisionsModel"]}' \
  --io-processor-plugin frida_decisions --no-enable-chunked-prefill \
  --enforce-eager --max-model-len 2048
"""

import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import razvilka_eval as rz

from .base import SHORT, BatchModel, ModelMeta

REPO = "ai-forever/FRIDA-Decisions"


@contextmanager
def local(meta, options):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "decisions/v1"))
    checkpoint = options.checkpoint or REPO
    if meta.key == "frida_v1_int8":
        from frida_decisions import OnnxJudge

        judge = OnnxJudge.from_pretrained(checkpoint, revision=meta.revision, state_max=512, threads=6)
    else:
        import torch
        from frida_decisions import Judge

        judge = Judge.from_pretrained(
            checkpoint, device="cuda", dtype=torch.bfloat16, revision=meta.revision, state_max=512
        )

    def predict(item):
        qid, _ = rz.question(item)
        return judge.judge(item["request"])["answers"][qid]

    yield BatchModel.single(predict)


@contextmanager
def vllm(meta, options):
    import httpx

    with httpx.Client(base_url=options.url or "http://localhost:8000", timeout=600) as client:

        def predict(item):
            qid, _ = rz.question(item)
            body = {
                "model": options.served_name or REPO,
                "data": item["request"],
                "cache_salt": uuid.uuid4().hex,
            }
            response = client.post("/pooling", json=body)
            response.raise_for_status()
            answer = response.json()["data"]["answers"][qid]

            return answer

        with ThreadPoolExecutor(max_workers=8) as pool:
            yield BatchModel(lambda items: pool.map(predict, items))


MODELS = [
    ModelMeta(
        "frida_v1_bf16",
        "ai-forever/FRIDA-Decisions (PyTorch BF16)",
        "e8fc105679af2ab44e4c2e52b65d29db58166083",
        SHORT,
        local,
        short_jsonl=True,
    ),
    ModelMeta(
        "frida_v1_int8",
        "ai-forever/FRIDA-Decisions (ONNX INT8 CPU)",
        "e8fc105679af2ab44e4c2e52b65d29db58166083",
        SHORT,
        local,
        short_jsonl=True,
    ),
    ModelMeta(
        "frida_v1_vllm",
        "ai-forever/FRIDA-Decisions (vLLM BF16)",
        "e8fc105679af2ab44e4c2e52b65d29db58166083",
        SHORT,
        vllm,
        735,
        short_jsonl=True,
    ),
]

"""Run Cloudflare/clef-flash on the public razvilka short test."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from short_protocol import post_json, run_short
from models import get_model_meta

NAME = "clef-flash"
META = get_model_meta("clef_flash")
REPO, REVISION = META.name, META.revision


def server_options(_model):
    return [
        "--max-model-len", "16384",
        "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.93",
        "--limit-mm-per-prompt", '{"image":0,"video":0}',
    ]


def predict(conn, alias, request):
    result = post_json(conn, "/v1/systemone", {"model": alias, **request})
    if result["usage"]["input_tokens"] >= 16384:
        raise ValueError("Cloudflare/clef-flash reached its context cap")
    return result["answers"]


if __name__ == "__main__":
    run_short(NAME, REPO, REVISION, {"vllm": "0.34.0"},
              server_options, predict)

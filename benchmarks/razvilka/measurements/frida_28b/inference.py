"""Run ai-forever/FRIDA-Decisions-V2-28B-A2.5B on the public razvilka short test."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from short_protocol import post_json, run_short
from models import get_model_meta

NAME = "frida-28"
META = get_model_meta("frida_28b")
REPO, REVISION = META.name, META.revision

SERVING_ENV = {
    "VLLM_PLUGINS": "frida_decisions_v2",
    "FDD_FLAT_TEXT_PACK": "parallel",
    "FDD_CAUSAL_EXECUTOR": "flat",
}


def server_options(model):
    return [
        "--tokenizer", str(model / "base"),
        "--hf-config-path", str(model / "vllm_config.json"),
        "--config-format", "hf",
        "--io-processor-plugin", "frida_decisions_v2",
        "--no-enable-chunked-prefill",
        "--max-model-len", "32768",
        "--max-num-batched-tokens", "32768",
        "--gpu-memory-utilization", "0.3",
    ]


def predict(conn, alias, request):
    result = post_json(conn, "/pooling", {"model": alias, "data": request})
    return result["data"]["answers"]


if __name__ == "__main__":
    run_short(NAME, REPO, REVISION, {"vllm": "0.32.0", "frida-decisions": "0.5.0"},
              server_options, predict, SERVING_ENV)

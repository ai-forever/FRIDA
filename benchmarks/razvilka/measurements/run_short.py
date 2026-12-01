"""Replay public razvilka short against a single local vLLM server on an H100."""
import argparse
import hashlib
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import razvilka_eval as rz

DATASET = "artemsnegirev/razvilka"
REVISION = "a31c9404615592085e81f971c65896ab91afd179"
DATA_SHA = "0cfca0d07d1d4db2dc3a54663c7dd6f539b9a4e0fda1bf3f654580de2e64b5fc"
MODELS = {
    "frida-18": ("ai-forever/FRIDA-Decisions-V2-1.8B", "30dc5a7fe217d9b11a61866059c0d059ecb7cd38"),
    "frida-28": ("ai-forever/FRIDA-Decisions-V2-28B-A2.5B", "877bbc0d3d4250ffcd848b997de628fd3e8fa6b1"),
    "clef": ("Cloudflare/clef", "171287b2571042abec9e7b99752aee58216b0ed0"),
    "clef-flash": ("Cloudflare/clef-flash", "22b75507981345858dd152fbd9a6f8c0c4068b0a"),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cases(path):
    if sha(path.read_bytes()) != DATA_SHA:
        raise ValueError("Unexpected short test file SHA-256")
    items = sorted(rz.load(path), key=lambda r: sha(("order-v1/razvilka/" + r["id"]).encode()))
    if len(items) != 735 or len({r["id"] for r in items}) != 735:
        raise ValueError("Expected 735 unique items")
    for item in items:
        qid, question = rz.question(item)
        question = dict(question)
        if question["type"] == "ranking":
            question["type"] = "choice"
        state = item["request"]["state"]
        if not isinstance(state, str):
            state = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request = {"state": state, "questions": {qid: question}}
        yield item, request


def server_args(model, alias, frida, port):
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
               "--served-model-name", alias, "--runner", "pooling", "--dtype", "bfloat16",
               "--host", "127.0.0.1", "--port", str(port), "--enforce-eager",
               "--no-enable-prefix-caching", "--max-num-seqs", "32"]
    if frida:
        command.extend(["--tokenizer", str(model / "base"), "--hf-config-path", str(model / "vllm_config.json"),
                        "--config-format", "hf", "--io-processor-plugin", "frida_decisions_v2",
                        "--no-enable-chunked-prefill", "--max-model-len", "32768", "--max-num-batched-tokens",
                        "32768", "--gpu-memory-utilization", "0.3"])
    else:
        command.extend(["--max-model-len", "16384", "--max-num-batched-tokens", "16384",
                        "--gpu-memory-utilization", "0.93", "--limit-mm-per-prompt", '{"image":0,"video":0}'])
    return command


def wait_ready(conn, server):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup; see server.log")
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            response.read()
            if response.status == 200:
                return
        except OSError:
            conn.close()
        time.sleep(2)
    raise TimeoutError("vLLM readiness")


def measure(rows, conn, alias, frida, sink):
    endpoint = "/pooling" if frida else "/v1/systemone"

    def post(request):
        start = time.perf_counter_ns()
        payload = dict(model=alias, data=request) if frida else dict(model=alias, **request)
        conn.request("POST", endpoint, compact(payload).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:300]!r}")
        result = json.loads(raw)
        if not frida and result["usage"]["input_tokens"] >= 16384:
            raise ValueError("Clef reached its context cap")
        answers = (result["data"] if frida else result)["answers"]
        return answers, (time.perf_counter_ns() - start) / 1e6

    for _, request in rows[:8]:
        post(request)
    warmed = set()
    for item, request in rows:
        _, question = rz.question(item)
        bucket = (item["type"], len(compact(request)).bit_length(), len(question.get("criteria", [])).bit_length())
        if bucket not in warmed:
            post(request)
            warmed.add(bucket)
    for item, request in rows:
        qid, = request["questions"]
        answers, ms = post(request)
        answer = answers[qid]
        predicted = rz.decide(item, answer)
        if predicted is None:
            raise ValueError(f"Invalid decision for {item['id']}")
        sink.write(compact(dict(id=item["id"], request_sha256=sha(compact(request).encode()), prediction=answer,
                                gold=rz.gold_key(item), predicted=predicted, ms=ms)) + "\n")


def main():
    import pty
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=MODELS)
    parser.add_argument("--out", type=Path, required=True, help="Parent of a new directory for this arm")
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    data = hf_hub_download(DATASET, "data/test.jsonl", repo_type="dataset", revision=REVISION)
    rows = list(cases(Path(data)))
    repo, revision = MODELS[args.arm]
    model = Path(snapshot_download(repo, revision=revision))
    alias = repo.split("/")[1].lower()
    frida = args.arm.startswith("frida")
    expected = "0.32.0" if frida else "0.34.0"
    packages = {p: version(p) for p in ("vllm", "torch", "transformers")}
    if packages["vllm"] != expected:
        raise ValueError(f"This arm requires vLLM {expected}")
    env = os.environ.copy()
    if frida:
        packages["frida-decisions"] = version("frida-decisions")
        if packages["frida-decisions"] != "0.5.0":
            raise ValueError("This arm requires frida-decisions 0.5.0")
        env.update(VLLM_PLUGINS="frida_decisions_v2", FDD_FLAT_TEXT_PACK="parallel", FDD_CAUSAL_EXECUTOR="flat")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).strip()
    if "H100" not in gpu or len(gpu.splitlines()) != 1:
        raise ValueError("Run in a single-H100 allocation")
    out = args.out / args.arm
    out.mkdir(exist_ok=False, parents=True)
    command = server_args(model, alias, frida, args.port)
    meta = dict(model=repo, revision=revision, dataset=DATASET, dataset_revision=REVISION, data_sha256=DATA_SHA,
                gpu=gpu, packages=packages, command=command, serving_env={k: env[k] for k in
                ("VLLM_PLUGINS", "FDD_FLAT_TEXT_PACK", "FDD_CAUSAL_EXECUTOR") if k in env})
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
    with (out / "server.log").open("w") as log:
        master, slave = pty.openpty()
        try:
            server = subprocess.Popen(command, env=env, stdin=slave, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        finally:
            os.close(slave)
        try:
            wait_ready(conn, server)
            with (out / "partial.jsonl").open("x", encoding="utf-8", buffering=1) as sink:
                measure(rows, conn, alias, frida, sink)
            (out / "partial.jsonl").rename(out / "predictions.jsonl")
        finally:
            conn.close()
            os.close(master)
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    main()

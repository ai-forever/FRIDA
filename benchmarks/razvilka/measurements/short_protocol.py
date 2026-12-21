"""Shared razvilka short inputs, scoring, HTTP timing and server lifecycle."""
import argparse
import hashlib
import http.client
import json
import math
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import razvilka_eval as rz
from models import BatchModel, Request

DATASET = "artemsnegirev/razvilka"
REVISION = "a31c9404615592085e81f971c65896ab91afd179"
DATA_SHA = "0cfca0d07d1d4db2dc3a54663c7dd6f539b9a4e0fda1bf3f654580de2e64b5fc"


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


def post_json(conn, endpoint, payload):
    conn.request("POST", endpoint, compact(payload).encode(), {"Content-Type": "application/json"})
    response = conn.getresponse()
    raw = response.read()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {raw[:300]!r}")
    return json.loads(raw)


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


def measure(rows, conn, alias, predict, sink):
    def timed(item):
        nonlocal ms
        request = item["request"]
        start = time.perf_counter_ns()
        answers = predict(conn, alias, request)
        ms = (time.perf_counter_ns() - start) / 1e6
        qid, = request["questions"]
        return answers[qid]

    ms = 0.0
    model = BatchModel.single(timed)

    def post(item, request):
        row = Request(id=item["id"], type=item["type"], request=request)
        answer, = model.predict([row])
        return answer

    for item, request in rows[:8]:
        post(item, request)
    warmed = set()
    for item, request in rows:
        _, question = rz.question(item)
        bucket = (item["type"], len(compact(request)).bit_length(), len(question.get("criteria", [])).bit_length())
        if bucket not in warmed:
            post(item, request)
            warmed.add(bucket)
    for item, request in rows:
        answer = post(item, request)
        predicted = rz.decide(item, answer)
        if predicted is None:
            raise ValueError(f"Invalid decision for {item['id']}")
        sink.write(compact(dict(id=item["id"], request_sha256=sha(compact(request).encode()), prediction=answer,
                                gold=rz.gold_key(item), predicted=predicted, ms=ms)) + "\n")


def summarize(file, rows):
    records = [json.loads(line) for line in file.read_bytes().splitlines()]
    times = []
    for (item, request), row in zip(rows, records, strict=True):
        if (item["id"], sha(compact(request).encode()), rz.gold_key(item)) != (
                row["id"], row["request_sha256"], row["gold"]):
            raise ValueError(f"{file}: request order, payload or gold mismatch")
        ms = row["ms"]
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"{file}: invalid latency")
        times.append(ms)
    quality = rz.score(records, [item for item, _ in rows])
    if quality["invalid"] or quality["missing"]:
        raise ValueError(f"{file}: invalid or missing prediction")
    return dict(n=quality["n"], correct=quality["correct"], accuracy_pct=100 * quality["accuracy"],
                p50_ms=median(times), p95_ms=quantiles(times, n=100, method="inclusive")[94])


def run_short(name, repo, revision, required, server_options, predict, serving_env=None):
    parser = argparse.ArgumentParser(description=f"Evaluate {repo} on razvilka short.")
    parser.add_argument("--out", type=Path, required=True, help="Parent of a new directory for this arm")
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    import pty
    from huggingface_hub import hf_hub_download, snapshot_download

    data = hf_hub_download(DATASET, "data/test.jsonl", repo_type="dataset", revision=REVISION)
    rows = list(cases(Path(data)))
    model = Path(snapshot_download(repo, revision=revision))
    alias = repo.split("/")[1].lower()
    packages = {p: version(p) for p in {"torch", "transformers", *required}}
    for package, expected in required.items():
        if packages[package] != expected:
            raise ValueError(f"{repo} requires {package} {expected}")
    env = os.environ.copy()
    env.update(serving_env or {})
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).strip()
    if "H100" not in gpu or len(gpu.splitlines()) != 1:
        raise ValueError("Run in a single-H100 allocation")
    out = args.out / name
    out.mkdir(exist_ok=False, parents=True)
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
               "--served-model-name", alias, "--runner", "pooling", "--dtype", "bfloat16",
               "--host", "127.0.0.1", "--port", str(args.port), "--enforce-eager",
               "--no-enable-prefix-caching", "--max-num-seqs", "32", *server_options(model)]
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
                measure(rows, conn, alias, predict, sink)
            result = summarize(out / "partial.jsonl", rows)
            (out / "score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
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

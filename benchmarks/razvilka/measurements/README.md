# Measuring razvilka short with vLLM

Run the four released checkpoints sequentially on one Linux H100 80 GB. Each arm uses the same 735 public requests in a deterministic order, BF16, eager execution, one request in flight and a persistent loopback HTTP connection. The scripts fetch immutable model and dataset revisions. The [pinned public test set](https://huggingface.co/datasets/artemsnegirev/razvilka/tree/a31c9404615592085e81f971c65896ab91afd179) has SHA-256 `0cfca0d07d1d4db2dc3a54663c7dd6f539b9a4e0fda1bf3f654580de2e64b5fc`.

## Run

From the repository root, create two Python 3.11 environments on the GPU host. The released FRIDA plugin uses vLLM 0.32.0. The Clef arms use the native vLLM 0.34.0 joint-schema endpoint.

```bash
python3.11 -m venv .venv-frida
.venv-frida/bin/pip install '.[v2]'
python3.11 -m venv .venv-clef
.venv-clef/bin/pip install 'vllm==0.34.0' 'transformers==5.22.2'

set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
scripts=benchmarks/razvilka/measurements
out=runs/razvilka-short
.venv-clef/bin/python "$scripts/run_short.py" clef-flash --out "$out"
.venv-clef/bin/python "$scripts/run_short.py" clef --out "$out"
.venv-frida/bin/python "$scripts/run_short.py" frida-18 --out "$out"
.venv-frida/bin/python "$scripts/run_short.py" frida-28 --out "$out"
.venv-frida/bin/python "$scripts/report_short.py" "$out"
```

The runner downloads the four model snapshots as needed. Allow disk space for all four BF16 checkpoints. The reference environments used torch 2.13.0 and Transformers 5.19.0 for FRIDA, and torch 2.14.0 and Transformers 5.22.2 for Clef. Each arm saves the installed versions, exact vLLM command, model and dataset revisions, and GPU UUID in `metadata.json`.

## Requests, scoring and timing

The runner uses the original question instructions and option order. It serializes structured text states as compact, key-sorted JSON. All models receive each of the 50 single-gold ranking questions as a top-one choice. FRIDA receives the request inside `data` at `/pooling`. Clef receives the same state and questions at `/v1/systemone`.

Each server warms up on the first eight requests and then one example per question type, request-length bucket and option-count bucket. Buckets use the integer bit length of the compact JSON character count and number of criteria. The timer starts before client serialization and ends after decoding the HTTP response. Model startup, warmup, scoring and writing results are outside the timer. This is a standalone short run; a run interleaved with other benchmarks can produce different timings.

`predictions.jsonl` contains the ID, request hash, returned answer object, gold label, decoded decision and elapsed milliseconds for every request. It can be rescored with the [standard razvilka scorer](../razvilka_eval.py). Accuracy is correct decisions divided by all 735 items. The scorer chooses the highest-probability option or ordinal level, breaks ties by lexical key, and chooses true only for a binary probability above 0.5. The report checks all four arms against the public inputs and GPU UUID, then prints the median and linearly interpolated inclusive 95th percentile.

A failed request stops the arm and leaves a partial trace. A completed trace is required for the paired report. Use a fresh output directory for another run. This recipe covers the public short subset.

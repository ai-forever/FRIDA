# Measuring razvilka

Use the [shared CLI](../README.md#run-a-model) for new quality evaluations. The commands below document the original environments, server setup, timings and trace formats. The [model registry](../models/) contains the pinned adapters. The historical commands still accept their original input paths.

The shared CLI uses already running servers for FRIDA V2, Clef, FRIDA V1 vLLM, T-Decision and StartLux. Use the served aliases `frida-18`, `frida-28`, `clef` and `clef-flash` for the first two families or pass `--served-name` for a different alias. Use the original managed Short text commands below to measure latency. For V1 vLLM, see the [server command](../models/frida_v1.py). The shared CLI selects the T-Decision text protocol automatically for `default`.

The [results directory](../results/README.md) contains decisions by item ID, the dataset revision and commands to recompute accuracy and coverage. Download the corresponding Parquet inputs with `hf download artemsnegirev/razvilka --repo-type dataset --revision a212bcbe9b123c4469bcbb6f8efa1f685458dfb6 --local-dir razvilka-data`. Use `data/short-test.parquet`, `data/long/test.parquet` or all `data/vision/*.parquet` shards from the downloaded directory.

## Perplexity Decider v1.3

The [pinned Perplexity runtime](https://huggingface.co/perplexity-ai/pplx-decider-v1.3/tree/1e8da83870a39a7213293b152d895c69ca8182e1) scores all three subsets. Review the checkpoint code before running. The measurement used a single H100 80 GB, Python 3.12 and the packages below. Run from this directory in a separate environment.

```bash
python -m pip install torch==2.14.0 torchvision==0.29.0 transformers==5.22.2 pyarrow==26.0.0 \
    safetensors==0.8.0 pillow==13.0.0 huggingface-hub==2.5.0
for subset in default long_text image; do
    python pplx_decider_v13/inference.py --data razvilka-data/data --subset "$subset" --output "pplx-$subset.jsonl"
done
```

The runner uses the reference path with Locate disabled, the model's default calibration and separate sequences for each question. It maps ranking to choice and takes the top candidate under the standard scorer. Images are decoded from the original Parquet bytes and scored one request at a time.

[`pplx_batches.json`](../models/pplx_batches.json) records the text batch sizes in dataset order. The first six short requests originally shared a padded batch with two unrelated questions from a separate evaluation. The standalone script runs those six together. Batch shape can affect close BF16 decisions. The indexed predictions preserve the original run.

## NVIDIA Nemotron 3.5 Decision 8B and Jina Decision v1

The runner downloads the pinned checkpoint, executes the model author's Python code and checks the SHA-256 of both text inputs. Review the [NVIDIA code](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/cb83b363e8cbef0b2345a5f656eee0c5fc820146) and [Jina code](https://huggingface.co/jinaai/jina-decision-v1/tree/5c294bed9209531d5ee74b824728f0b6db0fe801) before running.

The measured Linux environment used Python 3.12 and CUDA 13.0. vLLM 0.34.0 declares a Transformers upper bound below 5.23, while these checkpoints require 5.23 or later. To reproduce this specific combination, install Transformers 5.24.1 in a separate directory and put it first on the import path for each run. This combination falls outside the dependency range declared by vLLM.

```bash
python3.12 -m venv .venv-decisions
source .venv-decisions/bin/activate
python -m pip install vllm==0.34.0 torch==2.14.0 transformers==5.22.2 pyarrow==26.0.0 \
    accelerate==1.16.0 huggingface-hub==2.5.0 tokenizers==0.23.3 safetensors==0.8.0
python -m pip install --no-deps --target "$VIRTUAL_ENV/decision-deps" transformers==5.24.1
export PYTHONPATH="$VIRTUAL_ENV/decision-deps"
python text_decisions.py --model nemotron --data razvilka-data/data --output nemotron-run
python text_decisions.py --model jina --data razvilka-data/data --output jina-run
```

Each run uses one H100 80 GB with BF16 weights, PyTorch 2.14.0, Transformers 5.24.1 and PyArrow 26.0.0. Nemotron uses the checkpoint's Transformers implementation with SDPA and an independent read per question. Jina uses the checkpoint's vLLM adapter on vLLM 0.34.0 with batches of up to 32 requests. Both use the released temperatures. Ranking requests become single-choice questions with the original options in order. The scorer picks the most probable level for score questions. Both runs cover text only.

Run Jina in a fresh Python process on Linux with the default fork-based vLLM 0.34.0 worker. Initializing CUDA before creating the engine can switch the worker to spawn and lose the custom architecture registration.

The files `default.jsonl` and `long_text.jsonl` contain the predicted labels. The corresponding `*.answers.jsonl` files retain the model answers for local checks. Use a fresh output directory for each run. BF16 rounding and batch composition can affect close decisions. To reproduce the recorded counts exactly, rescore the published predictions.

In a second complete Jina run, the checkpoint's single-request decoder and the batched reader agreed on all 5,338 answers when given the same model outputs. Compared with the indexed run, all 735 Short text decisions matched and 10 of 4,603 Long text decisions changed. The repeat scored 3,149/4,603 on Long text. The index retains the first run (3,146/4,603).

## Reproducing V1 Short text runs

The same dataset download includes `data/test.jsonl`, the ordered input to the V1 scripts. From this directory, run `python MODEL/inference.py --data razvilka-data/data/test.jsonl --output predictions.jsonl` with the model directory listed in the [run index](../results/index.json). The output contains one decision per item. The lexical IDF baseline fits its word counts on the whole subset.

The three FRIDA V1 backends use the same checkpoint and a 512-token state budget. PyTorch BF16 scores one request at a time on CUDA. The ONNX INT8 results were measured with ONNX Runtime 1.31.1 and six CPU threads. The [vLLM BF16 adapter](../models/frida_v1.py) includes the pooling server command and sends eight independent requests concurrently with cold caches.

Jev 1.13, Qwen3.5-35B-A3B and GPT-OSS-20B use `OPENROUTER_API_KEY`. For each model, 731 responses came from a cache keyed by the exact API request. Four texts changed during dataset publication and were sent again. The chat model identifiers are OpenRouter aliases. Prompt, reasoning settings and parsing are included in the adapters. A response without a recognized option is stored as `null`.

The kivok and multilingual Laya adapters use `laya==0.3.20` on CUDA. The GLiNER adapter uses `gliner2==2.0.0` on CPU.

The native CUDA peer runs use PyTorch 2.13.0 and Transformers 5.19.0. The Mapika and migom adapters use the prompt code from the pinned Mapika snapshot and read the letter logits at the last token. The KaLM adapter applies its English instruction suffixes and scores each candidate by the difference between the yes and no logits.

The open-jev encoder accepts 595 of the 735 Short text requests. Its collator rejects 140 sequences over 512 tokens, which count as unanswered. The original V1 report assigned a uniform distribution to those requests and credited 24 after tie-breaking. The supplied predictions preserve all 595 model decisions.

## FRIDA V2 and KnowLine

For FRIDA image inference, start the pooling server with the corresponding model's alias and vLLM options from `inference.py`. Run `python frida_18b/image.py --data razvilka-data/data/vision/*.parquet --output frida-image.jsonl`, or use `frida_28b/image.py` for the larger checkpoint.

For KnowLine-31B-Gen2, use two H100 80 GB GPUs and the model's dependencies. Run `python knowline_31b/inference.py --data razvilka-data/data/long/test.parquet --output knowline-long.jsonl`. This runner uses the pinned model's prompt layout and temperatures, BF16 vLLM, and batches of eight requests. It also accepts Short text.

## T-Decision checkpoints

For Short text, use vLLM 0.34.0 and pass `--short-text` to both commands below. Give the inference command the released `data/test.jsonl`. This selects the text-only server settings and sends one request at a time. The recorded Short text results reuse 731 identical requests from the archived run and replay the four revised texts on the same checkpoint.

Each checkpoint has a pinned BF16 entry point. Short text outputs contain the item ID and predicted label. The Long text and Image runners accept a local JSONL file or Parquet shards from one subset and also save the raw answer and gold. Image shards must contain the original image bytes. Each completed run records input hashes and counts.

| Model | Entry point |
|---|---|
| T-Decision-1 0.8B | [inference.py](t_decision_0_8b/inference.py) |
| T-Decision-1 2B | [inference.py](t_decision_2b/inference.py) |
| T-Decision-1 4B | [inference.py](t_decision_4b/inference.py) |
| T-Decision-1 9B | [inference.py](t_decision_9b/inference.py) |
| T-Decision-1 27B | [inference.py](t_decision_27b/inference.py) |

With vLLM 0.34 and the checkpoint adapter dependencies installed, print and start the pinned server command. Once it is ready, run inference in another shell with a fresh output path.

```bash
python t_decision_4b/inference.py --serve-command
python t_decision_4b/inference.py --data long-v4.parquet --output t-decision-4b-long.jsonl
```

## Hosted decision models

Use the dated OpenRouter IDs for [Jev 1.14](jev_1_14/inference.py), [Gemini Decision 1](gemini_decision_1/inference.py) and [GPT-6 Luna Decisions](gpt_6_luna_decisions/inference.py). With `OPENROUTER_API_KEY` set, supply `--data` and `--output` as in the T-Decision example. Image requests use the historical resize settings. Retries handle temporary rate limits. An explicit refusal remains unanswered in the denominator.

## Additional 4B models

For [ru-decision-4b](ru_decision_4b/inference.py), run `python ru_decision_4b/inference.py --subset long --data long-v4.parquet --output-dir ru-4b-long` under vLLM 0.34.0. The entry point pins the LoRA and base revisions and reads the released letter tokens. The model accepts text inputs and 24 labels per question.

For [StartLux 4B Instant](startlux_4b/inference.py), install the [official plugin](https://github.com/StartLuxLabs/StartLux-Decision/tree/f081ff143392d19b4c0a428015daea14a07c1fa3) at that revision with vLLM 0.31.0. Serve the pinned weight snapshot under its revision directory.

```bash
MODEL=$(hf download startlux-models/StartLux-Decision-v1.1-4B-Instant --revision 416088f77cfce09633906a3675c7cd2e5dabcf10)
startlux-decide serve --model "$MODEL" --launch-vllm --gpus 0 --max-model-len 131072
```

In another shell run `python startlux_4b/inference.py --data long-v4.parquet --output startlux-long.jsonl`. The same entry point accepts self-contained vision shards.

## FRIDA and Clef on short

Each FRIDA and Clef directory also provides `long.py` for the quality-only long evaluation. Start the same pinned checkpoint with the alias and server settings in its `inference.py` and supply `--url`, `--data long-v4.parquet` and `--output` to `long.py`. Long uses all rows in the input and records context-limit responses in coverage.

Run the four released checkpoints sequentially on one Linux H100 80 GB. Each arm uses the same 735 public requests in a deterministic order, BF16, eager execution, one request in flight and a persistent loopback HTTP connection. The scripts fetch immutable model and dataset revisions. The [pinned public test set](https://huggingface.co/datasets/artemsnegirev/razvilka/tree/a31c9404615592085e81f971c65896ab91afd179) has SHA-256 `0cfca0d07d1d4db2dc3a54663c7dd6f539b9a4e0fda1bf3f654580de2e64b5fc`.

## Run

Each checkpoint has its own runnable timing script. It reads the pinned revision from the [registry](../models/http.py). Open the script for its vLLM options, HTTP request and answer parsing.

| Model | Inference script |
| --- | --- |
| FRIDA-Decisions-V2-1.8B | [frida_18b/inference.py](frida_18b/inference.py) |
| FRIDA-Decisions-V2-28B-A2.5B | [frida_28b/inference.py](frida_28b/inference.py) |
| Clef | [clef/inference.py](clef/inference.py) |
| Clef Flash | [clef_flash/inference.py](clef_flash/inference.py) |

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
.venv-clef/bin/python "$scripts/clef_flash/inference.py" --out "$out"
.venv-clef/bin/python "$scripts/clef/inference.py" --out "$out"
.venv-frida/bin/python "$scripts/frida_18b/inference.py" --out "$out"
.venv-frida/bin/python "$scripts/frida_28b/inference.py" --out "$out"
.venv-frida/bin/python "$scripts/report_short.py" "$out"
```

To measure a single model, run its inference command in the corresponding environment. It downloads that checkpoint and writes `score.json` (correct, total, accuracy, p50 and p95), `predictions.jsonl`, `server.log` and `metadata.json` in its output directory. For example, the Clef Flash command writes to `runs/razvilka-short/clef-flash/`. After all four runs, `report_short.py` recomputes the scores and verifies the paired comparison.

The reference environments used torch 2.13.0 and Transformers 5.19.0 for FRIDA, and torch 2.14.0 and Transformers 5.22.2 for Clef. Each model records its installed versions, exact vLLM command, model and dataset revisions, and GPU UUID in `metadata.json`.

## Requests, scoring and timing

The runner uses the original question instructions and option order. It serializes structured text states as compact, key-sorted JSON. All models receive each of the 50 single-gold ranking questions as a top-one choice. FRIDA receives the request inside `data` at `/pooling`. Clef receives the same state and questions at `/v1/systemone`.

Each server warms up on the first eight requests and then one example per question type, request-length bucket and option-count bucket. Buckets use the integer bit length of the compact JSON character count and number of criteria. The timer starts before client serialization and ends after decoding the HTTP response. Model startup, warmup, scoring and writing results are outside the timer. This is a standalone short run; a run interleaved with other benchmarks can produce different timings.

`predictions.jsonl` contains the ID, request hash, returned answer object, gold label, decoded decision and elapsed milliseconds for every request. It can be rescored with the [standard razvilka scorer](../razvilka_eval.py). Accuracy is correct decisions divided by all 735 items. The scorer chooses the highest-probability option or ordinal level, breaks ties by lexical key, and chooses true only for a binary probability above 0.5. The report checks all four arms against the public inputs and GPU UUID, then prints the median and linearly interpolated inclusive 95th percentile.

A failed request stops the arm and leaves a partial trace. A completed trace is required for the paired report. Use a fresh output directory for another run. This recipe covers the public short subset.

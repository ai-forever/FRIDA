# razvilka evaluation

The [razvilka dataset](https://huggingface.co/datasets/artemsnegirev/razvilka) covers 9,368 examples across 62 tasks in Short text, Long text and Image.

Start with the [Short text notebook](run_razvilka.ipynb), [check a published score](results/) or [add a model](models/). The three subsets are scored independently.

| Subset | CLI value for `--subset` | Examples | Tasks |
|---|---|---:|---:|
| Short text | `default` | 735 | 15 |
| Long text | `long_text` | 4,603 | 24 |
| Image | `image` | 4,030 | 23 |

## Run a model

Run these commands from `benchmarks/razvilka` with Python 3.11 or later. The lexical baseline only needs one file. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for the download.

```bash
python evaluate.py --list
hf download artemsnegirev/razvilka data/test.jsonl --repo-type dataset --revision a212bcbe9b123c4469bcbb6f8efa1f685458dfb6 --local-dir razvilka-data
python evaluate.py --model lexical_idf
```

Listing models and running the offline lexical baseline only require the standard library. Use the [environment and server instructions](measurements/) for the selected adapter. Run each backend in its own environment. Some checkpoints execute author-supplied Python code. Review that code before loading weights. Entries marked OpenRouter send requests to a paid external service using `OPENROUTER_API_KEY`.

FRIDA-Decisions V1 INT8 uses the same Short text file on CPU. The V1 tokenizer calls `no_truncation()`, which requires a pre-1.0 release of `tokenizers`.

```bash
python -m pip install tokenizers==0.23.3 "frida-decisions[onnx] @ git+https://github.com/ai-forever/FRIDA@decisions-v0.5.0"
python evaluate.py --model frida_v1_int8
```

For the examples below, download the complete snapshot once. Choose one model and run it in its own environment.

```bash
hf download artemsnegirev/razvilka --repo-type dataset --revision a212bcbe9b123c4469bcbb6f8efa1f685458dfb6 --local-dir razvilka-data
python evaluate.py --model jina --subset long_text
python evaluate.py --model nemotron --subset default
python evaluate.py --model pplx --subset image
python evaluate.py --model frida_18b --subset image --url http://127.0.0.1:8000
```

Use `--data` to point to a different snapshot's `data/` directory at the same revision. The runner verifies the input hashes before loading the model. The registry lists the supported subsets of each adapter. `default` means Short text. `jina`, `nemotron` and `pplx` are aliases for the corresponding keys in the [registry](models/).

The default output is `runs/<key>/<subset>.jsonl`. Use `--output` to pick a fresh path. Each row has an ID and a predicted label. A refusal or missing answer is recorded as `null` and counts as incorrect. The adjacent `*.summary.json` is written only after a complete run. Its accuracy is a fraction. Multiply by 100 for the Hub percentage. The [adapter guide](models/README.md) shows how to add a model and test it offline.

## Score predictions

The notebook and the default `rz.load()` example below use Short text.

* `razvilka_eval.py` — single-file scorer, standard library only (`datasets` only to load from the Hub). Accuracy overall, per type and per task; argmax ties go to the lexicographically smallest option key.
* `run_razvilka.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-forever/FRIDA/blob/main/benchmarks/razvilka/run_razvilka.ipynb) — runs FRIDA-Decisions on a sample, compares saved Short text predictions with a lexical baseline and chance, and demonstrates a custom `Model`.

```python
import razvilka_eval as rz

items = rz.load()                       # from the Hub, or rz.load("test.jsonl")
report = rz.score(predictions, items)   # predictions: {item_id: answer or distribution}
print(rz.format_report(report))
```

Command line: `python razvilka_eval.py --predictions predictions.jsonl` with one `{"id": ..., "prediction": ...}` per line.

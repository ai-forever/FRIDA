# Adding a model to razvilka

The [model contract](base.py) separates prediction from evaluation. A model implements `predict(requests)`. The [registry](./__init__.py) stores immutable `ModelMeta` records. Model families can share a loader. The [runner](../evaluate.py) owns data validation, batching, scoring and output. It does not import the runtime for an unselected model.

## Try a custom model

From `benchmarks/razvilka`, after [downloading the release](../README.md#run-a-model), run this example with Python 3.11 or later. It always picks the first option.

```python
from collections.abc import Sequence
from pathlib import Path
import razvilka_eval as rz
from evaluate import evaluate
from models import Request

class FirstOption:
    def predict(self, requests: Sequence[Request]):
        for item in requests:
            yield rz.options(item)[0]

rows = rz.load("razvilka-data/data/test.jsonl")
stats = evaluate(FirstOption(), rows, Path("first.jsonl"), batches=16)
print(stats)
```

A request contains `id`, `type`, `request` (state and one named question) and optionally `images` (the original byte records). Gold answers and dataset provenance stay in the evaluator. Do not mutate requests. Return one answer per input, in order. The [scorer](../razvilka_eval.py) accepts option keys, distributions or decision answer objects. Return `None` or an explicit refusal for an unanswered question. Invalid option keys, missing batch entries and repeated IDs are errors.

## Register a checkpoint

1. Add a module in this directory or extend an existing family. Define a loader that yields a model in a context manager. Import optional packages inside the loader and release clients on exit.
2. Add a record to the module's `MODELS` list. For a new family, import the module and include it in the registry loop in [__init__.py](./__init__.py). Use a stable key, model name and exact weight revision or dated API identifier. Select `SHORT`, `TEXT` or `ALL` for the supported subsets. The registry works before the model has published results.
3. Document dependencies and server settings in [measurements](../measurements/). Run the checks below. Add results and a reproducible inference command to the [index](../results/index.json) when predictions are available.

For a real loader, see [Nemotron](nemotron.py), [Jina](jina.py) or [Perplexity](pplx.py). A minimal loader for the example above is:

```python
from contextlib import contextmanager
from .base import ModelMeta, SHORT

@contextmanager
def load(meta, options):
    yield FirstOption()

MODELS = [ModelMeta("first_option", "First option baseline", "v1", SHORT, load, batches=16)]
```

Use `BatchModel.single(fn)` when the backend only accepts one request or `BatchModel(fn)` for a batch function. The loader can call `meta.snapshot(options)` for a pinned Hub checkpoint. A supplied local checkpoint must contain the same files. Set `hosted=True` for OpenRouter models. By default Short text uses Parquet. Use `short_jsonl=True` for the historical JSONL order or `ordered_short=True` for the deterministic serial protocol. A callable batch plan can return a fixed size or an exact sequence of sizes per subset.

## Run a registered adapter from Python

```python
from pathlib import Path
from evaluate import run
from models import Options, get_model_meta

meta = get_model_meta("lexical_idf")
stats = run(meta, Options(subset="default"), Path("razvilka-data/data"), Path("idf.jsonl"))
```

Use `with get_model(key, subset=...) as model` for direct access to `model.predict`. Use `run` to reproduce the registered input order and batch plan. The IDF baseline needs the complete corpus in one batch. Perplexity uses the recorded text batch sizes. The Russian LoRA filters over-limit examples before batching eight valid prompts. For FRIDA and Clef latency measurements use the [managed timing commands](../measurements/#frida-and-clef-on-short).

## Offline checks

```bash
python -m unittest discover -s tests -v
RAZVILKA_DATA=razvilka-data/data python -m unittest discover -s tests -v
```

The second command requires PyArrow. It replays every indexed prediction through the evaluator, compares canonical labels with the standalone scorer and runs the lexical baseline. It reads no model weights and makes no API calls.

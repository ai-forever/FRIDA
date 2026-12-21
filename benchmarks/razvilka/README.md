# razvilka evaluation

The [razvilka dataset](https://huggingface.co/datasets/artemsnegirev/razvilka) covers 9,368 examples across 62 tasks in Short text, Long text and Image.

Compare models on [Hugging Face](https://huggingface.co/datasets/artemsnegirev/razvilka#leaderboard). To check a published score, use the [saved predictions and scorer](results/). To run a model, use [evaluate.py](evaluate.py) from this directory with Python 3.11 or later.

## Run a model

```bash
python evaluate.py --list
hf download artemsnegirev/razvilka --repo-type dataset --revision a212bcbe9b123c4469bcbb6f8efa1f685458dfb6 --local-dir razvilka-data
python evaluate.py --model lexical_idf
```

Listing models and running the offline lexical baseline only require the standard library. Use the [environment and server instructions](measurements/) for the selected adapter. Run each backend in its own environment. Some checkpoints execute author-supplied Python code. Review that code before loading weights. Entries marked OpenRouter send requests to a paid external service using `OPENROUTER_API_KEY`.

```bash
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
* `run_razvilka.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-forever/FRIDA/blob/main/benchmarks/razvilka/run_razvilka.ipynb) — loads the data, runs FRIDA-Decisions, scores it next to a lexical baseline and chance, and shows an adapter template for any other model.

```python
import razvilka_eval as rz

items = rz.load()                       # from the Hub, or rz.load("test.jsonl")
report = rz.score(predictions, items)   # predictions: {item_id: answer or distribution}
print(rz.format_report(report))
```

Command line: `python razvilka_eval.py --predictions predictions.jsonl` with one `{"id": ..., "prediction": ...}` per line.

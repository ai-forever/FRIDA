# razvilka evaluation

The [razvilka dataset](https://huggingface.co/datasets/artemsnegirev/razvilka) covers 9,368 examples across 62 tasks in Short text, Long text and Image.

Compare models on the [razvilka leaderboard on Hugging Face](https://huggingface.co/datasets/artemsnegirev/razvilka#leaderboard). To reproduce a run, use its [predictions and scoring instructions](results/) or run the [model's inference script](measurements/). The notebook and the default `rz.load()` example below use Short text.

* `razvilka_eval.py` — single-file scorer, standard library only (`datasets` only to load from the Hub). Accuracy overall, per type and per task; argmax ties go to the lexicographically smallest option key.
* `run_razvilka.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-forever/FRIDA/blob/main/benchmarks/razvilka/run_razvilka.ipynb) — loads the data, runs FRIDA-Decisions, scores it next to a lexical baseline and chance, and shows an adapter template for any other model.

```python
import razvilka_eval as rz

items = rz.load()                       # from the Hub, or rz.load("test.jsonl")
report = rz.score(predictions, items)   # predictions: {item_id: answer or distribution}
print(rz.format_report(report))
```

Command line: `python razvilka_eval.py --predictions predictions.jsonl` with one `{"id": ..., "prediction": ...}` per line.

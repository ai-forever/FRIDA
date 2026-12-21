# Reproducing razvilka runs

Use the [run index](index.json) to compare models on the same [razvilka subset](https://huggingface.co/datasets/artemsnegirev/razvilka#tasks). Short text (`default`), Long text (`long_text`) and Image (`image`) have separate scores.

Each entry records the model revision or API identifier, counts, prediction file and inference script. Accuracy is `correct / total` and coverage is `answered / total`. Prediction files contain one JSON object per item with its `id` and `prediction`. A `null` prediction counts as unanswered and incorrect.

To recompute all published scores from the recorded predictions, install `datasets` and run the following command from this directory. The scorer loads the dataset revision pinned in the index.

```bash
python rescore.py
```

For an offline check, pass `--dataset-dir /path/to/razvilka` with the full snapshot root containing `README.md` and `data/`. To generate predictions, use the [shared CLI](../#run-a-model) with the snapshot's `data/` directory and follow the [runtime instructions](../measurements/).

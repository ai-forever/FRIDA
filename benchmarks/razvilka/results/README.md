# Reproducing razvilka runs

The [HF dataset card](https://huggingface.co/datasets/artemsnegirev/razvilka#leaderboard) compares models on Short text, Long text and Image.

Each entry in the [run index](index.json) records the model revision, subset, counts, prediction file and inference script. Prediction files contain one JSON object per item with its `id` and `prediction`. A `null` prediction counts as unanswered and incorrect.

To recompute all published scores from the recorded predictions, install `datasets` and run the following command from this directory. The scorer loads the dataset revision pinned in the index.

```bash
python rescore.py
```

For an offline check, pass `--dataset-dir /path/to/razvilka` with a snapshot of that revision. See the [per-model instructions](../measurements/) to generate new predictions.

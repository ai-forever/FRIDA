"""Run the pinned Mapika decision model code on its own or the migom checkpoint."""

import json
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

import razvilka_eval as rz

CODE_REV = "533964dae8be954c5b5e19fa4948e48408094c1e"


def load(folder):
    code = (
        folder
        if (folder / "decider/infer.py").is_file()
        else Path(
            os.environ.get("DECIDER_CODE_DIR")
            or snapshot_download("Mapika/decider-2b", revision=CODE_REV, allow_patterns=["decider/*.py"])
        )
    )
    sys.path.insert(0, str(code))
    from decider.infer import Decider

    model = Decider(str(folder), device="cuda", dtype=torch.bfloat16, use_graphs=False)
    config = json.loads((folder / "decider_config.json").read_bytes())

    @torch.inference_mode()
    def predict(item):
        qid, q = rz.question(item)
        wire = dict(q, type="choice" if q["type"] == "ranking" else q["type"])
        layout = "state_first"
        rendered, index, rows = model._system_one_items(
            item["request"]["state"],
            {qid: wire},
            True,
            config.get("max_state_tokens", 1536),
            layout,
            config.get("isolated_levels", False),
        )
        logits = []
        for row in rows:
            if row["slots"] != [len(row["ids"]) - 1]:
                raise ValueError(f"{item['id']}: expected a single final decision slot")
            ids = torch.tensor([row["ids"]], dtype=torch.long, device="cuda")
            last = model.m.lm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            logits.append(last.index_select(0, model.m.letters[: row["nopts"][0]]).float().tolist())
        _, mode, _, _ = index[0]
        # Each isolated ordinal level uses the same positive temperature for its no/yes pair.
        # Ordering by the yes-minus-no logit gives the same top level as normalizing the fits.
        if mode == "iso":
            return rz.argmax({str(i): yes - no for i, (no, yes) in enumerate(logits)})
        if q["type"] == "noul":
            no, yes = logits[0]
            return rz.argmax({"true": yes, "false": no})
        return rz.argmax(dict(zip(map(str, rendered[qid]["names"]), logits[0], strict=True)))

    return predict

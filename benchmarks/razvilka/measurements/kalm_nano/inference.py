"""Use KaLM Nano-R2 with 8,192 query tokens, 1,024 document tokens and encoder pooling by four."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinned_peer import run, rz

SUFFIX = {
    "choice": "Evaluate whether the candidate option described in the Document is an appropriate answer "
              "to the question above, given the information in the Query. Judge the candidate by its "
              "stated description, not merely by topical relevance.",
    "score": "Evaluate whether the level described in the Document accurately characterizes the Query "
             "with respect to the assessment above. Judge this level by its stated criteria, not merely by topical relevance.",
    "noul": "Given the Query, evaluate whether the candidate criterion in the Document correctly describes "
            "the answer to the question above. Answer yes if this candidate criterion is satisfied, otherwise no.",
    "ranking": "Given the Query, evaluate how well the candidate in the Document satisfies the question above. "
               "The candidate is the material itself, not a description of an option: judge it by its content, "
               "not merely by topical relevance.",
}


def load(folder):
    sys.path.insert(0, str(folder))
    import kalm_reranker_utils as utils
    tok = AutoTokenizer.from_pretrained(folder)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSeq2SeqLM.from_pretrained(folder, dtype=torch.bfloat16).to("cuda").eval()
    decoder_width = model.config.decoder.hidden_size
    token_budget = max(512, 4096 * 640 // decoder_width)
    yes, no = (utils.answer_token_id(tok, word) for word in ("yes", "no"))

    @torch.inference_mode()
    def predict(item):
        _, q = rz.question(item)
        candidates = rz._candidates(item)
        if q["type"] == "noul":
            criteria = q.get("criteria") or {}
            candidates = [(key, criteria.get(key, f"The answer to the question is {word}."))
                          for key, word in (("true", "yes"), ("false", "no"))]
        instruction = q["instructions"] + "\n\n" + SUFFIX[q["type"]]
        text = utils.build_decoder_text(tok, item["request"]["state"], instruction, utils.DEFAULT_SYSTEM_INSTRUCTION, 8192)
        scores = {}
        token_count = len(tok(text, add_special_tokens=False)["input_ids"])
        batch_size = max(1, token_budget // max(token_count, 1))
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start:start+batch_size]
            enc = tok(["<Document>: " + value for _, value in batch], padding=True, truncation=True, max_length=1024,
                      add_special_tokens=False, return_tensors="pt").to("cuda")
            dec = tok([text] * len(batch), add_special_tokens=False, return_tensors="pt").to("cuda")
            encoded = utils.get_encoder(model)(input_ids=enc.input_ids, attention_mask=enc.attention_mask, return_dict=True)
            pooled, mask = utils.pool_encoder_chunks(encoded.last_hidden_state, enc.attention_mask, 4)
            logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=pooled), attention_mask=mask,
                           decoder_input_ids=dec.input_ids, decoder_attention_mask=dec.attention_mask,
                           return_dict=True, logits_to_keep=1).logits
            pair = utils.extract_yes_no_logits(logits, torch.ones_like(dec.attention_mask[:, :1]), yes, no)
            for (key, _), value in zip(batch, (pair[:, 0] - pair[:, 1]).tolist(), strict=True):
                scores[key] = value
        return rz.argmax(scores)
    return predict


if __name__ == "__main__":
    run("KaLM-Embedding/KaLM-Reranker-V1-Nano-R2", "32b242bb7fd7ad6fd404154c09560d249ffe017f", load)

"""Reproduce the released letter readout on vLLM using the pinned Russian LoRA."""
import ast
import hashlib
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main(manifest, base, adapter, destination):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base)
    # Import only the upstream prompt constants, without loading its reference engine.
    code = ast.parse((Path(adapter) / "decide.py").read_text())
    constants = {n.targets[0].id:ast.literal_eval(n.value) for n in code.body if isinstance(n,ast.Assign)
                 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {"LETTERS","SYSTEM"}}
    letters = constants["LETTERS"]
    token_ids = [tok.encode(c,add_special_tokens=False) for c in letters]
    assert all(len(ids)==1 for ids in token_ids) and len({ids[0] for ids in token_ids}) == len(letters)
    cfg = json.loads((Path(adapter)/"adapter_config.json").read_text())
    engine = LLM(model=base,dtype="bfloat16",enable_lora=True,max_lora_rank=max(8,cfg["r"]),
                 max_model_len=32768,enforce_eager=True,max_num_seqs=8,max_logprobs=32,
                 limit_mm_per_prompt={"image":0,"video":0},enable_prefix_caching=False)
    lora = LoRARequest("ru-decision-4b",1,adapter)
    path = Path(manifest)
    (dest/"runtime.json").write_text(json.dumps(dict(manifest=hashlib.sha256(path.read_bytes()).hexdigest(),
                 base=Path(base).name,adapter=Path(adapter).name)))
    with path.open() as stream,(dest/"predictions.jsonl").open("w") as out:
        batch, prompts, sampling = [], [], []

        def flush():
            if not batch:
                return
            results = engine.generate(prompts,sampling,lora_request=lora,use_tqdm=False)
            for record,result in zip(batch,results,strict=True):
                allowed = [x[0] for x in token_ids[:len(record["labels"])]]
                dist = result.outputs[0].logprobs[0]
                assert set(allowed) <= set(dist)
                index = max(range(len(allowed)),key=lambda i:dist[allowed[i]].logprob)
                record["pred"] = record["labels"][index]
                out.write(json.dumps(record)+"\n")
            out.flush()
            batch.clear()
            prompts.clear()
            sampling.clear()

        for line in stream:
            row=json.loads(line)
            labels=row["labels"]
            rec=dict(id=row["id"],profile=row["profile"],gold=row["gold"],labels=labels)
            if len(labels)>len(letters):
                out.write(json.dumps(dict(rec,pred=None,reason="option limit"))+"\n")
                continue
            opts=[dict(label=c,description=d) for c,d in zip(letters,row["descriptions"])]
            user=json.dumps(dict(state=row["state"],question=row["instructions"],options=opts),ensure_ascii=False)
            msgs=[dict(role="system",content=constants["SYSTEM"]),dict(role="user",content=user)]
            text=tok.apply_chat_template(msgs,add_generation_prompt=True,enable_thinking=False,tokenize=False)
            ids=tok.encode(text,add_special_tokens=False)
            if len(ids)>=32768:
                out.write(json.dumps(dict(rec,pred=None,reason="context limit"))+"\n")
                continue
            prompts.append({"prompt_token_ids":ids})
            selected=[x[0] for x in token_ids[:len(labels)]]
            sampling.append(SamplingParams(temperature=0,max_tokens=1,logprob_token_ids=selected))
            batch.append(rec)
            if len(batch)==8:
                flush()
        flush()


if __name__=="__main__":
    main(*sys.argv[1:])

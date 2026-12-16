"""Reassemble per-candidate OOF scores and compute missing frozen validator scores on CPU."""

import json
import sys
import time
import zipfile
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

from avito_price.candidates import generate
from avito_price.data import NONE, load_dialogues
from avito_price.encoder_ranker import (
    encode_dialogue_candidates,
    load_tokenizer,
    score_encoded_groups,
)

root, out, control = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
start = time.monotonic()
torch.set_num_threads(6)
with zipfile.ZipFile(root / "B_stepik_final.zip") as z:
    assert (
        z.read("stage4_report.zip")
        == (root / "runs/stage4_received/stage4_report.zip").read_bytes()
    )
    for name in z.namelist():
        if name.startswith(("architecture/", "tokenizer/")) or name in (
            "B_validator.pt",
            "answer.csv",
            "test_scores.csv",
            "stage4_report.zip",
        ):
            z.extract(name, out)
with zipfile.ZipFile(out / "stage4_report.zip") as z:

    def get(n):
        return json.loads(z.read(n + ".json"))

    o, p, b = get("oof"), get("predictions"), get("B_validator_done")
    scores = [iter(get(f"fold{k}_done")["scores"]) for k in range(5)]
tr, va = [load_dialogues(root / "data" / name, True) for name in ("train.csv", "val.csv")]
controls = json.loads(control.read_text())
assert len(controls) == len(va)
tok = load_tokenizer(out / "tokenizer", None)
model = AutoModelForSequenceClassification.from_config(
    AutoConfig.from_pretrained(out / "architecture")
)
model.load_state_dict(torch.load(out / "B_validator.pt", map_location="cpu", weights_only=True))
model.eval()
assert b["scores"][-len(va) :] == p["scores"]["B_validator"]
cal = iter(b["scores"][: -len(va)])
rows, missing, refs = [], [], []
for j, (d, g) in enumerate(zip(tr + va, generate(tr + va, "extended"))):
    i = d.row_id
    if j < len(tr):
        f = o["fold"][i]
        es = [next(scores[f]) for _ in g]
        top = o["top"][i]
        v = next(cal) if f == 0 else None
    else:
        f = -1
        assert controls[i]["id"] == p["chat_id"][i] == d.chat_id
        es = controls[i]["e"]
        top = p["top"][i]
        v = p["scores"]["B_validator"][i]
    assert len(g) == len(es)
    rank = list(dict.fromkeys(g[k].text for k in sorted(range(len(g)), key=lambda k: -es[k])))[:8]
    assert (rank[0] if rank else NONE) == top
    opts = []
    for k, t in enumerate(rank):
        c = next(x for x in g if x.text == t)
        opts.append(
            dict(
                text=t,
                index=g.index(c),
                e=max(s for s, x in zip(es, g) if x.text == t),
                b=v if k == 0 else None,
            )
        )
        if v is not None and k > 0:
            refs.append(opts[-1])
            missing.append(encode_dialogue_candidates(d, [c], tok, 256)[0])
    rows.append(dict(id=d.chat_id, fold=f, options=opts))
assert next(cal, None) is None and all(next(it, None) is None for it in scores)
order = sorted(range(len(missing)), key=lambda i: len(missing[i]))
print("additional scores", len(order), flush=True)
values = score_encoded_groups(
    model, tok, [[missing[i] for i in order]], dict(batch_size=32, bf16=False), torch.device("cpu")
)[0]
for i, s in zip(order, values):
    refs[i]["b"] = s
(out / "ranked.json").write_text(json.dumps(rows, ensure_ascii=False))
print("seconds", time.monotonic() - start, flush=True)

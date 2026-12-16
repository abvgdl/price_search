"""Recompute the control pool with the deployed checkpoint, preserving both gates."""

import json
import sys
import time
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForSequenceClassification

from avito_price.candidates import generate
from avito_price.data import NONE, load_dialogues
from avito_price.dialogue_presence import dialogue_probabilities
from avito_price.encoder_ranker import load_tokenizer, score_ranker
from avito_price.metrics import exact_macro_f1
from avito_price.ranking import CatBoostScorer
from avito_price.stage4_store import digest

root, original, ckpt = map(Path, sys.argv[1:])
start = time.monotonic()
torch.set_num_threads(6)
ds = load_dialogues(root / "val.csv", True)
groups = generate(ds, "extended")
tok = load_tokenizer(str(ckpt), None)
net = AutoModelForSequenceClassification.from_pretrained(ckpt)
es = score_ranker(
    net, tok, ds, groups, dict(max_length=256, batch_size=32, bf16=False), torch.device("cpu")
)
cat = CatBoostScorer(
    dict(seller_context=True, iterations=450, depth=6, learning_rate=0.08, threads=4), 42
)
cat.model.load_model(str(root / "model.cbm"))
cs = cat.score(ds, groups)
ps = dialogue_probabilities(joblib.load(root / "dialogue_presence.joblib"), ds)
cloud = list(map(json.loads, original.read_text().splitlines()))
rows, a, b = [], [], []
for d, g, e, c, p, o in zip(ds, groups, es, cs, ps, cloud, strict=True):
    assert d.chat_id == o["chat_id"]
    rank = list(dict.fromkeys(x.text for _, x in sorted(zip(e, g), key=lambda t: -t[0])))
    top = rank[0] if rank else NONE
    local = max(c, default=0) * p >= 0.105
    a.append(top if local else NONE)
    b.append(top if o["emit"] else NONE)
    rows.append(dict(id=d.chat_id, e=e, c=c, p=p, cloud=o["emit"], local=bool(local), rank=rank))
m = dict(
    local=exact_macro_f1(ds, a),
    cloud=exact_macro_f1(ds, b),
    flips=sum(x != y for x, y in zip(a, b)),
    coverage=sum(d.target in r["rank"] for d, r in zip(ds, rows)),
    top8=sum(d.target in r["rank"][:8] for d, r in zip(ds, rows)),
    top1=sum(d.target in r["rank"][:1] for d, r in zip(ds, rows)),
    hashes={
        f.name: digest(f)
        for f in [
            ckpt / "model.safetensors",
            original,
            root / "model.cbm",
            root / "dialogue_presence.joblib",
            root / "val.csv",
        ]
    },
    seconds=time.monotonic() - start,
)
print(m)
(root / "control.json").write_text(json.dumps(rows, ensure_ascii=False))
(root / "control_metrics.json").write_text(json.dumps(m, indent=2))

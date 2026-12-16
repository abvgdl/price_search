"""Prepare private inputs from the local stage 3 run. Never include test."""

import csv
import json
import sys
import zipfile
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from avito_price.candidates import generate
from avito_price.data import NONE, load_dialogues
from avito_price.dialogue_presence import dialogue_probabilities, fit_dialogue_presence
from avito_price.metrics import exact_macro_f1
from avito_price.ranking import CatBoostScorer

root = Path(sys.argv[1])
run = root / "runs/encoder/e5_hybrid_f51c3b74/scoring"
val = load_dialogues(root / "data/val.csv", True)
reference = []
tops = map(json.loads, (run / "val_encoder_top.jsonl").read_text().splitlines())
gates = map(json.loads, (run / "val_local_gate.jsonl").read_text().splitlines())
cats = csv.DictReader((root / "runs/extended_catboost/val_predictions.csv").open())
for d, t, g, c in zip(val, tops, gates, cats, strict=True):
    assert d.chat_id == t["chat_id"] == g["chat_id"] == c["chat_id"]
    reference.append(
        [
            t["top"],
            t["top_score"] or 0,
            g["decision_score"] or 0,
            c["top_candidate"],
            float(c["top_score"] or 0),
        ]
    )
base = exact_macro_f1(val, [x[0] if x[2] >= 0.105 else NONE for x in reference])
print(base, flush=True)
assert abs(base["macro_f1"] - 0.8062288315660966) < 1e-8
train = load_dialogues(root / "data/train.csv", True)
groups = generate(train, "extended")
folds = [None] * len(train)
for k, (_, ids) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=42).split(
        train, [d.vertical + str(d.target != NONE) for d in train]
    )
):
    for i in ids:
        folds[i] = k
oof = [None] * len(train)
for k in range(5):
    print("Gate fold", k, flush=True)
    fit = [d for d, f in zip(train, folds) if f not in (0, k)]
    held = [d for d, f in zip(train, folds) if f == k]
    cat = CatBoostScorer(
        dict(seller_context=True, iterations=450, depth=6, learning_rate=0.08, threads=4), 42
    )
    cat.fit(fit, [groups[d.row_id] for d in fit])
    scores = cat.score(held, [groups[d.row_id] for d in held])
    model = fit_dialogue_presence(fit, dict(min_df=3, c=1.0), 42)
    for d, s, p in zip(held, scores, dialogue_probabilities(model, held)):
        best = max(s, default=0)
        text = groups[d.row_id][s.index(best)].text if s else ""
        oof[d.row_id] = [k, best * p, text, best]
with zipfile.ZipFile(root / "runs/delivery/stage4_inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in ["train.csv", "val.csv"]:
        z.write(root / "data" / name, name)
    z.writestr("scores.json", json.dumps([oof, reference]))

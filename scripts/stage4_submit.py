"""Combine frozen B scores, local C and fold-0 vertical cutoffs."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from stage4_mix import main

from avito_price.candidates import generate
from avito_price.data import NONE, load_dialogues, write_submission
from avito_price.dialogue_presence import dialogue_probabilities
from avito_price.ranking import CatBoostScorer, rank
from avito_price.stage4_store import digest


def submit(root, meta, features, cuts, results):
    saved = json.loads((root / "runs/stage4_received/stage4_mix.json").read_text())
    assert cuts == saved["thresholds"]["BC_vertical"]
    assert abs(results["BC_vertical"]["macro_f1"] - 0.837935) < 1e-6
    folder = root / "runs/stage4_bcd"
    folder.mkdir(exist_ok=True, parents=True)
    source = root / "runs/encoder/e5_hybrid_f51c3b74/scoring"
    gate = json.loads((source / "gate_source.json").read_text())
    for name in ["model", "presence"]:
        assert digest(root / gate[name]) == gate[name + "_sha256"]
    with zipfile.ZipFile(root / "B_stepik_final.zip") as z:
        assert z.testzip() is None
        assert (
            z.read("stage4_report.zip")
            == (root / "runs/stage4_received/stage4_report.zip").read_bytes()
        )
        assert z.read("test.csv") == (root / "data/test.csv").read_bytes()
        assert z.read("test_encoder_top.jsonl") == (source / "test_encoder_top.jsonl").read_bytes()
        assert (
            z.read("test_encoder_source.json") == (source / "test_encoder_source.json").read_bytes()
        )
        tops = list(map(json.loads, z.read("test_encoder_top.jsonl").decode().splitlines()))
        b = list(csv.DictReader(io.StringIO(z.read("test_scores.csv").decode())))
        original = list(csv.DictReader(io.StringIO(z.read("answer.csv").decode())))
    scorer = CatBoostScorer(
        dict(seller_context=True, iterations=450, depth=6, learning_rate=0.08, threads=4), 42
    )
    scorer.model.load_model(str(root / gate["model"]))
    presence = joblib.load(root / gate["presence"])

    def gate_features(ds, top):
        groups = generate(ds, "extended")
        ranked = rank(groups, scorer.score(ds, groups))
        pp = dialogue_probabilities(presence, ds)
        rows = []
        for d, g, r, t, p in zip(ds, groups, ranked, top, pp, strict=True):
            assert d.chat_id == t["chat_id"]
            assert (not g and t["top"] is None) or t["top"] in {x.text for x in g}
            score = r[0].score if r else 0
            rows.append(
                features(
                    d,
                    g,
                    t["top"] or NONE,
                    t["top_score"] or 0,
                    score * p,
                    r[0].candidate.text if r else "",
                    score,
                )
            )
        return rows

    val = load_dialogues(root / "data/val.csv", True)
    vt = list(map(json.loads, (source / "val_encoder_top.jsonl").read_text().splitlines()))
    vc = meta.predict_proba(gate_features(val, vt))[:, 1]
    with zipfile.ZipFile(root / "runs/stage4_received/stage4_report.zip") as z:
        vb = json.loads(z.read("predictions.json"))["scores"]["B_validator"]
    check = [
        t["top"] if t["top"] and (x + y) / 2 >= cuts[d.vertical] else NONE
        for t, x, y, d in zip(vt, vc, vb, val, strict=True)
    ]
    print(
        "val differences", sum(x != y for x, y in zip(check, saved["predictions"]["BC_vertical"]))
    )
    assert check == saved["predictions"]["BC_vertical"]
    ds = load_dialogues(root / "data/test.csv", False)
    assert len(ds) == 3349
    c = meta.predict_proba(gate_features(ds, tops))[:, 1]
    assert np.isfinite(c).all()
    answers = []
    for d, t, x, r, y in zip(ds, tops, b, original, c, strict=True):
        assert d.chat_id == x["chat_id"] == r["chat_id"]
        assert x["e5_top"] == (t["top"] or "")
        prob = float(x["probability"])
        assert 0 <= prob <= 1
        assert (
            (t["top"] if t["top"] and prob >= 0.36 else NONE)
            == r["target_price"]
            == x["target_price"]
        )
        answers.append(t["top"] if t["top"] and (prob + y) / 2 >= cuts[d.vertical] else NONE)
    write_submission(folder / "answer.csv", ds, answers)
    meta.save_model(str(folder / "meta_local.cbm"))
    info = dict(
        thresholds=cuts,
        val=results["BC_vertical"]["macro_f1"],
        rows=len(ds),
        prices=len(ds) - answers.count(NONE),
        none=answers.count(NONE),
        added=sum(r["target_price"] == NONE != a for r, a in zip(original, answers)),
        removed=sum(r["target_price"] != NONE == a for r, a in zip(original, answers)),
        sha256=digest(folder / "answer.csv"),
    )
    print(info)
    (folder / "submission.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    main(root, submit)

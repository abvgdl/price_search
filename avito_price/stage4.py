"""A100 stage 4. Fixed validation ranking, fold 0 for gate calibration only."""

import gc
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier
from transformers import AutoModelForSequenceClassification

from .candidates import generate
from .data import NONE, VERTICALS, load_dialogues
from .encoder_ranker import ROLES, encode_dialogue_candidates, load_tokenizer
from .metrics import exact_macro_f1
from .stage4_store import Store

MODEL = "intfloat/multilingual-e5-small"
REV = "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"
LENGTH = 256
BATCH = 32
DEVICE = "cuda"
RANK_EPOCHS = 10
GATE_EPOCHS = 5


def fit(store, job, tok, examples, epochs, scoring):
    done = store.read(job + "_done.json")
    if done:
        print("Уже готово", job)
        return done["scores"]
    torch.manual_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REV, use_safetensors=True, num_labels=2
    )
    model.resize_token_embeddings(len(tok), mean_resizing=False)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    history = []
    order = list(range(len(examples)))
    rng = random.Random(42)
    path = store.restore(job)
    if path:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, order = state["history"], state["order"]
        rng.setstate(state["shuffle"])
        torch.set_rng_state(state["cpu"])
        if DEVICE == "cuda":
            torch.cuda.set_rng_state(state["gpu"])
        del state
        print("Восстановлено", job, len(history))

    def forward(seqs, labels=None):
        batch = tok.pad({"input_ids": seqs}, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            return model(**batch, labels=labels)

    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        model.train()
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), BATCH):
            x, y = zip(*(examples[j] for j in order[i : i + BATCH]))
            opt.zero_grad(set_to_none=True)
            loss = forward(list(x), torch.tensor(y, device=DEVICE)).loss
            if not torch.isfinite(loss):
                raise ArithmeticError(job)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        history.append(dict(epoch=epoch, loss=total / len(order), seconds=time.monotonic() - start))
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            order=order,
            history=history,
            shuffle=rng.getstate(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state() if DEVICE == "cuda" else None,
        )
        store.checkpoint(job, epoch, lambda p: torch.save(state, p))
        print(job, history[-1], "сохранено, всего секунд", round(time.monotonic() - start, 1))
    model.eval()
    scores = []
    with torch.inference_mode():
        for i in range(0, len(scoring), BATCH):
            logits = forward(scoring[i : i + BATCH]).logits
            scores.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
    store.put(job + ".pt", lambda p: torch.save(model.state_dict(), p))
    store.save_json(job + "_done.json", dict(history=history, scores=scores))
    for suffix in [".json", "-0.pt", "-1.pt"]:
        (store.root / (job + suffix)).unlink(missing_ok=True)
    return scores


def choose(ds, tops, scores, per_vertical=False):
    cuts = {}
    for key in VERTICALS if per_vertical else ["all"]:
        ids = [i for i, d in enumerate(ds) if key == "all" or d.vertical == key]

        def quality(t):
            pred = [tops[i] if scores[i] >= t else NONE for i in ids]
            return exact_macro_f1([ds[i] for i in ids], pred)["macro_f1"]

        cuts[key] = max((i / 200 for i in range(201)), key=lambda t: (quality(t), -abs(t - 0.105)))
    return cuts


def bootstrap(ds, base, pred):
    rng = np.random.default_rng(42)
    delta = np.zeros(2000)
    for v in VERTICALS:
        ids = [i for i, d in enumerate(ds) if d.vertical == v]
        samples = rng.integers(len(ids), size=(len(delta), len(ids)))
        target = np.array([ds[i].target for i in ids])
        for sign, values in [(-1, base), (1, pred)]:
            p = np.array([values[i] for i in ids])
            correct = ((p == target) & (target != NONE))[samples].sum(1)
            den = ((p != NONE).astype(int) + (target != NONE))[samples].sum(1)
            delta += sign * 2 * correct / np.maximum(1, den) / len(VERTICALS)
    return np.quantile(delta, [0.025, 0.975]).tolist()


def report(store, val, tops, scores, cuts):
    predictions, metrics = {}, {}
    for name, probabilities in scores.items():
        thresholds = cuts[name]
        pred = [
            top if p >= thresholds.get(d.vertical, thresholds.get("all")) else NONE
            for d, top, p in zip(val, tops, probabilities, strict=True)
        ]
        predictions[name] = pred
        stats = exact_macro_f1(val, pred)
        base = predictions["stage3"]
        stats["delta_ci95"] = bootstrap(val, base, pred) if name != "stage3" else [0, 0]
        for v in VERTICALS:
            rows = [(d.target, a, b) for d, a, b in zip(val, base, pred) if d.vertical == v]
            stats["by_vertical"][v].update(
                false_prices=sum(t == NONE != b for t, a, b in rows),
                removed=sum(t == b == NONE != a for t, a, b in rows),
                added=sum(t == a == NONE != b for t, a, b in rows),
                lost=sum(t != NONE and a == t and b == NONE for t, a, b in rows),
                recovered=sum(t != NONE and b == t and a == NONE for t, a, b in rows),
            )
        metrics[name] = stats
        print(
            name,
            round(stats["macro_f1"], 5),
            {v: round(s["f1"], 4) for v, s in stats["by_vertical"].items()},
        )
    if abs(metrics["stage3"]["macro_f1"] - 0.8062288315660966) > 1e-8:
        raise ValueError("Stage 3 mismatch")
    old = store.read("metrics.json") or {}
    if len(old) > len(metrics):
        return
    store.save_json("metrics.json", metrics)
    store.save_json("thresholds.json", cuts)
    store.save_json(
        "predictions.json",
        dict(chat_id=[d.chat_id for d in val], top=tops, predictions=predictions, scores=scores),
    )

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for file in store.root.glob("*.json"):
                if file.name not in ("scores.json", "train.json"):
                    z.write(file, file.name)

    store.put("stage4_report.zip", pack)


def run(root):
    store = Store(root, "results")
    if store.read("complete.json"):
        print("Все эксперименты уже завершены", store.root)
        return
    store.save_json(
        "config.json",
        dict(
            model=MODEL,
            revision=REV,
            batch=BATCH,
            length=LENGTH,
            rank_epochs=RANK_EPOCHS,
            gate_epochs=GATE_EPOCHS,
            seed=42,
            calibration_fold=0,
            learning_rate=2e-5,
            torch=str(torch.__version__),
            baseline="f51c3b74",
        ),
    )
    train, val = [load_dialogues(root / n, True) for n in ("train.csv", "val.csv")]
    oof, ref = json.loads((root / "scores.json").read_text())
    assert len(oof) == len(train) and len(ref) == len(val)
    folds = [r[0] for r in oof]
    cal = [i for i, k in enumerate(folds) if k == 0]
    fit_ids = [i for i, k in enumerate(folds) if k != 0]
    held = [train[i] for i in cal]
    tops = [r[0] or NONE for r in ref]
    scores = {"stage3": [r[2] for r in ref]}
    cuts = {"stage3": {"all": 0.105}}
    report(store, val, tops, scores, cuts)
    tok = load_tokenizer(MODEL, REV)
    tok.save_pretrained(store.root / "tokenizer")
    groups = generate(train, "extended")
    vg = generate(val, "extended")
    seqs = [encode_dialogue_candidates(d, g, tok, LENGTH) for d, g in zip(train, groups)]
    best = [None] * len(train)
    conf = [0.0] * len(train)
    for k in range(5):
        ids = [i for i, f in enumerate(folds) if f == k]
        examples = []
        for i, f in enumerate(folds):
            if f in (0, k):
                continue
            labels = [int(c.text == train[i].target) for c in groups[i]]
            if any(labels) and not all(labels):
                examples.extend(zip(seqs[i], labels))
        values = fit(
            store, f"fold{k}", tok, examples, RANK_EPOCHS, [s for i in ids for s in seqs[i]]
        )
        offset = 0
        for i in ids:
            n = len(groups[i])
            if n:
                ps = values[offset : offset + n]
                best[i] = ps.index(max(ps))
                conf[i] = max(ps)
            offset += n
        assert offset == len(values)
        gc.collect()
        torch.cuda.empty_cache()
    train_top = [g[j].text if j is not None else NONE for g, j in zip(groups, best)]
    store.save_json("oof.json", dict(fold=folds, index=best, score=conf, top=train_top))
    cal_top = [train_top[i] for i in cal]
    gate = [oof[i][1] for i in cal]
    for name, separate in [("global", False), ("D_vertical", True)]:
        cuts[name] = choose(held, cal_top, gate, separate)
        scores[name] = scores["stage3"]
    report(store, val, tops, scores, cuts)

    def features(d, g, top, p, gate, cat_top, cat_score):
        return [
            p,
            gate,
            cat_score,
            gate / max(cat_score, 1e-9),
            int(top == cat_top),
            len(g),
            *[int(d.vertical == v) for v in VERTICALS],
        ]

    X = [features(d, groups[i], train_top[i], conf[i], *oof[i][1:]) for i, d in enumerate(train)]
    ids = [i for i in fit_ids if groups[i]]
    meta = CatBoostClassifier(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    meta.fit([X[i] for i in ids], [int(train_top[i] == train[i].target) for i in ids])
    store.put("meta.cbm", lambda p: meta.save_model(str(p)))
    cp = meta.predict_proba([X[i] for i in cal])[:, 1].tolist()
    cuts["C_meta"] = choose(held, cal_top, cp)
    scores["C_meta"] = meta.predict_proba(
        [features(d, g, t, *r[1:]) for d, g, t, r in zip(val, vg, tops, ref)]
    )[:, 1].tolist()
    report(store, val, tops, scores, cuts)

    def document(d):
        text = d.vertical + " " + " ".join(ROLES[m.side] + " " + m.text for m in d.messages)
        return tok.encode(text, truncation=True, max_length=LENGTH)

    def marked(d, g, t):
        if t == NONE:
            return document(d)
        c = next(c for c in g if c.text == t)
        return encode_dialogue_candidates(d, [c], tok, LENGTH)[0]

    for name in ["A_presence", "B_validator"]:
        if name == "A_presence":
            xs = [document(d) for d in train]
            ys = [int(d.target != NONE) for d in train]
            vs = [document(d) for d in val]
            ids = fit_ids
        else:
            xs = [marked(d, g, t) for d, g, t in zip(train, groups, train_top)]
            ys = [int(t == d.target and t != NONE) for t, d in zip(train_top, train)]
            vs = [marked(d, g, t) for d, g, t in zip(val, vg, tops)]
            ids = [i for i in fit_ids if groups[i]]
        probs = fit(
            store, name, tok, [(xs[i], ys[i]) for i in ids], GATE_EPOCHS, [xs[i] for i in cal] + vs
        )
        cuts[name] = choose(held, cal_top, probs[: len(cal)])
        scores[name] = probs[len(cal) :]
        report(store, val, tops, scores, cuts)
    store.save_json("complete.json", dict(finished=time.time()))
    print("Готово", store.root / "stage4_report.zip")


if __name__ == "__main__":
    run(Path(sys.argv[1]))

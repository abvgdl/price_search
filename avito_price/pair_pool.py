from dataclasses import asdict

from .candidates import Candidate, generate, numeric_spans, word_spans
from .data import NONE
from .encoder_ranker import encode_dialogue_candidates, load_tokenizer
from .pair_io import batches, group, read
from .ranking import CatBoostScorer, candidate_features


def extend(d, base, extra):
    result = {(x.message_index, x.start, x.end): x for x in base}
    for r in extra:
        i, a, b = r["message_index"], r["start"], r["end"]
        text = d.messages[i].text[a:b]
        assert not d.messages[i].side and text == r["text"]
        value = next(
            (
                v
                for fn in (numeric_spans, word_spans)
                for s, t, v, _ in fn(text)
                if s == 0 and t == len(text)
            ),
            None,
        )
        result.setdefault((i, a, b), Candidate(d.row_id, d.chat_id, i, a, b, text, value, "qa"))
    return list(result.values())


def e5(root, ds, groups, cfg):
    import torch
    from transformers import AutoModelForSequenceClassification

    tok = load_tokenizer(root / "checkpoint", None)
    inputs = [encode_dialogue_candidates(d, g, tok, 256) for d, g in zip(ds, groups)]
    model = None

    @torch.inference_mode()
    def forward(rows):
        nonlocal model
        if model is None:
            model = (
                AutoModelForSequenceClassification.from_pretrained(root / "checkpoint")
                .cuda()
                .eval()
            )
        b = tok.pad({"input_ids": rows}, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**b).logits.float().softmax(-1)[:, 1].tolist()

    values = iter(
        batches(
            root / "e5.db",
            "f51c3b74",
            [(x, len(x), x) for items in inputs for x in items],
            cfg["batch"] * 2,
            forward,
        )
    )
    return [[next(values) for _ in g] for g in groups]


def build(root, ds, cfg, extras):
    raw = generate(ds, "extended")
    groups = [
        extend(d, g if cfg["regex"] else [], q) for d, g, q in zip(ds, raw, extras, strict=True)
    ]
    val = cfg["split"] != "test" and not cfg.get("fresh", False)
    control = read(root / "control.json") if val else None
    if cfg["cat"]:
        model = CatBoostScorer(
            dict(seller_context=True, iterations=450, depth=6, learning_rate=0.08, threads=4), 42
        )
        model.model.load_model(str(root / "model.cbm"))
        cs = model.score(ds, groups)
        oldcs = model.score(ds, raw) if not val else None
    else:
        cs = [[0.0] * len(g) for g in groups]
    if cfg["presence"] and not val:
        import joblib

        from .dialogue_presence import dialogue_probabilities

        probs = dialogue_probabilities(joblib.load(root / "dialogue_presence.joblib"), ds)
    todo = [g[len(r) :] if val and cfg["regex"] else g for r, g in zip(raw, groups)]
    new_scores = e5(root, ds, todo, cfg) if cfg["e5"] and any(todo) else [[] for _ in groups]
    out = []
    for j, (d, g, q, c, base, extra) in enumerate(zip(ds, groups, extras, cs, raw, new_scores)):
        saved = control[d.row_id] if val else {}
        if val:
            assert saved["id"] == d.chat_id and len(saved["e"]) == len(base)
        p = (saved["p"] if val else float(probs[j])) if cfg["presence"] else 1.0
        old = saved["c"] if val else oldcs[j] if cfg["cat"] else []
        emit = (
            max(old, default=0.0) * p >= cfg["threshold"] if cfg["cat"] else p >= cfg["threshold"]
        )
        es = (saved["e"] if val and cfg["regex"] else []) + extra if cfg["e5"] else [0.0] * len(g)
        qa = {(x["message_index"], x["start"], x["end"]): x for x in q}
        features = candidate_features(d, g, True)
        rows = {}
        for x, f, s, t in zip(g, features, es, c, strict=True):
            z = qa.get((x.message_index, x.start, x.end))
            r = rows.setdefault(
                x.text,
                dict(
                    text=x.text,
                    original_text=x.text,
                    source=[],
                    normalized_value=x.value,
                    mentions=[],
                    e5_score=0.0,
                    catboost_score=0.0,
                    roberta_score=None,
                    chat_id=d.chat_id,
                ),
            )
            for source, yes in [("regex", x.kind != "qa"), ("qa", z is not None)]:
                if yes and source not in r["source"]:
                    r["source"].append(source)
            r["mentions"].append(
                dict(**asdict(x), regex_features=f, qa=z, e5_score=s, catboost_score=t)
            )
            if s >= r["e5_score"]:
                r.update(message_index=x.message_index, start=x.start, end=x.end, e5_score=s)
            r["catboost_score"] = max(r["catboost_score"], t)
            if z:
                r["roberta_score"] = max(
                    z["score"], r["roberta_score"] if r["roberta_score"] is not None else -1e9
                )
        pool = sorted(rows.values(), key=lambda x: -x["e5_score"])
        first = [x["text"] for x in pool]
        qa_order = list(dict.fromkeys(x["text"] for x in q))
        keep = qa_order[: cfg["reserve_qa"]]
        top = list(dict.fromkeys(keep + first))[: cfg["k"]]
        oldrank = (
            saved["rank"]
            if val
            else sorted(
                dict.fromkeys(x.text for x in base),
                key=lambda t: -max([v for x, v in zip(base, es) if x.text == t] or [0]),
            )
        )
        if not cfg["e5"] or not cfg["regex"]:
            oldrank = first
        catrank = [x["text"] for x in sorted(pool, key=lambda x: -x["catboost_score"])]
        oldcat = list(dict.fromkeys(x.text for x, v in sorted(zip(base, old), key=lambda a: -a[1])))
        out.append(
            dict(
                id=d.chat_id,
                group=group(d),
                v=d.vertical,
                target=d.target,
                p=p,
                emit=bool(emit),
                cloud=saved.get("cloud"),
                pool=pool,
                opts=[NONE] + top,
                regex=oldrank,
                qa=qa_order,
                cat=catrank,
                rawcat=oldcat,
                gate=max(c, default=0.0) * p,
                rawgate=max(old, default=0.0) * p,
            )
        )
    return out

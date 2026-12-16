"""One isolated process per stage. Test reads are restricted to locked policies."""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit

from .budget_eval import apply_rule, evaluate, matrix, ranking
from .candidates import Candidate, generate
from .data import NONE, load_dialogues, write_submission
from .metrics import exact_macro_f1
from .pair_io import group, read, save
from .stage4_store import digest


def partition(train, val):
    seen = {group(d) for d in val}
    result = {k: [] for k in ("meta", "cal", "fit", "dev", "O0", "O1", "O2", "excluded")}
    for i, d in enumerate(train):
        h = group(d)
        bucket = int(h[8:16], 16) % 10
        if h in seen:
            part = "excluded"
        elif bucket < 2:
            part = "meta" if bucket == 0 else "cal"
        else:
            part = "dev" if int(h[:8], 16) % 10 == 0 else "fit"
            result["O" + str(int(h[16:24], 16) % 3)].append(i)
        result[part].append(i)
    return result


def pack(ds, all_qa, main):
    raw = generate(ds, "extended")
    rows, groups = [], []
    for i, (d, g) in enumerate(zip(ds, raw)):
        by_text = {}
        for c in g:
            by_text.setdefault(c.text, c)
        qa = {}
        for name, values in all_qa.items():
            spans = {}
            for r in values[i]:
                t, j, a, b = (r[k] for k in ("text", "message_index", "start", "end"))
                msg = d.messages[j]
                if msg.side or not t or msg.text[a:b] != t:
                    raise ValueError(f"Bad buyer slice in {d.chat_id}")
                if t != NONE and (t not in spans or r["score"] > spans[t]["score"]):
                    spans[t] = r
            qa[name] = spans
        order = list(dict.fromkeys([*qa[main], *by_text, *(t for q in qa.values() for t in q)]))[:8]
        candidates, row = [], []
        for t in order:
            c = by_text.get(t)
            origin = qa[main].get(t)
            if origin or c is None:
                s = origin or next(q[t] for q in qa.values() if t in q)
                c = Candidate(
                    d.row_id, d.chat_id, s["message_index"], s["start"], s["end"], t, None, "qa"
                )
            candidates.append(c)
            row.append(
                dict(
                    text=t,
                    index=len(row),
                    regex=t in by_text,
                    qa=t in qa[main],
                    message_index=c.message_index,
                    start=c.start,
                    end=c.end,
                    scores={
                        n: float(expit(q[t]["score"])) if t in q else 0.0 for n, q in qa.items()
                    },
                )
            )
        rows.append(row)
        groups.append(candidates)
    return rows, groups


def q_scores(rows, names):
    return {k: [[c["scores"][k] for c in r] for r in rows] for k in names}


def base_data(folder):
    inp = folder / "inputs"
    train, val = (load_dialogues(inp / (k + ".csv"), True) for k in ("train", "val"))
    idx = read(folder / "split.json")
    held = [train[i] for i in idx["meta"] + idx["cal"]] + val
    return train, val, idx, held


def control(folder):
    inp = folder / "inputs"
    tr, va = (load_dialogues(inp / (k + ".csv"), True) for k in ("train", "val"))
    split = partition(tr, va)
    save(folder / "split.json", split)
    q = read(inp / "Q0_val.json")
    assert len(va) == len(q)
    pack(va, dict(Q0=q), "Q0")
    pred = direct(q)
    m = exact_macro_f1(va, pred)
    if abs(m["macro_f1"] - 0.8825524036821519) > 1e-8:
        raise ValueError("Q0 replay mismatch")
    save(
        folder / "control.json",
        dict(
            metrics=m,
            sizes={k: len(v) for k, v in split.items()},
            ids=[d.chat_id for d in va],
            answers=pred,
        ),
    )
    print("Q0", m["macro_f1"], {k: len(v) for k, v in split.items()})


def direct(q):
    return [
        max(g, key=lambda r: r["score"])["text"] if g and max(r["score"] for r in g) > 0 else NONE
        for g in q
    ]


def smoke(folder):
    import torch

    from .budget_models import restore, score

    ds = load_dialogues(folder / "inputs/val.csv", True)[:32]
    rows, g = pack(ds, {"Q0": read(folder / "inputs/Q0_val.json")[:32]}, "Q0")
    spec, tok, net = restore(folder, "R0")
    values = score(ds, [dict(options=r) for r in rows], g, spec, tok, net)
    assert all(len(v) == len(r) and np.isfinite(v).all() for v, r in zip(values, rows))
    print(
        "GPU smoke",
        len(ds),
        torch.cuda.get_device_name(),
        torch.cuda.max_memory_allocated() / 2**30,
    )


def qa_phase(folder, name, deadline):
    from .budget_models import extract, fit, specification

    train, va, idx, held = base_data(folder)
    spec = specification(name)
    if name.startswith("O"):
        main = read(folder / "pool_policy.json")["main"]
        info = read(folder / "models" / main / "trained.json")
        spec.update(lr=info["spec"]["lr"], epochs=min(3, info["epochs"]))
        ids = idx[name]
        omit = set(ids)
        infer = [train[i] for i in ids]
    else:
        omit = set()
        infer = held
    fit_ids, dev_ids = [[i for i in idx[k] if i not in omit] for k in ("fit", "dev")]
    tok, net = fit(folder, spec, train, None, None, fit_ids, dev_ids, deadline)
    spans = extract(folder, infer, spec, tok, net)
    save(folder / (name + ".json"), spans)


def freeze_pool(folder):
    names = [k for k in ("Q1", "Q2") if (folder / (k + ".json")).exists()]
    if not names:
        raise RuntimeError("No trained QA")
    main = min(names, key=lambda k: read(folder / "models" / k / "trained.json")["loss"])
    save(folder / "pool_policy.json", dict(main=main, qa=names))
    print("QA по dev loss", main)


def pools(folder, train, idx, held, training):
    config = read(folder / "pool_policy.json")
    main = config["main"]
    qa = {k: read(folder / (k + ".json")) for k in config["qa"]}
    held_rows, held_groups = pack(held, qa, main)
    if not training:
        return held_rows, held_groups
    oof = [[] for _ in train]
    for k in ("O0", "O1", "O2"):
        for i, g in zip(idx[k], read(folder / (k + ".json")), strict=True):
            oof[i] = g
    train_rows, train_groups = pack(train, {main: oof}, main)
    return train_rows + held_rows, train_groups + held_groups


def presence(folder, train, idx, held):
    from .dialogue_presence import dialogue_probabilities, fit_dialogue_presence

    model = fit_dialogue_presence([train[i] for i in idx["fit"]], dict(c=1.0, min_df=2), 42)
    joblib.dump(model, folder / "P1.joblib")
    return dialogue_probabilities(model, held).tolist()


def model_phase(folder, name, deadline):
    from .budget_models import fit, restore, score, specification

    train, va, idx, held = base_data(folder)
    if name == "P1":
        values = presence(folder, train, idx, held)
    else:
        spec = specification(name)
        frozen = name in ("R0", "V0")
        if name.startswith("P"):
            rows, groups = None, None
        else:
            data, g = pools(folder, train, idx, held, not frozen)
            rows, groups = [dict(options=r) for r in data], g
        if frozen:
            # Original models saw train. Use them only for val diagnostics.
            spec, tok, net = restore(folder, name)
            rows, groups = rows[-len(va) :], groups[-len(va) :]
        else:
            tok, net = fit(folder, spec, train, rows, groups, idx["fit"], idx["dev"], deadline)
            if rows is not None:
                rows, groups = rows[len(train) :], groups[len(train) :]
        values = score(va if frozen else held, rows, groups, spec, tok, net)
    save(folder / (name + "_scores.json"), values)


def finalize(folder, deadline):
    if (folder / "selection.json").exists():
        return
    if not (folder / "pool_policy.json").exists():
        save(folder / "selection.json", dict(primary="Q0", qa="Q0", leader="Q0"))
        return
    train, va, idx, held = base_data(folder)
    rows, _ = pools(folder, train, idx, held, False)
    scores = q_scores(rows, read(folder / "pool_policy.json")["qa"])
    controls = {}
    for name in read(folder / "pool_policy.json")["qa"]:
        controls[name + "_direct"] = exact_macro_f1(
            va, direct(read(folder / (name + ".json"))[-len(va) :])
        )
    for path in sorted(folder.glob("*_scores.json")):
        name = path.name.split("_")[0]
        if name in ("R0", "V0"):
            a = matrix(read(path), len(va))
            mask = np.arange(8)[None, :] < np.array([len(r) for r in rows[-len(va) :]])[:, None]
            controls[name] = ranking(va, rows[-len(va) :], mask, a)
        else:
            scores[name] = read(path)
    save(folder / "frozen.json", controls)
    save(folder / "val_pool.json", rows[-len(va) :])
    m = len(idx["meta"])
    h = m + len(idx["cal"])
    evaluate(
        folder,
        held,
        rows,
        scores,
        list(range(m)),
        list(range(m, h)),
        list(range(h, len(held))),
        deadline,
    )


def export_answer(folder, role):
    # This is the only inference path that reads test.
    policy = read(folder / "selection.json")
    name = policy[role]
    ds = load_dialogues(folder / "inputs/test.csv", False)
    filename = {"qa": "answer_qa.csv", "primary": "answer.csv", "leader": "answer_best_val.csv"}[
        role
    ]
    if name == "Q0":
        answers = direct(read(folder / "inputs/Q0_test.json"))
    else:
        from .budget_models import extract, release, restore, score

        rule = read(folder / "rules.json")[name]
        plan = read(folder / "pool_policy.json")
        cache = folder / "inference"
        cache.mkdir(exist_ok=True)
        qa = {}
        for k in plan["qa"]:
            path = cache / (k + ".json")
            if not path.exists():
                spec, tok, net = restore(folder, k)
                save(path, extract(folder, ds, spec, tok, net))
                del net, tok
                release()
            qa[k] = read(path)
        rows, groups = pack(ds, qa, plan["main"])
        scores = q_scores(rows, plan["qa"])
        for k in rule["names"] + [rule["presence"]]:
            if k is None or k in scores:
                continue
            path = cache / (k + ".json")
            if not path.exists():
                if k == "P1":
                    from .dialogue_presence import dialogue_probabilities

                    values = dialogue_probabilities(joblib.load(folder / "P1.joblib"), ds).tolist()
                else:
                    spec, tok, net = restore(folder, k)
                    values = score(ds, [dict(options=r) for r in rows], groups, spec, tok, net)
                    del net, tok
                    release()
                save(path, values)
            scores[k] = read(path)
        answers = apply_rule(folder, ds, rows, scores, rule)
    assert len(ds) == 3349
    tmp = folder / (filename + ".tmp")
    write_submission(tmp, ds, answers)
    tmp.replace(folder / filename)
    info = dict(
        model=name,
        rows=len(ds),
        prices=sum(x != NONE for x in answers),
        sha256=digest(folder / filename),
    )
    save(folder / (role + "_submission.json"), info)
    print(filename, info)


def run(folder, name, deadline):
    if name == "control":
        control(folder)
    elif name == "smoke":
        smoke(folder)
    elif name == "pool":
        freeze_pool(folder)
    elif name == "finalize":
        finalize(folder, deadline)
    elif name in ("qa", "primary", "leader"):
        export_answer(folder, name)
    elif name.startswith(("Q", "O")):
        qa_phase(folder, name, deadline)
    else:
        model_phase(folder, name, deadline)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("name")
    p.add_argument("deadline", type=float)
    args = p.parse_args()
    start = time.monotonic()
    run(args.folder, args.name, args.deadline)
    import sys

    torch = sys.modules.get("torch")
    save(
        args.folder / ("done_" + args.name + ".json"),
        dict(
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30
            if torch and torch.cuda.is_available()
            else 0,
        ),
    )

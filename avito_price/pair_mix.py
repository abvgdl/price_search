"""CPU-only, grouped outer predictions and inner model choice."""

from itertools import product

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .data import NONE, VERTICALS
from .pair_io import group, read, save


def sources(folder, pool, cfg):
    n = len(pool)
    ps, raw = {}, {}
    for model in ("qwen", "tlite"):
        if not cfg[model]["enabled"]:
            continue
        for shot in cfg["shots"]:
            name = model + "_" + shot
            pred = read(folder / (name + ".json"))
            ps[name] = np.zeros((n, 9))
            raw[name] = np.zeros((n, 9))
            if len(pool) != len(pred):
                raise ValueError("Decoder score count differs from pool size")
            for i, (r, o) in enumerate(zip(pool, pred)):
                assert r["id"] == o["id"] and r["opts"] == o["options"]
                ps[name][i, : len(o["p"])] = o["p"]
                raw[name][i, : len(o["p"])] = o["logits"][0]
    for name in ["e5", "cat", "qa", "presence"]:
        if not (cfg["qa"]["enabled"] and cfg["variant"] == "full" if name == "qa" else cfg[name]):
            continue
        p = ps[name] = np.zeros((n, 9))
        x = raw[name] = np.zeros((n, 9))
        for i, r in enumerate(pool):
            rows = {c["text"]: c for c in r["pool"]}
            k = len(r["opts"]) - 1
            if not k:
                p[i, 0] = 1.0
                continue
            opts = [rows[t] for t in r["opts"][1:]]
            prior = r["p"] if cfg["presence"] else 0.5
            if name == "qa":
                logits = [
                    c["roberta_score"] if c["roberta_score"] is not None else -20.0 for c in opts
                ]
                x[i, 1 : k + 1] = logits
                p[i, : k + 1] = softmax([0.0] + logits)
                continue
            if name == "presence":
                values = np.ones(k)
            else:
                values = np.array(
                    [c[name + ("_score" if name == "e5" else "boost_score")] for c in opts]
                )
            x[i, 1 : k + 1] = values
            x[i, 0] = 1 - prior
            p[i, 0] = 1 - prior
            p[i, 1 : k + 1] = prior * (values + 1e-10) / (values.sum() + 1e-10 * k)
    for p in ps.values():
        assert np.allclose(p.sum(1), 1) and np.min(p) >= 0
    return ps, raw


def logp(p):
    return np.where(p > 0, np.log(np.maximum(1e-30, p)), -1e5)


def calibration(p, y):
    idx = np.flatnonzero(y >= 0)
    if not len(idx):
        return {}
    a, b = p[idx], y[idx]
    conf, hit = a.max(1), a.argmax(1) == b
    gaps = np.bincount(np.minimum((conf * 10).astype(int), 9), weights=conf - hit)
    return dict(
        n=len(idx),
        nll=float(-logp(a)[np.arange(len(a)), b].mean()),
        brier=float(np.square(a - np.eye(9)[b]).sum(1).mean()),
        ece=float(abs(gaps).sum() / len(idx)),
    )


def features(pool, ps, raw, names, mask):
    cols = []

    def add(x):
        cols.append(np.broadcast_to(x, mask.shape)[mask])

    add(np.arange(9) == 0)
    add(mask.sum(1)[:, None] - 1)
    for v in VERTICALS:
        add(np.array([r["v"] == v for r in pool])[:, None])
    if "qa" in names:
        for src in ["regex", "qa"]:
            arr = np.zeros(mask.shape)
            for i, r in enumerate(pool):
                mapping = {c["text"]: c["source"] for c in r["pool"]}
                for j, t in enumerate(r["opts"][1:], 1):
                    arr[i, j] = src in mapping[t]
            add(arr)
    votes = np.zeros(mask.shape)
    for name in names:
        p = ps[name]
        add(p)
        add(raw[name])
        add((-p).argsort(1).argsort(1))
        s = np.sort(p, axis=1)
        add((s[:, -1] - s[:, -2])[:, None])
        add(-(p * logp(p)).sum(1)[:, None])
        votes += np.eye(9)[p.argmax(1)]
    add(votes)
    add(votes.max(1)[:, None])
    return np.column_stack(cols)


def combos(ps):
    if len(ps) > 1 and not any("_" in n for n in ps):
        yield tuple(ps)
        return
    for shot in ("zero", "few"):
        names = [name for name in ps if name.endswith("_" + shot)]
        if not names:
            continue
        yield tuple(names)
        for k in ("e5", "cat", "qa", "presence"):
            if k in ps:
                names.append(k)
                yield tuple(names)


def dist(p, w, method):
    if method in ("A0", "A1"):
        return sum(a * b for a, b in zip(w, p))
    return softmax(sum(a * logp(b) for a, b in zip(w, p)), axis=1)


def stack_predict(model, x, mask):
    p = np.zeros(mask.shape)
    p[mask] = model.predict_proba(x)[:, 1]
    return p / np.maximum(p.sum(1, keepdims=True), 1e-20)


def experiment(folder, pool, train, cfg, selected=None):
    from catboost import CatBoostClassifier

    ps, raw = sources(folder, pool, cfg)
    mask = np.arange(9)[None, :] < np.array([len(r["opts"]) for r in pool])[:, None]
    y = np.array([r["opts"].index(r["target"]) if r["target"] in r["opts"] else -1 for r in pool])
    vert = np.array([VERTICALS.index(r["v"]) for r in pool])

    def f1(p, idx):
        k = p.argmax(1)
        v, t = vert[idx], y[idx]
        den = np.bincount(v, (t != 0).astype(float) + (k != 0), minlength=4)
        return (2 * np.bincount(v, (k == t) & (k != 0), minlength=4) / np.maximum(den, 1)).mean()

    def unpack(p):
        return [r["opts"][j] for r, j in zip(pool, p.argmax(1))]

    pred = {n: unpack(p) for n, p in ps.items()}
    if selected and selected in pred:
        return pred
    opt = cfg["ensemble"]
    idx = np.arange(len(y))
    if not selected:
        seen = {group(d) for d in train}
        valid = np.array([r["group"] not in seen for r in pool])
        sp = StratifiedGroupKFold(opt["folds"], shuffle=True, random_state=cfg["seed"])
        parts = [test for _, test in sp.split(idx, vert * 2 + (y != 0), [r["group"] for r in pool])]
        splits = []
        for j, test in enumerate(parts):
            cal = parts[(j + 1) % len(parts)]
            fit = np.setdiff1d(idx, np.r_[test, cal])
            splits.append((fit[valid[fit]], cal[valid[cal]], test))
        save(
            folder / "folds.json",
            dict(outer=[x.tolist() for x in parts], excluded=np.where(~valid)[0].tolist()),
        )
    summary = {k: calibration(p, y) for k, p in ps.items()}
    if not selected:
        for name, p in ps.items():
            calibrated = np.zeros_like(p)
            temps = []
            for fit, cal, test in splits:
                tr = np.r_[fit, cal]
                t = minimize_scalar(
                    lambda t: calibration(softmax(logp(p[tr]) / t, axis=1), y[tr])["nll"],
                    bounds=opt["temperatures"],
                    method="bounded",
                ).x
                calibrated[test] = softmax(logp(p[test]) / t, axis=1)
                temps.append(float(t))
            summary[name]["scaled"] = dict(**calibration(calibrated, y), temperatures=temps)
    specs = list(dict.fromkeys(combos(ps)))
    methods = opt["methods"]
    if not selected and specs:
        specs += [
            tuple(n for n in names if n != drop)
            for names in list(specs)
            if len(names) == max(map(len, specs))
            for drop in names
        ]
        specs = list(dict.fromkeys(x for x in specs if len(x) > 1))
    if selected:
        specs = [tuple(selected.split(":")[1].split("+"))]
        methods = [selected.split(":")[0]]
    for names in tqdm(specs, desc="CPU ensembles"):
        probs = [ps[n] for n in names]
        K = len(names)
        equal = [1 / K] * K
        x = None
        for method in methods:
            tag = method + ":" + ("+".join(names))
            cache = folder / (tag + ".npz")
            if not selected and cache.exists() and (folder / "calibration.json").exists():
                previous = read(folder / "calibration.json")
                if tag in previous and (folder / (tag + ".joblib")).exists():
                    summary[tag] = previous[tag]
                    pred[tag] = unpack(np.load(cache)["p"])
                    continue
            if method in ("A4", "A5") and x is None:
                x = features(pool, ps, raw, names, mask)
                ids = np.where(mask)[0]
                lab = (np.where(mask)[1] == y[ids]).astype(int)
            if selected:
                obj = joblib.load(folder.parent.parent / "val" / folder.name / (tag + ".joblib"))
                if method in ("A4", "A5"):
                    pred[tag] = unpack(stack_predict(obj, x, mask))
                else:
                    pred[tag] = unpack(
                        dist(
                            [softmax(logp(p) / t, axis=1) for p, t in zip(probs, obj["T"])],
                            obj["weights"],
                            method,
                        )
                    )
                continue
            out = np.zeros(mask.shape)
            settings = []
            for fit, cal, test in splits + [(splits[0][0], splits[0][1], None)]:
                final = test is None
                tr = np.r_[fit, cal]
                if final:
                    tr = idx[valid]
                if method in ("A4", "A5"):
                    rows = np.isin(ids, tr)
                    if method == "A4":
                        model = make_pipeline(
                            StandardScaler(), LogisticRegression(C=opt["logistic_c"], max_iter=800)
                        )
                    else:

                        def make(params, it):
                            dep, lr, l2 = params
                            return CatBoostClassifier(
                                iterations=it,
                                depth=dep,
                                learning_rate=lr,
                                l2_leaf_reg=l2,
                                verbose=False,
                                allow_writing_files=False,
                                thread_count=4,
                                random_seed=cfg["seed"],
                            )

                        if final:
                            params, it = max(
                                settings, key=lambda a: sum(b[0] == a[0] for b in settings)
                            )
                        else:
                            best = -1.0
                            a, b = np.isin(ids, fit), np.isin(ids, cal)
                            for q in product(opt["depth"], opt["lr"], opt["l2"]):
                                tmp = make(q, opt["iterations"])
                                tmp.fit(
                                    x[a],
                                    lab[a],
                                    eval_set=(x[b], lab[b]),
                                    early_stopping_rounds=opt["patience"],
                                )
                                score = f1(stack_predict(tmp, x, mask)[cal], cal)
                                if score > best:
                                    best, params, it = score, q, tmp.tree_count_
                            settings.append((params, it))
                        model = make(params, it)
                    model.fit(x[rows], lab[rows])
                    if final:
                        obj = model
                    else:
                        out[test] = stack_predict(model, x, mask)[test]
                else:
                    T = [1.0] * K
                    if method == "A3":
                        T = [
                            float(
                                minimize_scalar(
                                    lambda t: calibration(softmax(logp(p[tr]) / t, axis=1), y[tr])[
                                        "nll"
                                    ],
                                    bounds=opt["temperatures"],
                                    method="bounded",
                                ).x
                            )
                            for p in probs
                        ]
                    values = [softmax(logp(p) / t, axis=1) for p, t in zip(probs, T)]
                    weights = [equal]
                    if method != "A0":
                        weights.extend(
                            [
                                [w if j == i else (1 - w) / (K - 1) for j in range(K)]
                                for i in range(K)
                                for w in opt["weights"]
                            ]
                        )
                    w = max(weights, key=lambda v: f1(dist([p[tr] for p in values], v, method), tr))
                    obj = dict(T=T, weights=w)
                    if not final:
                        settings.append(obj)
                        out[test] = dist([p[test] for p in values], w, method)
            joblib.dump(obj, folder / (tag + ".joblib"))
            pred[tag] = unpack(out)
            summary[tag] = dict(**calibration(out, y), inner=settings)
            np.savez_compressed(folder / (tag + ".npz"), p=out)
            prev = (
                read(folder / "calibration.json") if (folder / "calibration.json").exists() else {}
            )
            save(folder / "calibration.json", {**prev, **summary})
    return pred


def refit_cat(pool, folder, train, cfg, inference=False):
    """Second-level candidate scoring restricted to grouped held-out base predictions."""
    from catboost import CatBoostClassifier

    features, ids, labels = [], [], []
    for i, r in enumerate(pool):
        items = r["pool"]
        margins = [x["e5_score"] for x in items] + [0.0, 0.0]
        amounts = [max(0.0, x["normalized_value"] or 0.0) for x in items]
        for j, c in enumerate(items):
            raw = c["mentions"][0]["regex_features"]
            features.append(
                [
                    c["catboost_score"],
                    c["e5_score"],
                    c["roberta_score"] if c["roberta_score"] is not None else -50.0,
                    int("regex" in c["source"]),
                    int("qa" in c["source"]),
                    len(c["source"]),
                    j,
                    margins[0] - margins[1],
                    len(items),
                    amounts[j] / max(1.0, max(amounts)),
                    r["p"],
                    raw["candidate_position"],
                    raw["buyer_messages_after"],
                    len(c["mentions"]),
                    *[
                        float(v)
                        for k, v in sorted(raw.items())
                        if "seller" in k and isinstance(v, (int, float))
                    ],
                    *[int(r["v"] == v) for v in VERTICALS],
                ]
            )
            ids.append(i)
            labels.append(int(c["text"] == r["target"]))
    x, idx, y = np.array(features), np.array(ids), np.array(labels)
    model = CatBoostClassifier(
        depth=4,
        iterations=160,
        learning_rate=0.05,
        random_seed=cfg["seed"],
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    if inference:
        model.load_model(str(folder.parent.parent / "val" / folder.name / "refit.cbm"))
        scores = model.predict_proba(x)[:, 1]
    else:
        seen = {group(d) for d in train}
        valid = np.array([pool[i]["group"] not in seen for i in idx])
        scores = np.zeros(len(idx))
        cv = StratifiedGroupKFold(cfg["ensemble"]["folds"], shuffle=True, random_state=cfg["seed"])
        for _, test in cv.split(
            pool, [r["v"] + str(r["target"] != NONE) for r in pool], [r["group"] for r in pool]
        ):
            b = np.isin(idx, test)
            a = valid & ~b
            model.fit(x[a], y[a])
            scores[b] = model.predict_proba(x[b])[:, 1]
        model.fit(x[valid], y[valid])
        model.save_model(str(folder / "refit.cbm"))
    save(folder / "refit.json", scores.tolist())
    result = []
    pos = 0
    for r in pool:
        n = len(r["pool"])
        values = scores[pos : pos + n]
        pos += n
        result.append(r["pool"][values.argmax()]["text"] if n and values.max() >= 0.5 else NONE)
    return result

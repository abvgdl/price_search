"""Stage 5. Separate processes for the notebook stages and standalone replay."""

import csv
import sys
import time
import zipfile
from pathlib import Path

from .candidates import generate
from .data import NONE, VERTICALS, load_dialogues, write_submission
from .pair_io import read, save
from .stage4_store import digest
from .stage5_eval import best, frozen, setup

JOBS = [
    "matched",
    "context512",
    "all_candidates",
    "base",
    "ru",
    "mine1",
    "mine2",
    "mine3",
    "mine4",
    "hard",
    "list_small",
    "list_best",
]


def report(folder):
    files = sorted(folder.glob("*_metrics.json"))
    results = {p.name[:-13]: read(p) for p in files}
    if not results:
        return
    if (folder / "long.json").exists():
        from .metrics import exact_macro_f1

        val = load_dialogues(folder / "inputs/val.csv", True)
        ix = read(folder / "long.json")
        if ix:
            sub = [val[i] for i in ix]
            long_metrics = {}
            for n in results:
                pred = read(folder / (n + "_predictions.json"))["predictions"]
                long_metrics[n] = exact_macro_f1(sub, [pred[i] for i in ix])
            save(folder / "long_context.json", dict(rows=len(ix), models=long_metrics))
    with (folder / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "name",
                "macro_f1",
                *VERTICALS,
                "cal_macro",
                "threshold",
                "delta",
                "low",
                "high",
                "fixed",
                "broken",
                "false_prices",
            ]
        )
        for name, m in sorted(results.items(), key=lambda x: -x[1]["macro_f1"]):
            out.writerow(
                [
                    name,
                    m["macro_f1"],
                    *[m["by_vertical"][v]["f1"] for v in VERTICALS],
                    m["cal_macro"],
                    m["threshold"],
                    m["delta"],
                    *m["ci"],
                    m["all"]["fixed"],
                    m["all"]["broken"],
                    m["all"]["false_prices"],
                ]
            )
    tmp = folder / "report.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [
            *folder.glob("*.json"),
            *folder.glob("*.csv"),
            *folder.glob("logs/*.log"),
            *folder.glob("models/*/done.json"),
            *folder.glob("models/*/history.json"),
            folder / "inputs/manifest.json",
            folder / "source.zip",
        ]:
            if f.is_file():
                z.write(f, f.relative_to(folder))
    tmp.replace(folder / "stage5_report.zip")
    return results


def lock(folder):
    results = report(folder)
    leader = max(results, key=lambda n: results[n]["macro_f1"])
    accepted = [n for n, m in results.items() if m["ci"][0] > 0 and m["delta"] > 0]
    primary = max(accepted, key=lambda n: results[n]["macro_f1"]) if accepted else "B"
    policy = dict(
        primary=primary, leader=leader, metrics={n: results[n] for n in {primary, leader}}
    )
    print("Основной вариант", primary, "Лидер val", leader)
    save(folder / "selection.json", policy)
    return policy


def smoke(folder, ds, rows, groups, idx, device):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from .encoder_ranker import load_tokenizer
    from .stage5_model import examples
    from .stage5_train import predict

    inp = folder / "inputs"
    tok = load_tokenizer(inp / "tokenizer", None)
    from .encoder_ranker import encode_dialogue_candidates

    ids_long = []
    for i in idx["val"]:
        if rows[i]["options"]:
            c = groups[i][rows[i]["options"][0]["index"]]
            if len(encode_dialogue_candidates(ds[i], [c], tok, 512)[0]) > 256:
                ids_long.append(ds[i].row_id)
    save(folder / "long.json", ids_long)
    net = AutoModelForSequenceClassification.from_config(
        AutoConfig.from_pretrained(inp / "architecture")
    )
    net.load_state_dict(torch.load(inp / "B_validator.pt", map_location="cpu", weights_only=True))
    ids = [i for i in idx["val"] if rows[i]["options"]][:96]
    items = examples(ds, rows, groups, ids, tok, dict(k=1, kind="binary", length=256))
    values = predict(net.to(device), tok, items, device, 32)
    mae = sum(abs(v[1] - rows[i]["options"][0]["b"]) for i, v in zip(ids, values)) / len(ids)
    print("Smoke B, MAE", mae)
    if mae > 0.02:
        raise ValueError("Frozen weights / preprocessing mismatch")
    save(folder / "smoke.json", dict(n=len(ids), mae=mae, device=device))


def test_pool(folder, ds, groups, device):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from .encoder_ranker import encode_dialogue_candidates, load_tokenizer
    from .stage5_train import predict

    inp = folder / "inputs"
    path = folder / "test_ranked.json"
    if path.exists():
        return read(path)
    tok = load_tokenizer(inp / "tokenizer", None)
    net = AutoModelForSequenceClassification.from_config(
        AutoConfig.from_pretrained(inp / "architecture")
    )
    net.load_state_dict(load_file(str(inp / "checkpoint/model.safetensors")))
    with (inp / "test_scores.csv").open(newline="", encoding="utf-8") as f:
        previous = list(csv.DictReader(f))
    items = [
        dict(ids=s, blocks=None, n=len(s))
        for d, g in zip(ds, groups)
        for s in encode_dialogue_candidates(d, g, tok, 256)
    ]
    scores = iter(p[1] for p in predict(net.to(device), tok, items, device, 32))
    rows = []
    for d, g, r in zip(ds, groups, previous, strict=True):
        assert d.chat_id == r["chat_id"]
        es = [next(scores) for _ in g]
        order = list(dict.fromkeys(g[i].text for i in sorted(range(len(g)), key=lambda i: -es[i])))
        if order:
            order.insert(0, order.pop(order.index(r["e5_top"])))
        opts = [
            dict(
                text=t,
                index=next(i for i, c in enumerate(g) if c.text == t),
                e=max(s for s, c in zip(es, g) if c.text == t),
            )
            for t in order[:8]
        ]
        rows.append(dict(id=d.chat_id, options=opts, b=float(r["probability"])))
    save(path, rows)
    return rows


def infer(folder, ds, groups, rows, metric, device):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from .encoder_ranker import load_tokenizer
    from .stage5_model import create, examples
    from .stage5_train import as_rank, predict

    inp = folder / "inputs"
    rule = metric["rule"]
    name = rule["model"]
    if name == "frozen":
        tok = load_tokenizer(inp / "tokenizer", None)
        net = AutoModelForSequenceClassification.from_config(
            AutoConfig.from_pretrained(inp / "architecture")
        )
        net.load_state_dict(
            torch.load(inp / "B_validator.pt", map_location="cpu", weights_only=True)
        )
        spec = dict(k=rule["k"], length=256, kind="binary")
    else:
        directory = folder / "models" / name
        spec = read(directory / "done.json")["spec"]
        tok, net = create(spec, directory / "architecture", False)
        net.load_state_dict(
            torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        )
    items = examples(ds, rows, groups, range(len(ds)), tok, spec)
    probs = predict(net.to(device), tok, items, device, 32)
    values = [[] for _ in ds]
    for item, p in zip(items, probs):
        i = item["i"]
        if spec["kind"] == "list":
            values[i] = p[: 1 + len(item["blocks"])]
        else:
            values[i].append(rows[i]["b"] if name == "frozen" and not item["j"] else p[1])
    output = []
    for row, v in zip(rows, values):
        if name in ("frozen", "all_candidates"):
            t, s = best(row, v, rule)
        else:
            t, s = as_rank(row, v, spec["kind"])
        output.append(t if s >= metric["threshold"] else NONE)
    save(folder / (name + "_test.json"), values)
    return output


def submit(folder, device):
    inp = folder / "inputs"
    policy = read(folder / "selection.json")
    ds = load_dialogues(inp / "test.csv", False)
    assert len(ds) == 3349
    rows = None
    paths = {"answer.csv": policy["primary"]}
    if policy["leader"] != policy["primary"]:
        paths["answer_best_val.csv"] = policy["leader"]
    summary = {}
    for filename, name in paths.items():
        if name == "B":
            with (inp / "answer.csv").open(newline="", encoding="utf-8") as f:
                saved = list(csv.DictReader(f))
            assert [d.chat_id for d in ds] == [r["chat_id"] for r in saved]
            pred = [r["target_price"] for r in saved]
        else:
            if rows is None:
                groups = generate(ds, "extended")
                rows = test_pool(folder, ds, groups, device)
                assert [d.chat_id for d in ds] == [r["id"] for r in rows]
            pred = infer(folder, ds, groups, rows, policy["metrics"][name], device)
        write_submission(folder / "answer.tmp", ds, pred)
        (folder / "answer.tmp").replace(folder / filename)
        summary[filename] = dict(
            name=name,
            rows=len(ds),
            prices=len(ds) - pred.count(NONE),
            sha256=digest(folder / filename),
        )
    save(folder / "submission.json", summary)
    print(summary)


def weights(folder):
    policy = read(folder / "selection.json")
    inp = folder / "inputs"
    paths = [
        inp / "test_scores.csv",
        inp / "answer.csv",
        folder / "selection.json",
        folder / "submission.json",
        folder / "source.zip",
        folder / "config.json",
        inp / "checkpoint/model.safetensors",
        inp / "architecture/config.json",
        *list((inp / "tokenizer").glob("*")),
    ]
    for name in policy["metrics"]:
        job = policy["metrics"][name]["rule"]["model"]
        if job == "frozen":
            paths.append(inp / "B_validator.pt")
        else:
            d = folder / "models" / job
            paths.extend([d / "best.pt", d / "done.json", *list((d / "architecture").glob("*"))])
    tmp = folder / "weights.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in dict.fromkeys(paths):
            z.write(p, p.relative_to(folder))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(folder / "stage5_weights.zip")


def run(folder, phase, device="cuda"):
    start = time.monotonic()
    if phase == "finish":
        missing = [x for x in JOBS if not (folder / "models" / x / "done.json").exists()]
        if missing:
            raise RuntimeError(f"Missing jobs {missing}")
        lock(folder)
        submit(folder, device)
        report(folder)
        weights(folder)
        return
    ds, rows, idx = setup(folder)
    if phase == "frozen":
        frozen(folder, ds, rows, idx)
    else:
        groups = generate(ds, "extended")
        if phase == "smoke":
            smoke(folder, ds, rows, groups, idx, device)
        elif phase in JOBS:
            from .stage5_train import run_job

            run_job(folder, phase, ds, rows, groups, idx, read(folder / "config.json"), device)
        else:
            raise ValueError(phase)
    print(phase, "время, с", round(time.monotonic() - start, 1))
    elapsed = folder / "elapsed.json"
    times = read(elapsed) if elapsed.exists() else {}
    times.setdefault(phase, []).append(time.monotonic() - start)
    save(elapsed, times)
    report(folder)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cuda")

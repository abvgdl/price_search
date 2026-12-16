"""Hydra entry point. Run one phase per process to release GPU memory."""

import csv
import time
import zipfile
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from .data import NONE, VERTICALS, load_dialogues, write_submission
from .pair_eval import evaluate, policies, search
from .pair_io import key, read, save
from .stage4_store import digest


def export(root):
    tmp = root / "pair_report.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("val", "smoke", "test", "logs", "qa"):
            for path in (root / folder).rglob("*"):
                if path.suffix in (".json", ".csv", ".npz", ".log"):
                    z.write(path, path.relative_to(root))
        for name in [
            "config.json",
            "answer.csv",
            "selection.json",
            "control_metrics.json",
            "manifest.json",
            "control.json",
            "versions.json",
            "source.zip",
            "submission.json",
        ]:
            if (root / name).is_file():
                z.write(root / name, name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(root / "pair_report.zip")


def controls(root):
    from .metrics import exact_macro_f1

    ds = load_dialogues(root / "val.csv", True)
    rows = read(root / "control.json")
    result = read(root / "control_metrics.json")
    for gate, score in [("local", 0.8062288315660966), ("cloud", 0.8142572085131815)]:
        assert [d.chat_id for d in ds] == [r["id"] for r in rows]
        m = exact_macro_f1(ds, [r["rank"][0] if r[gate] and r["rank"] else NONE for r in rows])
        print(gate, m["macro_f1"])
        assert abs(m["macro_f1"] - score) < 1e-8 and m == result[gate]
    assert [sum(d.target in r["rank"][:n] for d, r in zip(ds, rows)) for n in (1, 8, None)] == [
        1180,
        1235,
        1235,
    ]


def lock(root, variant):
    candidates = []
    for mode in ["fast", "full"] if variant == "full" else ["fast"]:
        path = root / "val" / mode / "metrics.json"
        if path.exists():
            report = read(path)
            name = report["selected"]
            candidates.append(dict(variant=mode, name=name, f1=report["metrics"][name]["macro_f1"]))
    winner = max(candidates, key=lambda x: x["f1"])
    save(root / "selection.json", winner)
    print(winner)


def direct(ds, root):
    with (root / "baseline.csv").open(encoding="utf-8") as f:
        baseline = list(csv.DictReader(f))
    assert [r["chat_id"] for r in baseline] == [d.chat_id for d in ds]
    return [r["target_price"] for r in baseline]


def compare(folder, cfg, ds, train, pool, selection=None):
    from .pair_mix import experiment, refit_cat

    pred = policies(pool, cfg)
    if selection:
        cfg = {**cfg, **{m: {**cfg[m], "enabled": (m in selection)} for m in ["qwen", "tlite"]}}
    if selection in pred:
        return pred[selection]
    if cfg["refit_cat"] and selection in (None, "refit"):
        pred["refit"] = refit_cat(pool, folder, train, cfg, selection is not None)
        if selection:
            return pred["refit"]
    if selection and selection.endswith("_fixed"):
        models = [selection[:-6]]
    else:
        models = [m + "_" + s for m in ["qwen", "tlite"] if cfg[m]["enabled"] for s in cfg["shots"]]
    if not selection or not selection.endswith("_fixed"):
        pred.update(experiment(folder, pool, train, cfg, selection))
    if selection and selection in pred:
        return pred[selection]
    for name in models:
        data = read(folder / (name + ".json"))
        pred[name + "_fixed"] = [
            r["opts"][1 + max(range(len(row["p"]) - 1), key=lambda j: row["p"][j + 1])]
            if r["emit"] and len(row["p"]) > 1
            else NONE
            for r, row in zip(pool, data, strict=True)
        ]
    if selection:
        return pred[selection]
    evaluate(ds, pool, pred, folder, cfg)


def run(c):
    root, phase, split, variant = Path(c["root"]), c["phase"], c["split"], c["variant"]
    root.mkdir(exist_ok=True, parents=True)
    if phase == "export":
        return export(root)
    if phase == "control":
        return controls(root)
    if phase == "lock":
        return lock(root, variant)
    selected = None
    if split == "test":
        policy = read(root / "selection.json")
        variant = c["variant"] = policy["variant"]
        selected = policy["name"]
        if selected == "R2" and phase != "submit":
            return
        if phase in ("qwen", "tlite") and phase not in selected:
            return
    folder = root / split / variant
    folder.mkdir(exist_ok=True, parents=True)
    manifest = read(root / "manifest.json")
    ds = load_dialogues(root / ("test.csv" if split == "test" else "val.csv"), split != "test")
    train = load_dialogues(root / "train.csv", True)
    if split == "smoke":
        ds = [d for v in VERTICALS for d in [d for d in ds if d.vertical == v][: c["smoke"] // 4]]
    start = time.monotonic()
    gpu = (
        phase in ("qa", "qwen", "tlite")
        or phase == "pool"
        and (split == "test" or variant == "full")
    )
    config = {k: v for k, v in c.items() if k not in ("phase", "split", "root", "variant")}
    stamp = key([manifest, config, variant, split])
    marker = folder / "config.json"
    if marker.exists() and read(marker)["key"] != stamp:
        raise RuntimeError("Configuration changed. Use a new RUN.")
    save(marker, dict(key=stamp, config=c))
    if split == "test":
        origin = read(root / "val" / variant / "config.json")["config"]
        if config != {
            k: v for k, v in origin.items() if k not in ("phase", "split", "root", "variant")
        }:
            raise RuntimeError("Test configuration differs from validation")
    if phase in ("qwen", "tlite") and (folder / f"{phase}_ok.json").exists():
        if all((folder / f"{phase}_{s}.json").exists() for s in c["shots"]):
            print("Cached", phase, split, variant)
            return
    if phase == "qa":
        if variant != "full" or not c["qa"]["enabled"] or (folder / "qa.json").exists():
            return
        from .pair_qa import qa

        save(folder / "qa.json", qa(ds, train, root, c))
    elif phase == "pool":
        from .pair_pool import build

        extra = (
            read(folder / "qa.json")
            if variant == "full" and c["qa"]["enabled"]
            else [[] for _ in ds]
        )
        pool = build(root, ds, c, extra)
        save(folder / "pool.json", pool)
        if split != "test":
            info = search(ds, pool)
            save(folder / "search.json", info)
            print("Search", info["G3"]["all"], info["new"])
    elif phase == "submit" and selected == "R2":
        answer = direct(ds, root)
    else:
        pool = read(folder / "pool.json")
        assert [d.chat_id for d in ds] == [r["id"] for r in pool]
        if phase in ("qwen", "tlite"):
            if not c[phase]["enabled"]:
                return
            from .pair_llm import score

            score(root, folder, phase, c, train, ds, pool)
            save(folder / f"{phase}_ok.json", dict(stamp=stamp))
        elif phase == "evaluate":
            if split == "smoke":
                from .pair_mix import sources

                print("Smoke", list(sources(folder, pool, c)[0]))
            else:
                compare(folder, c, ds, train, pool)
        elif phase == "submit" and selected:
            answer = compare(folder, c, ds, train, pool, selected)
        else:
            raise ValueError(phase)
    if phase == "submit":
        assert selected and len(ds) == 3349
        write_submission(root / "answer.tmp", ds, answer)
        (root / "answer.tmp").replace(root / "answer.csv")
        save(
            root / "submission.json",
            dict(
                policy=policy,
                rows=len(ds),
                prices=sum(x != NONE for x in answer),
                sha256=digest(root / "answer.csv"),
            ),
        )
    elapsed = time.monotonic() - start
    peak = 0
    if gpu:
        import torch

        peak = torch.cuda.max_memory_reserved()
    stats = dict(
        seconds=elapsed,
        peak_reserved_bytes=peak,
        rows=len(ds),
        throughput=len(ds) / elapsed,
        estimated_val_seconds=elapsed * 3621 / len(ds),
        phase=phase,
    )
    print(stats)
    save(folder / f"time_{phase}_{time.time_ns()}.json", stats)


@hydra.main(version_base="1.3", config_path="conf", config_name="pair")
def main(cfg):
    run(OmegaConf.to_container(cfg, resolve=True))


if __name__ == "__main__":
    main()

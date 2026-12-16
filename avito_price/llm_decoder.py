import csv
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import yaml

from .candidates import generate
from .data import load_dialogues, write_submission
from .decoder_backend import CudaDecoder
from .decoder_data import (
    check_identities,
    coverage,
    read_json,
    read_jsonl,
    record,
    resume_response_cache,
    sha256,
    span,
    write_json,
    write_jsonl,
)
from .decoder_metrics import cascade_answers, choose_cascade, compare, score_margin
from .decoder_prepare import fit_fold, freeze_control
from .decoder_prompt import FORMAT, MODES, TASK, build_prompt, exact_choice, parse_response
from .encoder_ranker import load_tokenizer, score_ranker, select_device
from .ranking import rank


def git_sha(override):
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return override or (result.stdout.strip() if result.returncode == 0 else None)


def locked_inputs(config, root, split):
    fold = root / "fold"
    evidence = read_json(fold / "metrics.json")
    data_split = "train" if split in ("smoke", "pilot") else "val"
    path = Path(config["data"][data_split])
    if sha256(path) != evidence["data_sha256"][data_split]:
        raise ValueError(f"{data_split}.csv differs from the frozen split")
    control = root / "control" / "val_rankings.jsonl"
    if sha256(control) != evidence["control_sha256"]:
        raise ValueError("The archived validation control changed after preparing the pilot")
    rank_file = fold / "pilot_rankings.jsonl" if data_split == "train" else control
    rows = read_jsonl(rank_file)
    all_dialogues = load_dialogues(path, labelled=True)
    dialogues = [all_dialogues[row["row_id"]] for row in rows]
    check_identities(dialogues, rows)
    demos = read_json(fold / "demos.json")
    if split == "smoke":
        eligible = [(d, row) for d, row in zip(dialogues, rows) if row["emit"]]
        longest = sorted(
            eligible, key=lambda pair: sum(len(m.text) for m in pair[0].messages), reverse=True
        )
        dialogues, rows = map(list, zip(*longest[: config["smoke_rows"]]))
    lock = {
        "rows_sha256": sha256(rank_file),
        "demos_sha256": sha256(fold / "demos.json"),
        "split": split,
        "k": evidence["k"],
        "ids": [row["row_id"] for row in rows],
    }
    return dialogues, rows, demos, lock


def should_decode(row, k, cascade):
    if not row["emit"]:
        return False
    if cascade is None:
        return True
    margin = score_margin(row, k)
    return margin is not None and margin <= cascade


def decode_mode(decoder, dialogues, rows, demos, lock, mode, output, cascade=None):
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    k = lock["k"]
    signature = {
        **lock,
        "mode": mode,
        "task": TASK,
        "format": FORMAT[mode],
        "model": decoder.settings,
        "thinking": False,
        "do_sample": False,
        "cascade": cascade,
    }
    lockfile = output / "config.json"
    cache = output / "responses.jsonl"
    outputs = []
    with cache.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another decoder is writing to {cache}") from error
        if lockfile.exists() and read_json(lockfile) != signature:
            raise ValueError(
                "Use a different output directory for changed prompts, candidates or model settings"
            )
        write_json(lockfile, signature)
        records = resume_response_cache(stream)
        prior = {item["row_id"]: item for item in records}
        if len(prior) != len(records) or not prior.keys() <= {row["row_id"] for row in rows}:
            raise ValueError(f"Repeated or unknown row IDs in {cache}")
        requested = {row["row_id"] for row in rows if should_decode(row, k, cascade)}
        cached_requests = len(requested & prior.keys())
        print(
            f"{mode}: {len(prior)}/{len(rows)} cached rows, "
            f"{cached_requests}/{len(requested)} decoder requests already saved",
            flush=True,
        )
        new_requests = 0
        started = last_report = perf_counter()
        for dialogue, row in zip(dialogues, rows):
            if dialogue.row_id in prior:
                outputs.append(prior[dialogue.row_id])
                continue
            choices = row["candidates"][:k]
            item = {
                "row_id": dialogue.row_id,
                "prediction": row["baseline"],
                "status": "gated_none",
            }
            called = dialogue.row_id in requested
            if called:
                prompt = build_prompt(dialogue, choices, demos, mode)
                generated = decoder.generate(prompt)
                item.update({**generated, **decoder.memory(), "prompt": prompt})
                if generated["status"] == "generated":
                    selected = parse_response(
                        generated["response"], mode, len(choices), len(dialogue.messages)
                    )
                    item.update(
                        {
                            "status": "invalid" if selected is None else "ok",
                            "id": selected,
                            "prediction": exact_choice(row, selected),
                        }
                    )
            elif row["emit"]:
                item["status"] = "cascade_bypass"
            stream.write((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            outputs.append(item)
            if called:
                new_requests += 1
                now = perf_counter()
                if new_requests == 1 or now - last_report >= 30:
                    done = cached_requests + new_requests
                    message = f"{mode}: {done}/{len(requested)} decoder requests complete"
                    if new_requests >= 10:
                        minutes_left = (now - started) / new_requests * (len(requested) - done) / 60
                        message += f", about {minutes_left:.1f} min left in this mode"
                    print(message, flush=True)
                    last_report = now
    print(f"{mode}: saved all {len(outputs)} rows to {cache}", flush=True)
    return outputs


def evaluate(config, root, split):
    dialogues, rows, demos, data_lock = locked_inputs(config, root, split)
    chosen = read_json(root / "selection.json") if split == "val" else None
    settings = chosen["model"] if chosen else config["decoder"]
    if chosen and any(
        chosen["fingerprints"][key] != sha256(root / file)
        for key, file in (
            ("fold", "fold/metrics.json"),
            ("pilot", "fold/pilot_rankings.jsonl"),
            ("demos", "fold/demos.json"),
        )
    ):
        raise ValueError("The pilot was modified after model selection")
    folder = root / split / settings["name"]
    print(f"{split}: loading {settings['model']} for {len(rows)} rows", flush=True)
    decoder = CudaDecoder(settings)
    results = {}
    modes = {}
    for mode in MODES:
        decoder.begin_mode()
        answers = decode_mode(decoder, dialogues, rows, demos, data_lock, mode, folder / mode)
        modes[mode] = answers
        print(f"{split}/{mode}: computing metrics and bootstrap interval", flush=True)
        report = compare(
            dialogues, rows, answers, data_lock["k"], config["bootstrap_replicates"], config["seed"]
        )
        report["decoding_seconds"] = sum(item.get("seconds", 0) for item in answers)
        for key, peak in decoder.memory().items():
            report[key] = max([peak, *(item.get(key, 0) for item in answers)])
        results[mode] = report
    if split == "pilot":
        for mode, answers in modes.items():
            results[mode]["cascade"] = choose_cascade(
                dialogues,
                rows,
                answers,
                data_lock["k"],
                config["cascade_margins"],
                config["cascade_tolerance"],
            )
    selection = None
    if split == "val":
        evaluated = []
        for mode in MODES:
            evaluated.append((mode, None, results[mode]))
            rule = chosen["cascade"].get(mode)
            if rule is not None and results[mode]["delta"] > 0:
                filtered = cascade_answers(rows, modes[mode], data_lock["k"], rule["threshold"])
                results[mode]["cascade"] = {
                    **compare(
                        dialogues,
                        rows,
                        filtered,
                        data_lock["k"],
                        config["bootstrap_replicates"],
                        config["seed"],
                    ),
                    "threshold": rule["threshold"],
                    "simulated_seconds": sum(a.get("seconds", 0) for a in filtered),
                }
                evaluated.append((mode, rule["threshold"], results[mode]["cascade"]))
        winner, threshold, metrics = max(
            evaluated,
            key=lambda item: (
                item[2]["decoder"]["macro_f1"],
                -item[2]["counts"]["overall"]["calls"],
            ),
        )
        selection = {
            "mode": winner,
            "delta": metrics["delta"],
            "model": settings,
            "k": data_lock["k"],
            "selection_sha256": sha256(root / "selection.json"),
            "cascade": threshold,
        }
    path = folder / "metrics.json"
    write_json(
        path,
        {
            "model": settings,
            "lock": data_lock,
            "inference": decoder.metadata(),
            "modes": results,
            "coverage": coverage(rows, data_lock["k"]),
            "git_sha": git_sha(config["provenance_git_sha"]),
        },
    )
    if selection is not None:
        write_json(
            root / "validation_selection.json", {**selection, "metrics_sha256": sha256(path)}
        )
    print(f"{split}: saved metrics to {path}", flush=True)
    return {mode: report["decoder"]["macro_f1"] for mode, report in results.items()}


def select_model(root):
    reports = [read_json(root / "pilot" / name / "metrics.json") for name in ("qwen", "tlite")]
    if reports[0]["lock"] != reports[1]["lock"]:
        raise ValueError("Both decoders must have the same pilot and shortlist")
    model, mode = max(
        ((report, mode) for report in reports for mode in MODES),
        key=lambda item: (
            item[0]["modes"][item[1]]["decoder"]["macro_f1"],
            -item[0]["modes"][item[1]]["counts"]["overall"]["invalid_rate"],
        ),
    )
    lock = {
        "model": model["model"],
        "pilot_mode": mode,
        "k": model["lock"]["k"],
        "cascade": {name: result["cascade"] for name, result in model["modes"].items()},
        "fingerprints": {
            "fold": sha256(root / "fold" / "metrics.json"),
            "pilot": sha256(root / "fold" / "pilot_rankings.jsonl"),
            "demos": sha256(root / "fold" / "demos.json"),
        },
    }
    path = root / "selection.json"
    if path.exists() and read_json(path) != lock:
        raise ValueError("Model selection is already locked for this experiment")
    write_json(path, lock)
    return lock


def submit(config, root):
    chosen = read_json(root / "validation_selection.json")
    val_metrics = root / "val" / chosen["model"]["name"] / "metrics.json"
    if (
        chosen["delta"] <= 0
        or chosen["selection_sha256"] != sha256(root / "selection.json")
        or chosen["metrics_sha256"] != sha256(val_metrics)
    ):
        raise ValueError("Submission requires a locked decoder that improved on validation")
    paths = config["reference"]
    checkpoint_dir = Path(paths["e5_checkpoint"])
    gate_path = Path(paths["test_gate"])
    gate_meta = read_json(paths["test_gate_manifest"])
    if not (checkpoint_dir / "model.safetensors").is_file() or not gate_path.is_file():
        raise FileNotFoundError(
            "Supply the original E5 checkpoint and verified CatBoost test decisions"
        )
    control = read_json(root / "control" / "metrics.json")
    test_path = Path(config["data"]["test"])
    if gate_meta != {
        "baseline_source_sha": control["baseline_source_sha"],
        "test_sha256": sha256(test_path),
        "gate_sha256": sha256(gate_path),
        "threshold": control["thresholds"]["catboost"],
    }:
        raise ValueError("The CatBoost test decision manifest does not match the frozen gate")

    import torch
    from transformers import AutoModelForSequenceClassification

    settings = config["encoder"]
    device = select_device(settings)
    tokenizer = load_tokenizer(checkpoint_dir, None)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, use_safetensors=True
    ).to(device)
    with ZipFile(paths["presence"]) as archive:
        generator = yaml.safe_load(archive.read("eval_oof/config.yaml"))["generator"]["mode"]
    val = load_dialogues(Path(config["data"]["val"]), labelled=True)
    frozen = read_jsonl(root / "control" / "val_rankings.jsonl")
    check_identities(val, frozen)
    groups = generate(val, generator)
    replay = rank(groups, score_ranker(model, tokenizer, val, groups, settings, device))
    for row, original, current in zip(val, frozen, replay):
        if [span(c) for c in original["candidates"]][: chosen["k"]] != [
            span(asdict(c.candidate)) for c in current[: chosen["k"]]
        ]:
            raise ValueError(
                f"The supplied checkpoint did not reproduce E5 candidate order for row {row.row_id}"
            )
    dialogues = load_dialogues(test_path, labelled=False)
    with gate_path.open(encoding="utf-8", newline="") as stream:
        gates = list(csv.DictReader(stream))
    if [row["chat_id"] for row in gates] != [d.chat_id for d in dialogues]:
        raise ValueError("The CatBoost gate does not have the same test row order")
    groups = generate(dialogues, generator)
    ranked = rank(groups, score_ranker(model, tokenizer, dialogues, groups, settings, device))
    rows = []
    for dialogue, scores, group in zip(dialogues, gates, ranked):
        value = float(scores["decision_score"]) if scores["decision_score"] else None
        if value is not None and not math.isfinite(value):
            raise ValueError("The gate has a nonfinite decision score")
        rows.append(
            record(
                dialogue,
                [{**asdict(c.candidate), "score": c.score} for c in group],
                value is not None and value >= gate_meta["threshold"],
                value,
            )
        )
    del model
    torch.cuda.empty_cache()
    folder = root / "submission"
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "rankings.jsonl", rows)
    demos = read_json(root / "fold" / "demos.json")
    decoder = CudaDecoder(chosen["model"])
    lock = {
        "k": chosen["k"],
        "rows_sha256": sha256(folder / "rankings.jsonl"),
        "demos_sha256": sha256(root / "fold" / "demos.json"),
    }
    results = decode_mode(
        decoder,
        dialogues,
        rows,
        demos,
        lock,
        chosen["mode"],
        folder / chosen["mode"],
        chosen["cascade"],
    )
    write_submission(folder / "answer.csv", dialogues, [row["prediction"] for row in results])
    return str(folder / "answer.csv")


def run(config):
    root = Path(config["output_dir"])
    phase = config["phase"]
    config = {**config, "provenance_git_sha": git_sha(config["provenance_git_sha"])}
    if phase == "baseline":
        return freeze_control(config, root)["macro_f1"]
    if phase == "prepare_pilot":
        if not (root / "control" / "metrics.json").exists():
            freeze_control(config, root)
        return fit_fold(config, root, read_json(root / "control" / "train_fold.json"))
    if phase in ("smoke", "pilot", "val"):
        return evaluate(config, root, phase)
    if phase == "select":
        return select_model(root)
    if phase == "submission":
        return submit(config, root)
    raise ValueError(f"Unknown decoder phase: {phase}")


def main():
    import hydra
    from omegaconf import OmegaConf

    @hydra.main(version_base="1.3", config_path="conf", config_name="llm_decoder")
    def cli(cfg):
        print(run(OmegaConf.to_container(cfg, resolve=True)))

    cli()


if __name__ == "__main__":
    main()

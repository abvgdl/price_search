from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import yaml

from .candidates import generate
from .data import load_dialogues
from .decoder_data import (
    E5_REVISION,
    choose_k,
    coverage,
    fold_manifest,
    from_ranked,
    oof_reference,
    replay_val,
    sha256,
    write_json,
    write_jsonl,
)
from .decoder_prompt import format_case
from .encoder_ranker import fit_ranker, load_tokenizer, score_ranker, select_device
from .encoder_reranking import encoded_examples
from .ranking import rank


def freeze_control(config, root):
    data = config["data"]
    rows, metrics, metadata, cutoffs = replay_val(data["val"], config["reference"]["e5_report"])
    reference, _ = oof_reference(config["reference"]["presence"])
    if (
        metadata["baseline_source_sha"] != reference["git_sha"]
        or metadata["data_sha256"] != reference["data_sha256"]
    ):
        raise ValueError("The archived E5 and CatBoost references disagree")
    manifest = fold_manifest(
        data["train"],
        config["reference"]["presence"],
        config["train_fold"],
        config["pilot_per_vertical"],
        config["seed"],
        [d["row_id"] for d in config["demos"]],
    )
    control = root / "control"
    control.mkdir(parents=True, exist_ok=True)
    write_jsonl(control / "val_rankings.jsonl", rows)
    write_json(control / "train_fold.json", manifest)
    write_json(
        control / "metrics.json",
        {
            "baseline": metrics,
            "top8": coverage(rows, 8),
            "observed_k": 8,
            "thresholds": cutoffs,
            "data_sha256": metadata["data_sha256"],
            "baseline_source_sha": metadata["baseline_source_sha"],
            "source_report_sha256": sha256(config["reference"]["e5_report"]),
            "git_sha": config["provenance_git_sha"],
        },
    )
    return metrics


def make_demos(train, groups, examples):
    demos = []
    for spec in examples:
        row_id = spec["row_id"]
        dialogue = train[row_id]
        choices = [
            {"text": item.text, "message_index": item.message_index} for item in groups[row_id]
        ]
        answer = next(
            (index for index, item in enumerate(choices, 1) if item["text"] == dialogue.target),
            None,
        )
        if answer is None or not 1 <= spec["message"] <= len(dialogue.messages):
            raise ValueError(f"Invalid demonstration {row_id}")
        demos.append({**spec, "case": format_case(dialogue, choices), "answer_id": answer})
    return demos


def fit_fold(config, root, manifest):
    control = root / "control"
    output = root / "fold"
    if (output / "metrics.json").exists():
        raise ValueError("The out-of-fold ranking is already frozen in this run directory")
    settings = config["encoder"]
    if settings["revision"] != E5_REVISION:
        raise ValueError("The fold encoder must use the same E5 revision as the validation control")
    started = perf_counter()
    if sha256(config["data"]["train"]) != manifest["data_sha256"]["train"]:
        raise ValueError("The training data changed after the pilot split was frozen")
    train = load_dialogues(Path(config["data"]["train"]), labelled=True)
    _, oof = oof_reference(config["reference"]["presence"])
    with ZipFile(config["reference"]["presence"]) as archive:
        mode = yaml.safe_load(archive.read("eval_oof/config.yaml"))["generator"]["mode"]
    groups = generate(train, mode)
    device = select_device(settings)
    tokenizer = load_tokenizer(settings["model"], settings["revision"])
    fit_ids, heldout = manifest["fit"], manifest["heldout"]
    examples = encoded_examples(
        [train[i] for i in fit_ids], [groups[i] for i in fit_ids], tokenizer, settings["max_length"]
    )
    model, losses = fit_ranker(tokenizer, examples, settings, config["seed"], device)
    dialogues = [train[i] for i in heldout]
    heldout_groups = [groups[i] for i in heldout]
    ranked = rank(
        heldout_groups, score_ranker(model, tokenizer, dialogues, heldout_groups, settings, device)
    )
    rows = from_ranked(dialogues, ranked, [oof[i] for i in heldout])
    k, shortlist = choose_k(rows, config["initial_k"], config["max_coverage_loss"])
    pilot = set(manifest["pilot"])
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "heldout_rankings.jsonl", rows)
    write_jsonl(output / "pilot_rankings.jsonl", (row for row in rows if row["row_id"] in pilot))
    write_json(output / "demos.json", make_demos(train, groups, config["demos"]))
    write_json(
        output / "metrics.json",
        {
            "k": k,
            "coverages": {"top8": coverage(rows, 8), "selected": shortlist},
            "fold": manifest["fold"],
            "full_fit_loss": losses,
            "fit_candidates": len(examples),
            "seconds": perf_counter() - started,
            "data_sha256": manifest["data_sha256"],
            "control_sha256": sha256(control / "val_rankings.jsonl"),
            "settings": settings,
            "git_sha": config["provenance_git_sha"],
        },
    )
    return k

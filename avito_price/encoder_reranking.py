import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import yaml
from joblib import load

from .candidates import generate
from .data import NONE, VERTICALS, load_dialogues, write_csv, write_submission
from .dialogue_presence import dialogue_probabilities
from .encoder_audit import compare_decisions
from .encoder_diagnostics import POLICY, diagnose_split, read_csv_member, score_decision
from .encoder_ranker import (
    competitive_examples,
    encode_dialogue_candidates,
    fit_ranker,
    load_tokenizer,
    score_encoded_groups,
    score_ranker,
    select_device,
)
from .metrics import exact_macro_f1, ranking_metrics
from .ranking import rank
from .run import fingerprint, package_versions, thresholds, write_json

CONFIG_PATH = Path(__file__).with_name("conf") / "encoder_reranking.yaml"


def encoded_examples(dialogues, groups, tokenizer, max_length):
    examples = []
    for dialogue, candidates, labels in competitive_examples(dialogues, groups):
        sequences = encode_dialogue_candidates(dialogue, candidates, tokenizer, max_length)
        examples.extend(zip(sequences, labels))
    return examples


def top_scores(ranked):
    return [(group[0].candidate.text, group[0].score) if group else ("", 0.0) for group in ranked]


def saved_top(rows):
    return [(row["top_candidate"], float(row["catboost_score"] or 0)) for row in rows]


def predict(top, probabilities, threshold):
    return [
        score_decision(text, score, probability, threshold)
        for (text, score), probability in zip(top, probabilities)
    ]


def calibrate(dialogues, baseline, encoder, probabilities, grid):
    rows = [
        (
            threshold,
            exact_macro_f1(dialogues, predict(baseline, probabilities, threshold))["macro_f1"],
            exact_macro_f1(dialogues, predict(encoder, probabilities, threshold))["macro_f1"],
        )
        for threshold in grid
    ]
    return {
        "catboost": max(rows, key=lambda row: (row[1], row[0]))[0],
        "encoder": max(rows, key=lambda row: (row[2], row[0]))[0],
    }, rows


def ranking_changes(dialogues, baseline_groups, baseline, encoder):
    sections = {name: Counter() for name in (*VERTICALS, "overall")}
    for dialogue, candidates, old, new in zip(dialogues, baseline_groups, baseline, encoder):
        if dialogue.target == NONE or not any(c.text == dialogue.target for c in candidates):
            continue
        before, after = old[0] == dialogue.target, new[0] == dialogue.target
        for name in (dialogue.vertical, "overall"):
            stats = sections[name]
            stats["covered"] += 1
            stats["baseline_top_exact"] += before
            stats["encoder_top_exact"] += after
            stats["top_corrected"] += after and not before
            stats["top_broken"] += before and not after
    return {name: dict(value) for name, value in sections.items()}


def audit_val(
    output, dialogues, saved_rows, baseline_ranked, encoder_ranked, probabilities, predictions
):
    with (output / "val_rankings.jsonl").open("w", encoding="utf8") as stream:
        for i, (dialogue, baseline, encoder, probability) in enumerate(
            zip(dialogues, baseline_ranked, encoder_ranked, probabilities)
        ):
            row = {
                "row_id": dialogue.row_id,
                "chat_id": dialogue.chat_id,
                "vertical": dialogue.vertical,
                "target": dialogue.target,
                "dialogue_probability": probability,
                "catboost_ranking": baseline["candidates"],
                "encoder_ranking": [
                    dict(asdict(item.candidate), score=item.score) for item in encoder
                ],
                "catboost_top": saved_rows[i]["top_candidate"],
                "encoder_top": encoder[0].candidate.text if encoder else "",
                "predictions": {name: answers[i] for name, answers in predictions.items()},
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def decision_audit(output, dialogues, ranking_path, cutoffs):
    with ranking_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return compare_decisions(dialogues, rows, cutoffs, output / "val_decisions.jsonl")


def run_saved_audit(config):
    if not config["evaluation_run"]:
        raise ValueError("Set evaluation_run to a completed encoder comparison")
    previous = Path(config["evaluation_run"])
    metrics = json.loads((previous / "metrics.json").read_text(encoding="utf-8"))
    cutoff = json.loads((previous / "thresholds.json").read_text(encoding="utf-8"))
    val_path = Path(config["data"]["val"])
    if fingerprint(val_path) != metrics["data_sha256"]["val"]:
        raise ValueError("Validation data differs from the saved evaluation")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "val_decisions.jsonl").exists():
        raise ValueError(f"Use a new audit directory: {output}")
    report = decision_audit(
        output, load_dialogues(val_path, labelled=True), previous / "val_rankings.jsonl", cutoff
    )
    write_json(
        output / "decision_audit.json",
        {"evaluation_run": str(previous), "thresholds": cutoff, **report},
    )
    print(f"Saved decision audit to {output}")


def archive_checkpoint(output):
    archive_path = output / "encoder_checkpoint.zip"
    pending_path = archive_path.with_suffix(".zip.tmp")
    with ZipFile(pending_path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file in sorted((output / "checkpoint").iterdir()):
            if file.is_file():
                archive.write(file, file.relative_to(output))
        for name in ("config.json", "thresholds.json", "metrics.json"):
            archive.write(output / name, name)
    pending_path.replace(archive_path)
    return archive_path


def run_evaluation(config):
    started = perf_counter()
    output = Path(config["output_dir"])
    if (output / "config.json").exists():
        raise ValueError(f"Use a new run directory: {output}")
    settings = config["encoder"]
    device = select_device(settings)
    print(f"Encoder device: {device}", flush=True)
    for path in (*config["reference"].values(), *config["data"].values()):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    tokenizer = load_tokenizer(settings["model"], settings["revision"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    timings = {"load_tokenizer": perf_counter() - started}

    with (
        ZipFile(config["reference"]["presence"]) as presence,
        ZipFile(config["reference"]["catboost"]) as catboost,
    ):
        reference = json.loads(presence.read("eval_oof/metrics.json"))
        base_cutoff = json.loads(presence.read("eval_oof/thresholds.json"))[POLICY]
        baseline_config = yaml.safe_load(presence.read("eval_oof/config.yaml"))
        generator = baseline_config["generator"]["mode"]
        train_path = Path(config["data"]["train"])
        if fingerprint(train_path) != reference["data_sha256"]["train"]:
            raise ValueError("Training data differs from the frozen baseline")
        train = load_dialogues(train_path, labelled=True)
        train_groups = generate(train, generator)
        oof = read_csv_member(presence, "eval_oof/train_oof_predictions.csv")
        diagnose_split(train, train_groups, oof, base_cutoff)
        calibration = [
            i for i, row in enumerate(oof) if int(row["fold"]) == config["calibration_fold"]
        ]
        fitting = [i for i, row in enumerate(oof) if int(row["fold"]) != config["calibration_fold"]]
        if not calibration or not fitting:
            raise ValueError("Choose a nonempty calibration fold from the archived OOF run")

        at = perf_counter()
        examples = encoded_examples(
            [train[i] for i in fitting],
            [train_groups[i] for i in fitting],
            tokenizer,
            settings["max_length"],
        )
        training_examples = len(examples)
        calibration_dialogues = [train[i] for i in calibration]
        calibration_groups = [train_groups[i] for i in calibration]
        calibration_sequences = [
            encode_dialogue_candidates(dialogue, candidates, tokenizer, settings["max_length"])
            for dialogue, candidates in zip(calibration_dialogues, calibration_groups)
        ]
        calibration_rows = [oof[i] for i in calibration]
        base_top = saved_top(calibration_rows)
        calibration_epochs = []
        selected_epoch, selected_top, best_epoch, best_correct = None, None, None, -1
        refit_last_epoch = config["refit_last_epoch"]

        def evaluate_epoch(epoch, model, loss):
            nonlocal selected_epoch, selected_top, best_epoch, best_correct
            scores = score_encoded_groups(model, tokenizer, calibration_sequences, settings, device)
            tops = top_scores(rank(calibration_groups, scores))
            changes = ranking_changes(calibration_dialogues, calibration_groups, base_top, tops)
            calibration_epochs.append({"epoch": epoch, "train_loss": loss, "top1": changes})
            overall = changes["overall"]
            correct = overall.get("encoder_top_exact", 0)
            improved = correct > best_correct
            if improved:
                best_epoch, best_correct = epoch, correct
            if improved or refit_last_epoch:
                selected_epoch, selected_top = epoch, tops
            temporary = output / "calibration_epochs.json.tmp"
            write_json(
                temporary,
                {
                    "best_top1_epoch": best_epoch,
                    "selected_epoch": selected_epoch,
                    "epochs": calibration_epochs,
                },
            )
            temporary.replace(output / "calibration_epochs.json")
            print(f"Held-out train fold top-1 at epoch {epoch}: {overall}", flush=True)

        select_epoch = config["select_epoch_on_fold"]
        calibration_model, calibration_losses = fit_ranker(
            tokenizer,
            examples,
            settings,
            config["seed"],
            device,
            evaluate_epoch if select_epoch else None,
        )
        if not select_epoch:
            evaluate_epoch(settings["epochs"], calibration_model, calibration_losses[-1])
        del calibration_model
        probabilities = [float(row["dialogue_probability"]) for row in calibration_rows]
        cutoff, grid = calibrate(
            calibration_dialogues,
            base_top,
            selected_top,
            probabilities,
            thresholds(config["decision"]),
        )
        cutoffs = {"baseline_original": base_cutoff, **cutoff}
        write_json(output / "thresholds.json", cutoffs)
        write_csv(
            output / "threshold_grid.csv",
            ("threshold", "catboost_macro_f1", "encoder_macro_f1"),
            grid,
        )
        timings["fit_and_calibrate"] = perf_counter() - at
        print(
            f"Epoch {selected_epoch} and thresholds locked on train fold {config['calibration_fold']}: {cutoff}",
            flush=True,
        )

        at = perf_counter()
        examples = encoded_examples(train, train_groups, tokenizer, settings["max_length"])
        ranker, losses = fit_ranker(
            tokenizer, examples, dict(settings, epochs=selected_epoch), config["seed"], device
        )
        ranker.save_pretrained(output / "checkpoint", safe_serialization=True)
        tokenizer.save_pretrained(output / "checkpoint")
        timings["full_fit"] = perf_counter() - at

        at = perf_counter()
        val_path = Path(config["data"]["val"])
        if fingerprint(val_path) != reference["data_sha256"]["val"]:
            raise ValueError("Validation data differs from the frozen baseline")
        val = load_dialogues(val_path, labelled=True)
        val_groups = generate(val, generator)
        val_rows = read_csv_member(presence, "eval_oof/val_predictions.csv")
        baseline_ranked = [
            json.loads(line) for line in catboost.read("val_context/dialogues.jsonl").splitlines()
        ]
        validation, _ = diagnose_split(val, val_groups, val_rows, base_cutoff, baseline_ranked)
        baseline_top = saved_top(val_rows)
        encoder_ranked = rank(
            val_groups, score_ranker(ranker, tokenizer, val, val_groups, settings, device)
        )
        probabilities = [float(row["dialogue_probability"]) for row in val_rows]
        predictions = {
            "catboost_original": predict(baseline_top, probabilities, base_cutoff),
            "catboost_recalibrated": predict(baseline_top, probabilities, cutoff["catboost"]),
            "encoder": predict(top_scores(encoder_ranked), probabilities, cutoff["encoder"]),
        }
        audit_val(
            output, val, val_rows, baseline_ranked, encoder_ranked, probabilities, predictions
        )
        decisions = decision_audit(output, val, output / "val_rankings.jsonl", cutoffs)
        write_json(output / "decision_audit.json", decisions)
        timings["validation"] = perf_counter() - at

    results = {name: exact_macro_f1(val, answers) for name, answers in predictions.items()}
    changes = ranking_changes(val, val_groups, baseline_top, top_scores(encoder_ranked))
    selected = (
        "encoder"
        if results["encoder"]["macro_f1"]
        > max(
            results[name]["macro_f1"]
            for name in (
                "catboost_original",
                "catboost_recalibrated",
            )
        )
        and changes["overall"]["top_corrected"] > changes["overall"]["top_broken"]
        else "stage_two"
    )
    timings["total"] = perf_counter() - started
    metrics = {
        "baseline_source_sha": reference["git_sha"],
        "data_sha256": reference["data_sha256"],
        "device": str(device),
        "checkpoint_revision": getattr(ranker.config, "_commit_hash", None),
        "model_parameters": sum(parameter.numel() for parameter in ranker.parameters()),
        "versions": {
            **package_versions(),
            "torch": version("torch"),
            "transformers": version("transformers"),
        },
        "selected_policy": selected,
        "best_top1_epoch": best_epoch,
        "selected_epoch": selected_epoch,
        "calibration_epoch_top1": calibration_epochs,
        "thresholds": cutoffs,
        "calibration_dialogues": len(calibration),
        "calibration_fit_candidates": training_examples,
        "full_fit_candidates": len(examples),
        "loss": {"calibration_fit": calibration_losses, "full_fit": losses},
        "coverage": validation["diagnostic"],
        "ranking_changes": changes,
        "encoder_ranking": ranking_metrics(val, encoder_ranked),
        "val": results,
        "seconds": timings,
        "decision_audit": decisions,
    }
    write_json(output / "metrics.json", metrics)
    checkpoint_archive = archive_checkpoint(output)
    for name, result in results.items():
        print(
            f"{name}: macro-F1 {result['macro_f1']:.6f}, Services {result['by_vertical']['Services']['f1']:.6f}"
        )
    for name, change in changes.items():
        print(f"{name} top-1 before NONE: {change}")
    print(f"Selected: {selected}. Run saved to {output}. Checkpoint archive: {checkpoint_archive}")


def run_submission(config):
    from transformers import AutoModelForSequenceClassification

    if not config["evaluation_run"]:
        raise ValueError("Set evaluation_run to a completed encoder comparison")
    previous = Path(config["evaluation_run"])
    metrics = json.loads((previous / "metrics.json").read_text(encoding="utf8"))
    if metrics["selected_policy"] != "encoder":
        raise ValueError(
            "This comparison selected the stage-two baseline; use its existing submission"
        )
    with ZipFile(config["reference"]["presence"]) as presence:
        reference = json.loads(presence.read("eval_oof/metrics.json"))
        generator = yaml.safe_load(presence.read("eval_oof/config.yaml"))["generator"]["mode"]
    if reference["git_sha"] != metrics["baseline_source_sha"]:
        raise ValueError("Use the same dialogue presence reference as the evaluation run")
    presence_checkpoint = Path(config["presence_checkpoint"])
    presence_metrics = json.loads(
        (presence_checkpoint.parent / "metrics.json").read_text(encoding="utf8")
    )
    if (
        presence_metrics["reference"]["presence_git_sha"] != reference["git_sha"]
        or presence_metrics["refit_checkpoint"]["val_decision_changes_using_frozen_catboost"] != 0
    ):
        raise ValueError("Use the verified dialogue presence checkpoint for this baseline")

    evaluation_config = json.loads((previous / "config.json").read_text(encoding="utf8"))
    settings = dict(
        evaluation_config["encoder"],
        device=config["encoder"]["device"],
        threads=config["encoder"]["threads"],
    )
    device = select_device(settings)
    ranker = AutoModelForSequenceClassification.from_pretrained(
        previous / "checkpoint", trust_remote_code=False, use_safetensors=True
    ).to(device)
    tokenizer = load_tokenizer(previous / "checkpoint", None)
    classifier = load(presence_checkpoint)
    cutoff = json.loads((previous / "thresholds.json").read_text(encoding="utf8"))["encoder"]

    dialogues = load_dialogues(Path(config["test_file"]), labelled=False)
    groups = generate(dialogues, generator)
    scores = rank(groups, score_ranker(ranker, tokenizer, dialogues, groups, settings, device))
    answers = predict(top_scores(scores), dialogue_probabilities(classifier, dialogues), cutoff)
    output = Path(config["output_dir"])
    if (output / "answer.csv").exists():
        raise ValueError(f"Use a new submission directory: {output}")
    write_submission(output / "answer.csv", dialogues, answers)
    print(f"Saved and checked {len(answers)} predictions in {output / 'answer.csv'}")


def run(config):
    # Transformers checks these flags on its first import in the ranker or submission path.
    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"
    if config["phase"] == "submission":
        run_submission(config)
    elif config["phase"] == "evaluate":
        run_evaluation(config)
    elif config["phase"] == "audit":
        run_saved_audit(config)
    else:
        raise ValueError("Use phase=evaluate, phase=audit or phase=submission")


def main():
    if sys.argv[1:2] == ["--plain"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--model")
        parser.add_argument("--output-dir")
        args = parser.parse_args(sys.argv[2:])
        config = yaml.safe_load(
            CONFIG_PATH.with_name("encoder_diagnostics.yaml").read_text(encoding="utf8")
        )
        config.update(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8")))
        config.pop("defaults")
        if args.model:
            config["encoder"]["model"] = args.model
            config["encoder"]["revision"] = None
        if args.output_dir:
            config["output_dir"] = args.output_dir
        run(config)
        return

    import hydra
    from omegaconf import OmegaConf

    @hydra.main(version_base="1.3", config_path="conf", config_name="encoder_reranking")
    def hydra_main(config):
        run(OmegaConf.to_container(config, resolve=True))

    hydra_main()


if __name__ == "__main__":
    main()

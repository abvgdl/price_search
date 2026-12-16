import argparse
import csv
import io
import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from math import isclose
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import yaml
from joblib import dump

from .candidates import generate
from .data import NONE, VERTICALS, load_dialogues
from .dialogue_presence import dialogue_probabilities, fit_dialogue_presence
from .metrics import exact_macro_f1, ratio
from .run import fingerprint, package_versions, write_json

CONFIG_PATH = Path(__file__).with_name("conf") / "encoder_diagnostics.yaml"
POLICY = "dialogue_presence"


def read_csv_member(archive, name):
    with io.TextIOWrapper(archive.open(name), encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def score_decision(text, score, probability, cutoff):
    return text if text and score * probability >= cutoff else NONE


def diagnose_split(dialogues, candidate_groups, scores, cutoff, ranked_rows=None):
    if len(dialogues) != len(scores) or len(dialogues) != len(candidate_groups):
        raise ValueError("Data, candidates and scores must cover the same rows")
    if ranked_rows is not None and len(ranked_rows) != len(dialogues):
        raise ValueError("The saved CatBoost ranking must cover every validation row")

    counts = {name: Counter() for name in VERTICALS}
    predictions, oracle, replay = [], [], []
    for i, (dialogue, candidates, row) in enumerate(zip(dialogues, candidate_groups, scores)):
        identity = (str(dialogue.row_id), dialogue.chat_id, dialogue.vertical, dialogue.target)
        if identity != tuple(str(row[key]) for key in ("row_id", "chat_id", "vertical", "target")):
            raise ValueError(f"Row {dialogue.row_id} differs from the reference predictions")
        text = row["top_candidate"]
        score = float(row["catboost_score"]) if text else 0.0
        probability = float(row["dialogue_probability"])
        if text:
            position = tuple(
                int(row[k]) for k in ("candidate_message", "candidate_start", "candidate_end")
            )
            if not any(
                (c.message_index, c.start, c.end, c.text) == (*position, text) for c in candidates
            ):
                raise ValueError(
                    f"The saved first candidate does not exist on row {dialogue.row_id}"
                )
        else:
            if candidates:
                raise ValueError(f"Saved first candidate is missing on row {dialogue.row_id}")
            position = None
        prediction = score_decision(text, score, probability, cutoff)
        if prediction != row[POLICY]:
            raise ValueError(f"Decision replay did not match on row {dialogue.row_id}")
        predictions.append(prediction)
        is_price = dialogue.target != NONE
        covered = is_price and any(candidate.text == dialogue.target for candidate in candidates)
        correct_top = is_price and text == dialogue.target
        oracle.append(text if correct_top else NONE)
        stat = counts[dialogue.vertical]
        stat["price_dialogues"] += is_price
        stat["none_dialogues"] += not is_price
        stat["covered"] += covered
        stat["correct_top"] += correct_top
        stat["rejected_correct_top"] += correct_top and prediction == NONE
        stat["false_prices"] += not is_price and prediction != NONE

        if ranked_rows is not None:
            ranked = ranked_rows[i]
            if identity != tuple(
                str(ranked[key]) for key in ("row_id", "chat_id", "vertical", "target")
            ):
                raise ValueError(f"CatBoost score row differs on row {dialogue.row_id}")
            original = ranked["candidates"]
            by_position = {(c.message_index, c.start, c.end): asdict(c) for c in candidates}
            if len(original) != len(candidates) or any(
                {k: v for k, v in item.items() if k != "score"}
                != by_position.get((item["message_index"], item["start"], item["end"]))
                for item in original
            ):
                raise ValueError(f"The generated candidate set changed on row {dialogue.row_id}")
            if text and (
                not original
                or (original[0]["message_index"], original[0]["start"], original[0]["end"])
                != position
                or original[0]["text"] != text
                or original[0]["score"] != score
            ):
                raise ValueError(
                    f"Top CatBoost candidate or score changed on row {dialogue.row_id}"
                )
            replay.append(
                {
                    "row_id": dialogue.row_id,
                    "chat_id": dialogue.chat_id,
                    "vertical": dialogue.vertical,
                    "target": dialogue.target,
                    "candidates": original,
                    "top_candidate": original[0] if original else None,
                    "dialogue_probability": probability,
                    "decision_score": score * probability if text else None,
                    "prediction": prediction,
                }
            )

    total = Counter()
    for stat in counts.values():
        total.update(stat)

    def summarise(stat):
        return {
            **stat,
            "search_misses": stat["price_dialogues"] - stat["covered"],
            "ranking_misses": stat["covered"] - stat["correct_top"],
            "emission_errors": stat["rejected_correct_top"] + stat["false_prices"],
            "exact_coverage": ratio(stat["covered"], stat["price_dialogues"]),
            "top1_given_coverage": ratio(stat["correct_top"], stat["covered"]),
        }

    diagnostic = {name: summarise(stat) for name, stat in counts.items()}
    diagnostic["overall"] = summarise(total)
    return {
        "diagnostic": diagnostic,
        "exact_f1": exact_macro_f1(dialogues, predictions),
        "oracle_none_fixed_top": exact_macro_f1(dialogues, oracle),
    }, replay


def run(config):
    output = Path(config["output_dir"])
    if (output / "metrics.json").exists():
        raise ValueError(f"Use a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    metrics = {"run_id": output.name, "versions": package_versions(), "seconds": {}}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    metrics["git_sha"] = git.stdout.strip() if git.returncode == 0 else None
    with (
        ZipFile(config["reference"]["presence"]) as presence,
        ZipFile(config["reference"]["catboost"]) as catboost,
    ):
        reference = json.loads(presence.read("eval_oof/metrics.json"))
        source_config = yaml.safe_load(presence.read("eval_oof/config.yaml"))
        cutoff = json.loads(presence.read("eval_oof/thresholds.json"))[POLICY]
        decl = json.loads(catboost.read("val_context/metrics.json"))
        if reference["data_sha256"]["val"] != decl["comparison_key"]["data_sha256"]["val"]:
            raise ValueError("Presence scores and CatBoost rankings use different validation data")
        metrics["reference"] = {
            "presence_git_sha": reference["git_sha"],
            "catboost_git_sha": decl["git_sha"],
            "threshold": cutoff,
        }
        metrics["data_sha256"] = reference["data_sha256"]

        at = perf_counter()
        for split, name in (("train", "train_oof_predictions.csv"), ("val", "val_predictions.csv")):
            path = Path(config["data"][split])
            if fingerprint(path) != reference["data_sha256"][split]:
                raise ValueError(f"{path} differs from the dataset used by the reference run")
            dialogues = load_dialogues(path, labelled=True)
            groups = generate(dialogues, source_config["generator"]["mode"])
            scores = read_csv_member(presence, f"eval_oof/{name}")
            ranks = None
            if split == "val":
                ranks = [
                    json.loads(line)
                    for line in catboost.read("val_context/dialogues.jsonl").splitlines()
                ]
            metrics[split], replay = diagnose_split(dialogues, groups, scores, cutoff, ranks)
            if split == "train":
                training_dialogues = dialogues
            else:
                validation_dialogues, validation_scores = dialogues, scores
                with (output / "val_ranked_candidates.jsonl").open("w", encoding="utf8") as stream:
                    for row in replay:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        actual, expected = metrics["val"]["exact_f1"], reference["val"][POLICY]
        if actual["by_vertical"] != expected["by_vertical"] or not isclose(
            actual["macro_f1"],
            expected["macro_f1"],
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Exact-match validation F1 differs from the reference run")
        metrics["seconds"]["replay"] = perf_counter() - at

    at = perf_counter()
    classifier = fit_dialogue_presence(
        training_dialogues, source_config["dialogue_presence"], source_config["seed"]
    )
    dump(classifier, output / "dialogue_presence.joblib")
    probabilities = dialogue_probabilities(classifier, validation_dialogues)
    prediction_changes = sum(
        score_decision(row["top_candidate"], float(row["catboost_score"] or 0), float(prob), cutoff)
        != row[POLICY]
        for row, prob in zip(validation_scores, probabilities)
    )
    metrics["refit_checkpoint"] = {
        "val_decision_changes_using_frozen_catboost": prediction_changes,
        "max_absolute_probability_difference": max(
            abs(float(prob) - float(row["dialogue_probability"]))
            for row, prob in zip(validation_scores, probabilities)
        ),
    }
    metrics["seconds"]["refit_presence"] = perf_counter() - at
    metrics["seconds"]["total"] = perf_counter() - started
    write_json(output / "config.json", {"diagnostic": config, "baseline": source_config})
    write_json(output / "metrics.json", metrics)
    print(f"Replayed validation macro-F1: {metrics['val']['exact_f1']['macro_f1']:.8f}")
    print(f"Artifacts saved to {output}")


def main():
    if sys.argv[1:2] == ["--plain"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--output-dir")
        args = parser.parse_args(sys.argv[2:])
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
        if args.output_dir:
            config["output_dir"] = args.output_dir
        run(config)
        return

    import hydra
    from omegaconf import OmegaConf

    @hydra.main(version_base="1.3", config_path="conf", config_name="encoder_diagnostics")
    def hydra_main(cfg):
        run(OmegaConf.to_container(cfg, resolve=True))

    hydra_main()


if __name__ == "__main__":
    main()

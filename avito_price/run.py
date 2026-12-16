import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import yaml

from .candidates import coverage, covered, generate, load_candidates, save_candidates
from .data import NONE, load_dialogues, write_csv, write_submission
from .metrics import exact_macro_f1, oracle_metrics, ranking_metrics
from .ranking import CatBoostScorer, predict, rank, rule_scores

CONFIG = Path(__file__).with_name("conf") / "baseline.yaml"


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "catboost",
        "hydra-core",
        "joblib",
        "numpy",
        "pandas",
        "PyYAML",
        "scikit-learn",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def setup_output(config, hydra_dir):
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S-%f")
    suffix = f"{config['generator']['mode']}_{config['model']['name']}_{config['stage']}"
    output = Path(config["output_dir"] or hydra_dir or f"runs/{timestamp}_{suffix}")
    if output.exists() and any(output.glob("*.json")):
        raise ValueError(f"Run artifacts already exist in {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def prepare_candidates(config, output, splits, timings):
    paths = {name: Path(config["data"][name]) for name in splits}
    hashes = {name: fingerprint(path) for name, path in paths.items()}
    mode = config["generator"]["mode"]
    candidate_dir = Path(config["candidate_dir"]) if config["candidate_dir"] else None
    if candidate_dir:
        cached = read_json(candidate_dir / "candidate_manifest.json")
        if cached["generator"] != mode or any(
            cached["data_sha256"].get(name) != hashes[name] for name in splits
        ):
            raise ValueError(
                f"Generator or source CSV differs from candidate cache in {candidate_dir}"
            )
    manifest = {"generator": mode, "data_sha256": hashes, "candidate_sha256": {}, "rows": {}}
    dialogues, groups = {}, {}
    for name, path in paths.items():
        started = perf_counter()
        dialogues[name] = load_dialogues(path, labelled=name != "test")
        timings[f"load_{name}"] = perf_counter() - started
        started = perf_counter()
        candidate_path = output / f"{name}_candidates.csv"
        if candidate_dir:
            cached_path = candidate_dir / candidate_path.name
            if cached["candidate_sha256"][name] != fingerprint(cached_path):
                raise ValueError(f"Candidate CSV differs from its manifest in {cached_path}")
            groups[name] = load_candidates(cached_path, dialogues[name])
        else:
            groups[name] = generate(dialogues[name], mode)
        timings[f"candidates_{name}"] = perf_counter() - started
        save_candidates(candidate_path, groups[name])
        manifest["candidate_sha256"][name] = fingerprint(candidate_path)
        manifest["rows"][name] = len(dialogues[name])
    write_json(output / "candidate_manifest.json", manifest)
    return dialogues, groups


def thresholds(decision):
    low, high, steps = (
        decision["min_threshold"],
        decision["max_threshold"],
        decision["threshold_steps"],
    )
    if not 0.0 <= low <= high <= 1.0 or steps < 2:
        raise ValueError("Threshold grid requires at least 2 points between 0 and 1")
    return [low + (high - low) * i / (steps - 1) for i in range(steps)]


def evaluate(dialogues, groups, ranked, decision):
    grid = [
        (threshold, exact_macro_f1(dialogues, predict(ranked, threshold))["macro_f1"])
        for threshold in thresholds(decision)
    ]
    threshold, _ = max(grid, key=lambda point: (point[1], point[0]))
    predictions = predict(ranked, threshold)
    return (
        predictions,
        grid,
        {
            "threshold": threshold,
            "validation": exact_macro_f1(dialogues, predictions),
            "ranking": ranking_metrics(dialogues, ranked),
            "oracle": oracle_metrics(dialogues, groups),
        },
    )


def evaluate_with_price_classifier(config, output, dialogues, groups, ranked, classifier):
    from .price_classifier import evaluate_classifier, price_probabilities

    probabilities = price_probabilities(classifier, dialogues, groups)
    predictions, grid, joint_grid, rows, comparison = evaluate_classifier(
        dialogues,
        ranked,
        probabilities,
        config["price_classifier"],
        thresholds(config["decision"]),
        config["seed"],
    )
    write_csv(
        output / "price_classifier_grid.csv",
        ("price_threshold", "rank_threshold", "calibration_macro_f1"),
        joint_grid,
    )
    write_csv(
        output / "price_classifier_predictions.csv",
        (
            "row_id",
            "chat_id",
            "vertical",
            "partition",
            "target",
            "price_probability",
            "classifier_prediction",
            "rank_score",
            "baseline_prediction",
            "gated_prediction",
        ),
        rows,
    )
    selected = comparison["with_price_classifier"]
    return (
        predictions,
        grid,
        {
            "threshold": selected["rank_threshold"],
            "price_threshold": selected["price_threshold"],
            "validation": exact_macro_f1(dialogues, predictions),
            "ranking": ranking_metrics(dialogues, ranked),
            "oracle": oracle_metrics(dialogues, groups),
            "price_classifier": comparison,
        },
    )


def validation_rows(dialogues, groups, ranked, predictions):
    for dialogue, group, order, prediction in zip(dialogues, groups, ranked, predictions):
        has_gold = covered(dialogue, group)
        if prediction == dialogue.target:
            error = ""
        elif dialogue.target == NONE:
            error = "false_positive_none"
        elif not has_gold:
            error = "gold_not_generated"
        elif order[0].candidate.text != dialogue.target:
            error = "wrong_top_candidate"
        else:
            error = "rejected_gold"
        yield (
            dialogue.row_id,
            dialogue.chat_id,
            dialogue.vertical,
            dialogue.target,
            prediction,
            int(has_gold),
            order[0].candidate.text if order else "",
            order[0].score if order else "",
            error,
        )


def run(config, hydra_dir=None):
    stage = config["stage"]
    splits_by_stage = {
        "generate": ("train", "val", "test"),
        "evaluate": ("train", "val"),
        "full": ("train", "val", "test"),
        "predict": ("test",),
    }
    if (
        stage not in splits_by_stage
        or config["generator"]["mode"] not in {"numeric", "extended"}
        or config["model"]["name"] not in {"rules", "catboost"}
    ):
        raise ValueError("Select a supported stage, generator and model from README.md")
    if (stage == "predict") != bool(config["checkpoint_dir"]):
        raise ValueError("Set checkpoint_dir only for stage=predict")
    classifier_config = config["price_classifier"]
    if classifier_config["enabled"] and (
        classifier_config["threshold_steps"] < 2
        or not 0 < classifier_config["holdout_fraction"] < 1
    ):
        raise ValueError(
            "Use at least two classifier thresholds and a holdout fraction between 0 and 1"
        )

    started = perf_counter()
    output = setup_output(config, hydra_dir)
    config["output_dir"] = str(output)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    timings = {}
    dialogues, groups = prepare_candidates(config, output, splits_by_stage[stage], timings)
    result = {
        "versions": package_versions(),
        "source_sha256": {
            file.name: fingerprint(file) for file in sorted(Path(__file__).parent.glob("*.py"))
        },
        "split_rows": {split: len(rows) for split, rows in dialogues.items()},
        "coverage": {
            split: coverage(dialogues[split], groups[split])
            for split in ("train", "val")
            if split in dialogues
        },
    }

    if stage != "generate":
        scorer, threshold = fit_or_load(config, output, dialogues, groups, timings)
        classifier, price_threshold = None, None
        if classifier_config["enabled"]:
            classifier, price_threshold = fit_or_load_price_classifier(
                config, output, dialogues, groups, timings
            )
        if stage in {"evaluate", "full"}:
            phase = perf_counter()
            ranked = rank(groups["val"], scorer(dialogues["val"], groups["val"]))
            if classifier is not None:
                predictions, grid, metrics = evaluate_with_price_classifier(
                    config,
                    output,
                    dialogues["val"],
                    groups["val"],
                    ranked,
                    classifier,
                )
                price_threshold = metrics["price_threshold"]
            else:
                predictions, grid, metrics = evaluate(
                    dialogues["val"], groups["val"], ranked, config["decision"]
                )
            timings["validation"] = perf_counter() - phase
            threshold = metrics["threshold"]
            result.update(metrics)
            write_csv(output / "threshold_grid.csv", ("threshold", "macro_f1"), grid)
            rows = list(validation_rows(dialogues["val"], groups["val"], ranked, predictions))
            fields = (
                "row_id",
                "chat_id",
                "vertical",
                "target",
                "prediction",
                "covered",
                "top_candidate",
                "top_score",
                "error",
            )
            write_csv(output / "val_predictions.csv", fields, rows)
            write_csv(output / "val_errors.csv", fields, (row for row in rows if row[-1]))
            result["validation_errors"] = dict(Counter(row[-1] for row in rows if row[-1]))
        if stage in {"predict", "full"}:
            phase = perf_counter()
            ranked = rank(groups["test"], scorer(dialogues["test"], groups["test"]))
            if classifier is not None:
                from .price_classifier import gate_ranked, price_probabilities

                probabilities = price_probabilities(classifier, dialogues["test"], groups["test"])
                ranked = gate_ranked(ranked, probabilities, price_threshold)
                result["price_threshold"] = price_threshold
            predictions = predict(ranked, threshold)
            write_submission(output / "answer.csv", dialogues["test"], predictions)
            timings["test_prediction"] = perf_counter() - phase
            result["threshold"] = threshold
            result["test_predictions"] = {"rows": len(predictions), "none": predictions.count(NONE)}

    timings["total"] = perf_counter() - started
    result["seconds"] = timings
    write_json(output / "metrics.json", result)
    print(f"Run saved to {output}")
    if "price_classifier" in result:
        comparison = result["price_classifier"]
        print(
            f"Holdout macro-F1, base: {comparison['baseline']['holdout']['macro_f1']:.6f}, "
            f"with classifier: {comparison['with_price_classifier']['holdout']['macro_f1']:.6f}"
        )
    elif "validation" in result:
        print(
            f"Validation macro-F1: {result['validation']['macro_f1']:.6f}, threshold: {result['threshold']:.3f}"
        )


def fit_or_load(config, output, dialogues, groups, timings):
    model_name = config["model"]["name"]
    model = CatBoostScorer(config["model"], config["seed"]) if model_name == "catboost" else None
    threshold = None
    if config["stage"] == "predict":
        checkpoint = Path(config["checkpoint_dir"])
        with (checkpoint / "config.yaml").open(encoding="utf-8") as stream:
            previous = yaml.safe_load(stream)
        if previous["model"] != config["model"] or previous["generator"] != config["generator"]:
            raise ValueError(
                "Predict requires the same generator and model settings as the checkpoint"
            )
        previous_classifier = previous.get("price_classifier", {})
        if (
            previous_classifier.get("enabled", False) != config["price_classifier"]["enabled"]
            or previous_classifier.get("enabled")
            and previous_classifier != config["price_classifier"]
        ):
            raise ValueError(
                "Predict requires the same price classifier settings as the checkpoint"
            )
        threshold = read_json(checkpoint / "metrics.json")["threshold"]
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Invalid checkpoint threshold in {checkpoint}")
        if model:
            model.model.load_model(str(checkpoint / "model.cbm"))
    elif model:
        started = perf_counter()
        model.fit(dialogues["train"], groups["train"])
        model.model.save_model(str(output / "model.cbm"))
        timings["train_model"] = perf_counter() - started
    return (model.score if model else rule_scores), threshold


def fit_or_load_price_classifier(config, output, dialogues, groups, timings):
    from joblib import dump, load

    from .price_classifier import fit_classifier

    if config["stage"] == "predict":
        checkpoint = Path(config["checkpoint_dir"])
        threshold = read_json(checkpoint / "metrics.json")["price_threshold"]
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Invalid price classifier threshold in {checkpoint}")
        return load(checkpoint / "price_classifier.joblib"), threshold

    started = perf_counter()
    model = fit_classifier(
        dialogues["train"], groups["train"], config["price_classifier"], config["seed"]
    )
    dump(model, output / "price_classifier.joblib")
    timings["train_price_classifier"] = perf_counter() - started
    return model, None


def plain_main(args):
    parser = argparse.ArgumentParser(
        description="Run a single baseline experiment from the Hydra YAML offline"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    overrides = parser.parse_args(args).overrides
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config.pop("hydra")
    for override in overrides:
        key, separator, value = override.partition("=")
        section = config
        *parents, name = key.split(".")
        for parent in parents:
            section = section.get(parent) if isinstance(section, dict) else None
        if not separator or not isinstance(section, dict) or name not in section:
            parser.error(f"Unknown override: {override}")
        section[name] = yaml.safe_load(value)
    run(config)


def main():
    if sys.argv[1:2] == ["--plain"]:
        plain_main(sys.argv[2:])
        return

    import hydra
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    @hydra.main(version_base="1.3", config_path="conf", config_name="baseline")
    def hydra_main(config):
        run(
            OmegaConf.to_container(config, resolve=True),
            hydra_dir=HydraConfig.get().runtime.output_dir,
        )

    hydra_main()


if __name__ == "__main__":
    main()

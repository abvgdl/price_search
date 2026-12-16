import math
import re

import numpy as np
from pandas import DataFrame
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .candidates import NEGOTIATION, PLACEHOLDER
from .data import NONE, VERTICALS
from .metrics import exact_macro_f1
from .ranking import CURRENCY_HINT, predict

COUNT_FEATURES = ("buyer_messages", "candidates", "candidate_messages", "currency", "negotiation")
DIGITS = re.compile(r"\d+")


def dialogue_features(dialogues, groups):
    if len(dialogues) != len(groups):
        raise ValueError("The price classifier requires one candidate group per dialogue")
    rows = []
    for dialogue, candidates in zip(dialogues, groups):
        messages = [message.text for message in dialogue.messages if not message.side]
        text = "\n [SEP] \n".join(PLACEHOLDER.sub(" ", message) for message in messages)
        rows.append(
            {
                "text": DIGITS.sub("0", text),
                "vertical": dialogue.vertical,
                "buyer_messages": math.log1p(len(messages)),
                "candidates": math.log1p(len(candidates)),
                "candidate_messages": math.log1p(
                    len({candidate.message_index for candidate in candidates})
                ),
                "currency": int(
                    any(CURRENCY_HINT.search(candidate.text) for candidate in candidates)
                ),
                "negotiation": int(any(NEGOTIATION.search(message) for message in messages)),
            }
        )
    return DataFrame(rows)


def price_labels(dialogues):
    if any(dialogue.target is None for dialogue in dialogues):
        raise ValueError(
            "The price classifier requires labelled dialogues for training and evaluation"
        )
    return np.asarray([dialogue.target != NONE for dialogue in dialogues])


def fit_classifier(dialogues, groups, config, seed):
    common = {"min_df": config["min_df"], "sublinear_tf": True, "dtype": np.float64}
    features = ColumnTransformer(
        [
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common), "text"),
            ("words", TfidfVectorizer(ngram_range=(1, 2), **common), "text"),
            ("vertical", OneHotEncoder(handle_unknown="ignore"), ["vertical"]),
            ("counts", "passthrough", list(COUNT_FEATURES)),
        ]
    )
    model = make_pipeline(
        features,
        LogisticRegression(
            C=config["c"],
            solver="liblinear",
            max_iter=500,
            random_state=seed,
        ),
    )
    return model.fit(dialogue_features(dialogues, groups), price_labels(dialogues))


def price_probabilities(model, dialogues, groups):
    if not dialogues and not groups:
        return np.empty(0)
    return model.predict_proba(dialogue_features(dialogues, groups))[:, 1]


def gate_ranked(ranked, probabilities, price_threshold):
    if len(ranked) != len(probabilities):
        raise ValueError("The price gate requires one probability per dialogue")
    return [group if prob >= price_threshold else [] for group, prob in zip(ranked, probabilities)]


def classifier_metrics(truth, probabilities, threshold):
    predicted = probabilities >= threshold
    tn, fp, fn, tp = (
        int(value) for value in confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    )
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "binary_macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "f1_price": float(f1_score(truth, predicted, zero_division=0)),
        "precision_price": tp / (tp + fp) if tp + fp else 0.0,
        "recall_price": tp / (tp + fn) if tp + fn else 0.0,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def extraction_errors(dialogues, predictions):
    errors = {field: 0 for field in ("false_price", "missed_price", "wrong_span")}
    for dialogue, prediction in zip(dialogues, predictions):
        if dialogue.target == NONE and prediction != NONE:
            errors["false_price"] += 1
        elif dialogue.target != NONE and prediction == NONE:
            errors["missed_price"] += 1
        elif dialogue.target != prediction:
            errors["wrong_span"] += 1
    return errors


def evaluate_classifier(dialogues, ranked, probabilities, config, rank_thresholds, seed):
    # Calibrate both variants on the same rows and measure on the untouched half.
    truth = price_labels(dialogues)
    strata = [f"{dialogue.vertical}_{label}" for dialogue, label in zip(dialogues, truth)]
    calibration, holdout = train_test_split(
        np.arange(len(dialogues)),
        test_size=config["holdout_fraction"],
        random_state=seed,
        stratify=strata,
    )
    calibration_dialogues = [dialogues[i] for i in calibration]
    calibration_ranked = [ranked[i] for i in calibration]
    cal_prob = probabilities[calibration]

    price_grid = np.linspace(0.0, 1.0, config["threshold_steps"]).tolist()
    binary_threshold = max(
        price_grid,
        key=lambda threshold: (
            f1_score(
                truth[calibration],
                cal_prob >= threshold,
                average="macro",
                zero_division=0,
            ),
            threshold,
        ),
    )
    joint_grid = []
    for price_threshold in price_grid:
        filtered = gate_ranked(calibration_ranked, cal_prob, price_threshold)
        for rank_threshold in rank_thresholds:
            score = exact_macro_f1(calibration_dialogues, predict(filtered, rank_threshold))[
                "macro_f1"
            ]
            joint_grid.append((price_threshold, rank_threshold, score))
    baseline_grid = [
        (rank_threshold, score)
        for price_threshold, rank_threshold, score in joint_grid
        if price_threshold == 0.0
    ]
    base_threshold, base_score = max(baseline_grid, key=lambda point: (point[1], point[0]))
    price_threshold, rank_threshold, joint_score = max(
        joint_grid, key=lambda point: (point[2], -point[0], point[1])
    )

    holdout_dialogues = [dialogues[i] for i in holdout]
    with_candidates = [i for i in holdout if ranked[i]]
    binary_by_vertical = {}
    for vertical in VERTICALS:
        indices = [i for i in holdout if dialogues[i].vertical == vertical]
        if len(np.unique(truth[indices])) == 2:
            binary_by_vertical[vertical] = classifier_metrics(
                truth[indices], probabilities[indices], binary_threshold
            )

    baseline_predictions = predict(ranked, base_threshold)
    gated_predictions = predict(gate_ranked(ranked, probabilities, price_threshold), rank_threshold)
    baseline_holdout = [baseline_predictions[i] for i in holdout]
    gated_holdout = [gated_predictions[i] for i in holdout]
    metrics = {
        "calibration_rows": len(calibration),
        "holdout_rows": len(holdout),
        "price_classification": classifier_metrics(
            truth[holdout], probabilities[holdout], binary_threshold
        ),
        "price_classification_at_0_5": classifier_metrics(
            truth[holdout], probabilities[holdout], 0.5
        ),
        "price_classification_by_vertical": binary_by_vertical,
        "baseline": {
            "rank_threshold": base_threshold,
            "calibration_macro_f1": base_score,
            "holdout": exact_macro_f1(holdout_dialogues, baseline_holdout),
            "errors": extraction_errors(holdout_dialogues, baseline_holdout),
        },
        "with_price_classifier": {
            "rank_threshold": rank_threshold,
            "price_threshold": price_threshold,
            "calibration_macro_f1": joint_score,
            "holdout": exact_macro_f1(holdout_dialogues, gated_holdout),
            "errors": extraction_errors(holdout_dialogues, gated_holdout),
        },
    }
    if len(np.unique(truth[with_candidates])) == 2:
        metrics["price_classification_with_candidates"] = classifier_metrics(
            truth[with_candidates],
            probabilities[with_candidates],
            binary_threshold,
        )
    holdout_indices = set(holdout)
    rows = [
        (
            dialogue.row_id,
            dialogue.chat_id,
            dialogue.vertical,
            "holdout" if i in holdout_indices else "calibration",
            dialogue.target,
            float(probabilities[i]),
            "PRICE" if probabilities[i] >= binary_threshold else NONE,
            ranked[i][0].score if ranked[i] else "",
            baseline_predictions[i],
            gated_predictions[i],
        )
        for i, dialogue in enumerate(dialogues)
    ]
    return gated_predictions, baseline_grid, joint_grid, rows, metrics

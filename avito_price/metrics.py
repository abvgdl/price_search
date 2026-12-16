from .data import NONE, VERTICALS


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def f1_score(correct, predicted, targets):
    return ratio(2 * correct, predicted + targets)


def exact_macro_f1(dialogues, predictions):
    if len(dialogues) != len(predictions) or any(d.target is None for d in dialogues):
        raise ValueError("F1 requires one prediction per labelled row")
    counts = {vertical: dict(correct=0, predicted=0, targets=0) for vertical in VERTICALS}
    for dialogue, prediction in zip(dialogues, predictions):
        stats = counts[dialogue.vertical]
        stats["correct"] += prediction != NONE and prediction == dialogue.target
        stats["predicted"] += prediction != NONE
        stats["targets"] += dialogue.target != NONE
    for stats in counts.values():
        stats["f1"] = f1_score(**stats)
        stats["precision"] = ratio(stats["correct"], stats["predicted"])
        stats["recall"] = ratio(stats["correct"], stats["targets"])
    return {
        "macro_f1": sum(stats["f1"] for stats in counts.values()) / len(VERTICALS),
        "by_vertical": counts,
    }


def ranking_metrics(dialogues, ranked, ks=(1, 3, 5)):
    first_gold = {name: [] for name in (*VERTICALS, "overall")}
    for dialogue, group in zip(dialogues, ranked):
        if dialogue.target in (None, NONE):
            continue
        position = next(
            (i for i, item in enumerate(group, start=1) if item.candidate.text == dialogue.target),
            0,
        )
        first_gold[dialogue.vertical].append(position)
        first_gold["overall"].append(position)

    result = {}
    for name, positions in first_gold.items():
        covered = [i for i in positions if i]
        result[name] = {
            "price_dialogues": len(positions),
            "covered_dialogues": len(covered),
            "mrr": ratio(sum(1 / i for i in covered), len(positions)),
            "mrr_given_coverage": ratio(sum(1 / i for i in covered), len(covered)),
            "recall_at_k": {
                k: ratio(sum(0 < i <= k for i in positions), len(positions)) for k in ks
            },
            "recall_at_k_given_coverage": {
                k: ratio(sum(i <= k for i in covered), len(covered)) for k in ks
            },
        }
    return result


def oracle_metrics(dialogues, groups):
    predictions = [
        d.target if d.target != NONE and any(c.text == d.target for c in group) else NONE
        for d, group in zip(dialogues, groups)
    ]
    return exact_macro_f1(dialogues, predictions)

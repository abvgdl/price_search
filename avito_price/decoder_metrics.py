from .data import NONE, VERTICALS
from .metrics import exact_macro_f1, ratio


def paired_interval(dialogues, control, predictions, replicates, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    differences = np.zeros(replicates)
    for vertical in VERTICALS:
        rows = np.asarray(
            [
                (
                    d.target != NONE,
                    before != NONE,
                    before == d.target != NONE,
                    after != NONE,
                    after == d.target != NONE,
                )
                for d, before, after in zip(dialogues, control, predictions)
                if d.vertical == vertical
            ],
            dtype=np.int16,
        )
        if not len(rows):
            continue
        for start in range(0, replicates, 256):
            stop = min(start + 256, replicates)
            totals = rows[rng.integers(len(rows), size=(stop - start, len(rows)))].sum(axis=1)
            before, after = totals[:, 0] + totals[:, 1], totals[:, 0] + totals[:, 3]
            base_f1 = np.divide(
                2 * totals[:, 2], before, out=np.zeros(len(totals)), where=before != 0
            )
            new_f1 = np.divide(2 * totals[:, 4], after, out=np.zeros(len(totals)), where=after != 0)
            differences[start:stop] += (new_f1 - base_f1) / len(VERTICALS)
    return [float(value) for value in np.quantile(differences, (0.025, 0.975))]


def compare(dialogues, rows, answers, k, replicates=10000, seed=42):
    if not len(dialogues) == len(rows) == len(answers):
        raise ValueError("Every row must have a decoder result or an explicit fallback")
    base = [row["baseline"] for row in rows]
    after = [item["prediction"] for item in answers]
    if any((before == NONE) != (value == NONE) for before, value in zip(base, after)):
        raise ValueError("The decoder changed the frozen NONE decision")
    result = {
        "baseline": exact_macro_f1(dialogues, base),
        "decoder": exact_macro_f1(dialogues, after),
    }
    result["delta"] = result["decoder"]["macro_f1"] - result["baseline"]["macro_f1"]
    counts = {}
    for group in (*VERTICALS, "overall"):
        cases = [
            (d, row, answer)
            for d, row, answer in zip(dialogues, rows, answers)
            if group in (d.vertical, "overall")
        ]
        covered = [
            (d, row, answer)
            for d, row, answer in cases
            if d.target != NONE and any(c["text"] == d.target for c in row["candidates"][:k])
        ]
        gated_covered = [(d, row, answer) for d, row, answer in covered if row["emit"]]
        called = sum(answer["status"] in ("ok", "invalid") for _, _, answer in cases)
        invalid = sum(answer["status"] == "invalid" for _, _, answer in cases)
        counts[group] = {
            "rows": len(cases),
            "emitted": sum(row["emit"] for _, row, _ in cases),
            "shortlist_covered": len(covered),
            "gated_shortlist_covered": len(gated_covered),
            "baseline_top1": sum(row["candidates"][0]["text"] == d.target for d, row, _ in covered),
            "decoder_top1": sum(
                (answer["prediction"] if row["emit"] else row["candidates"][0]["text"]) == d.target
                for d, row, answer in covered
            ),
            "baseline_gated_top1": sum(row["baseline"] == d.target for d, row, _ in gated_covered),
            "decoder_gated_top1": sum(
                answer["prediction"] == d.target for d, _, answer in gated_covered
            ),
            "improved": sum(
                d.target != NONE
                and row["baseline"] != d.target
                and answer["prediction"] == d.target
                for d, row, answer in cases
            ),
            "worsened": sum(
                d.target != NONE
                and row["baseline"] == d.target
                and answer["prediction"] != d.target
                for d, row, answer in cases
            ),
            "calls": called,
            "call_rate": ratio(called, len(cases)),
            "invalid": invalid,
            "invalid_rate": ratio(invalid, called),
            "context_skips": sum(answer["status"] == "context_limit" for _, _, answer in cases),
        }
    result["counts"] = counts
    if replicates:
        result["bootstrap_ci95"] = paired_interval(dialogues, base, after, replicates, seed)
    return result


def score_margin(row, k):
    if not row["emit"]:
        return None
    first, *rest = row["candidates"][:k]
    other = next((candidate for candidate in rest if candidate["text"] != first["text"]), None)
    return first["score"] - other["score"] if other is not None else None


def cascade_answers(rows, answers, k, threshold):
    result = []
    for row, answer in zip(rows, answers):
        margin = score_margin(row, k)
        result.append(
            answer
            if margin is not None and margin <= threshold
            else {"prediction": row["baseline"], "status": "cascade_bypass"}
        )
    return result


def choose_cascade(dialogues, rows, answers, k, grid, tolerance):
    full = compare(dialogues, rows, answers, k, replicates=0)
    if full["delta"] <= 0:
        return None
    options = []
    for threshold in grid:
        trial = compare(
            dialogues, rows, cascade_answers(rows, answers, k, threshold), k, replicates=0
        )
        if trial["delta"] > 0 and trial["delta"] >= full["delta"] - tolerance:
            options.append(
                {
                    "threshold": threshold,
                    "calls": trial["counts"]["overall"]["calls"],
                    "pilot_delta": trial["delta"],
                }
            )
    return (
        min(options, key=lambda x: (x["calls"], -x["pilot_delta"], x["threshold"]))
        if options
        else None
    )

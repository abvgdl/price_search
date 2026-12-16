import json
from collections import Counter

from .candidates import Candidate
from .data import NONE, VERTICALS
from .metrics import exact_macro_f1
from .ranking import candidate_features

POLICIES = {
    "catboost_original": ("catboost_ranking", "baseline_original"),
    "catboost_recalibrated": ("catboost_ranking", "catboost"),
    "encoder_at_catboost_cutoff": ("encoder_ranking", "catboost"),
    "encoder": ("encoder_ranking", "encoder"),
}
SIGNALS = (
    "log_amount_from_max",
    "candidate_position",
    "buyer_messages_after",
    "seller_log_amount_distance",
    "negotiation",
    "budget",
    "offer_before",
    "offer_after",
    "seller_price_before",
    "seller_price_after",
)


def without_score(row):
    return Candidate(**{key: value for key, value in row.items() if key != "score"})


def compare_decisions(dialogues, rankings, thresholds, audit_path):
    if len(dialogues) != len(rankings):
        raise ValueError("The saved rankings must cover every validation row")
    sections = (*VERTICALS, "overall")
    counts = {name: {section: Counter() for section in sections} for name in POLICIES}
    transitions = {section: Counter() for section in sections}
    predictions = {name: [] for name in POLICIES}
    with audit_path.open("w", encoding="utf-8") as stream:
        for dialogue, row in zip(dialogues, rankings):
            if (dialogue.row_id, dialogue.chat_id, dialogue.vertical, dialogue.target) != tuple(
                row[key] for key in ("row_id", "chat_id", "vertical", "target")
            ):
                raise ValueError(f"Ranking row differs from validation row {dialogue.row_id}")
            candidates = [without_score(item) for item in row["catboost_ranking"]]
            if Counter(candidates) != Counter(
                without_score(item) for item in row["encoder_ranking"]
            ):
                raise ValueError(f"Rankers used different candidates on row {dialogue.row_id}")

            gold = dialogue.target
            has_price = gold != NONE
            outcomes = {}
            for name, (ranking, threshold) in POLICIES.items():
                top = row[ranking][0] if row[ranking] else None
                score = top["score"] * row["dialogue_probability"] if top else None
                answer = (
                    top["text"] if score is not None and score >= thresholds[threshold] else NONE
                )
                if name in row["predictions"] and answer != row["predictions"][name]:
                    raise ValueError(
                        f"Decision replay differed for {name} on row {dialogue.row_id}"
                    )
                exact_top = has_price and top is not None and top["text"] == gold
                exact = has_price and answer == gold
                false_price = not has_price and answer != NONE
                outcomes[name] = {
                    "top": top,
                    "decision_score": score,
                    "answer": answer,
                    "exact_top": exact_top,
                    "exact": exact,
                    "false_price": false_price,
                }
                predictions[name].append(answer)
                for section in (dialogue.vertical, "overall"):
                    counts[name][section].update(
                        {
                            "price_dialogues": has_price,
                            "none_dialogues": not has_price,
                            "exact_top": exact_top,
                            "exact_answers": exact,
                            "exact_top_to_none": exact_top and answer == NONE,
                            "false_prices": false_price,
                            "wrong_span": has_price and answer not in (NONE, gold),
                            "none_with_gold_price": has_price and answer == NONE,
                        }
                    )

            old, new = outcomes["catboost_recalibrated"], outcomes["encoder"]
            for section in (dialogue.vertical, "overall"):
                transitions[section].update(
                    {
                        "top_corrected": new["exact_top"] and not old["exact_top"],
                        "top_broken": old["exact_top"] and not new["exact_top"],
                        "new_false_prices": new["false_price"] and not old["false_price"],
                        "removed_false_prices": old["false_price"] and not new["false_price"],
                        "exact_to_none_same_exact_top": old["exact"]
                        and new["exact_top"]
                        and new["answer"] == NONE,
                        "none_to_exact_same_exact_top": new["exact"]
                        and old["exact_top"]
                        and old["answer"] == NONE,
                        "exact_to_none_after_top_broke": old["exact"]
                        and not new["exact_top"]
                        and new["answer"] == NONE,
                    }
                )

            audit_row = {
                key: row[key] for key in ("row_id", "vertical", "target", "dialogue_probability")
            }
            audit_row["outcomes"] = outcomes
            if old["exact_top"] != new["exact_top"]:
                features = dict(
                    zip(candidates, candidate_features(dialogue, candidates, seller_context=True))
                )
                audit_row["ranking_signals"] = {
                    name: {key: features[without_score(result["top"])][key] for key in SIGNALS}
                    for name, result in (("catboost", old), ("encoder", new))
                }
            stream.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

    return {
        "counts": counts,
        "encoder_vs_recalibrated_catboost": transitions,
        "val": {name: exact_macro_f1(dialogues, answers) for name, answers in predictions.items()},
    }

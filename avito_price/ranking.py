import math
import re
from dataclasses import dataclass

from .candidates import NEGOTIATION, Candidate, numeric_spans
from .data import NONE

BUDGET = re.compile(
    r"бюджет|максим|предел|потян|рассчитыва|готов[аы]?\s+(?:дать|заплат|куп|взять)", re.I
)
OFFER = re.compile(r"забер|возьм|отда|уступ|устро|соглас|куплю|заплач|\bза\s*$|\bдо\s*$", re.I)
DETAIL = re.compile(
    r"км|г\s*в|мм|кг|кв\b|метр|год|размер|штук|час|этаж|телефон|артикул|\bул\.", re.I
)
CURRENCY_HINT = re.compile(r"₽|\$|€|руб|тыс|млн|лям|(?:\d\s*[крмktр])(?:\W|$)", re.I)
SELLER_PRICE = re.compile(r"цен[ауые]|руб|₽|бюджет|торг|дорог|отда|забер|\bза\b|\bдо\b", re.I)
OPEN_PRICE = re.compile(r"год|км|литр|метр|размер|телефон", re.I)


def log_amount(candidate):
    value = candidate.value
    return math.log1p(value) if value is not None and math.isfinite(value) and value >= 0 else -1.0


def candidate_features(dialogue, candidates, seller_context):
    if not candidates:
        return []
    messages = dialogue.messages
    buyer_indices = [index for index, message in enumerate(messages) if not message.side]
    seller_text = (
        "\n".join(message.text for message in messages if message.side) if seller_context else ""
    )
    seller_amounts = []
    if seller_context:
        for message in messages:
            if not message.side:
                continue
            for start, end, amount, kind in numeric_spans(message.text):
                if (
                    amount
                    and math.isfinite(amount)
                    and (
                        CURRENCY_HINT.search(message.text[start:end])
                        or SELLER_PRICE.search(message.text)
                    )
                    and not OPEN_PRICE.search(message.text[max(0, start - 12) : end + 10])
                ):
                    seller_amounts.append(math.log1p(amount))
    candidates_by_message = {}
    for candidate in candidates:
        candidates_by_message.setdefault(candidate.message_index, []).append(candidate)
    largest_amount = max(map(log_amount, candidates))
    features = []
    for candidate in candidates:
        message_index = candidate.message_index
        message = messages[message_index].text
        before = message[max(0, candidate.start - 55) : candidate.start].rstrip()
        after = message[candidate.end : candidate.end + 45].lstrip()
        nearby = f"{before} {candidate.text} {after}"
        previous_seller = ""
        next_seller = ""
        if seller_context:
            previous_seller = next(
                (msg.text for msg in reversed(messages[:message_index]) if msg.side), ""
            )
            next_seller = next((msg.text for msg in messages[message_index + 1 :] if msg.side), "")
        amount = log_amount(candidate)
        features.append(
            {
                "vertical": dialogue.vertical,
                "kind": candidate.kind,
                "log_amount": amount,
                "log_amount_from_max": amount - largest_amount,
                "candidate_length": len(candidate.text),
                "digit_count": sum(char.isdigit() for char in candidate.text),
                "candidate_count": len(candidates),
                "message_candidate_count": len(candidates_by_message[message_index]),
                "dialogue_length": len(messages),
                "buyer_messages": len(buyer_indices),
                "buyer_messages_after": sum(index > message_index for index in buyer_indices),
                "candidate_position": candidate.start / len(message),
                "message_length": len(message),
                "bare_message": not (before or after.strip(" .!?")),
                "question": "?" in message,
                "amount_unit": bool(CURRENCY_HINT.search(candidate.text)),
                "unit_after_span": bool(CURRENCY_HINT.search(candidate.text + after[:10])),
                "negotiation": bool(NEGOTIATION.search(nearby)),
                "budget": bool(BUDGET.search(message)),
                "offer_before": bool(OFFER.search(before)),
                "offer_after": bool(OFFER.search(after)),
                "item_detail_after": bool(DETAIL.search(after[:18])),
                "year_value": candidate.value is not None and 1900 <= candidate.value <= 2030,
                "starts_with_digit": candidate.text[0].isdigit(),
                "number_right_after": after[:1].isdigit(),
                "number_left_before": before[-1:].isdigit(),
                "seller_log_amount_distance": min(
                    (abs(amount - value) for value in seller_amounts), default=-1.0
                ),
                "seller_price_before": bool(SELLER_PRICE.search(previous_seller)),
                "seller_price_after": bool(SELLER_PRICE.search(next_seller)),
                "seller_mentioned_price": bool(SELLER_PRICE.search(seller_text)),
            }
        )
    return features


def rule_scores(dialogues, groups):
    scores = []
    for dialogue, candidates in zip(dialogues, groups):
        group_scores = []
        for candidate, features in zip(candidates, candidate_features(dialogue, candidates, False)):
            score = 0.35
            score += 0.22 * features["negotiation"] + 0.16 * features["budget"]
            score += 0.17 * features["amount_unit"] + 0.06 * features["offer_before"]
            score += 0.08 * features["bare_message"] + 0.03 / (1 + features["buyer_messages_after"])
            score -= 0.20 * features["item_detail_after"] + 0.14 * features["year_value"]
            score -= 0.08 * (features["unit_after_span"] and not features["amount_unit"])
            score -= 0.03 * (candidate.kind == "range")
            group_scores.append(min(1.0, max(0.0, score)))
        scores.append(group_scores)
    return scores


class CatBoostScorer:
    def __init__(self, config, seed):
        from catboost import CatBoostClassifier

        self.seller_context = config["seller_context"]
        self.model = CatBoostClassifier(
            iterations=config["iterations"],
            depth=config["depth"],
            learning_rate=config["learning_rate"],
            thread_count=config["threads"],
            random_seed=seed,
            loss_function="Logloss",
            task_type="CPU",
            allow_writing_files=False,
            verbose=False,
        )

    def fit(self, dialogues, groups):
        from pandas import DataFrame

        features, labels, weights = [], [], []
        for dialogue, candidates in zip(dialogues, groups):
            if dialogue.target is None:
                raise ValueError("CatBoost requires labelled training dialogues")
            candidate_labels = [
                dialogue.target != NONE and c.text == dialogue.target for c in candidates
            ]
            if not candidate_labels or (dialogue.target != NONE and not any(candidate_labels)):
                continue
            features.extend(candidate_features(dialogue, candidates, self.seller_context))
            labels.extend(candidate_labels)
            positives = sum(candidate_labels)
            negatives = len(candidates) - positives
            weights.extend(1.0 / (positives if label else negatives) for label in candidate_labels)
        self.model.fit(
            DataFrame(features), labels, cat_features=["vertical", "kind"], sample_weight=weights
        )

    def score(self, dialogues, groups):
        from pandas import DataFrame

        features = [
            row
            for dialogue, group in zip(dialogues, groups)
            for row in candidate_features(dialogue, group, self.seller_context)
        ]
        if not features:
            return [[] for _ in groups]
        scores = self.model.predict_proba(DataFrame(features))[:, 1].tolist()
        result = []
        start = 0
        for group in groups:
            end = start + len(group)
            result.append(scores[start:end])
            start = end
        return result


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float


def rank(groups, scores):
    if len(groups) != len(scores) or any(
        len(group) != len(values) for group, values in zip(groups, scores)
    ):
        raise ValueError("ranking requires one score per candidate")
    return [
        sorted(
            (Ranked(c, s) for c, s in zip(group, values)),
            key=lambda item: (
                item.score,
                item.candidate.message_index,
                log_amount(item.candidate),
                len(item.candidate.text),
                -item.candidate.start,
            ),
            reverse=True,
        )
        for group, values in zip(groups, scores)
    ]


def predict(ranked, threshold):
    return [
        group[0].candidate.text if group and group[0].score >= threshold else NONE
        for group in ranked
    ]

import csv
import math
import re
from dataclasses import astuple, dataclass, fields
from typing import Optional

from .data import NONE, VERTICALS, write_csv
from .metrics import ratio

SPACE = r"[ \t\u00a0\u202f]"
WORD = r"[а-яёa-z]"
THOUSAND = r"тысяч(?:а|и|у|ей|ами)?|тыщ[аиу]?|тыс|к|k|т(?:р|\.[ \t]*р|[ \t]+р)?"
MILLION = r"миллион(?:а|ов)?|млн|мл|мил|лям(?:а|ов)?|м"
CURRENCY = r"₽|\$|€|руб(?:лей|ля|ль)?|р|rub|доллар(?:а|ов)?"
UNIT = rf"(?:{THOUSAND}|{MILLION})(?!{WORD})"
MONEY = rf"(?:{CURRENCY})(?!{WORD})"
NUMBER = r"(?:\d{1,4}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+(?:[.,]\d+)*)"
NUMERIC = re.compile(
    rf"(?<![\w])(?P<base>{NUMBER})"
    rf"(?:(?P<scale>{SPACE}*(?:{UNIT})))?(?:(?P<currency>{SPACE}*(?:{MONEY})))?"
    r"(?!\d)",
    re.I,
)
RANGE_JOIN = re.compile(r"[ \t]*[-–—−][ \t]*|[ \t]+до[ \t]+", re.I)
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#[0-9]+)?>")
NEGOTIATION = re.compile(
    r"цен[ауые]|руб|бюджет|торг|дорог|готов|отда|возьм|забер|куп|заплач|"
    r"предлож|максим|предел|скид|уступ|устро|соглас|потян|\bза\b|\bдо\b|\bесть\b",
    re.I,
)


def make_words():
    groups = {
        1: "один одна одну одной единичку",
        2: "два две двух",
        3: "три трех трёх",
        4: "четыре четырех четырёх",
        5: "пять пяти пятёрка пятёрку пятерку",
        6: "шесть шести",
        7: "семь семи",
        8: "восемь восьми",
        9: "девять девяти",
        10: "десять десятка десятку",
        11: "одиннадцать",
        12: "двенадцать",
        13: "тринадцать",
        14: "четырнадцать",
        15: "пятнадцать",
        16: "шестнадцать",
        17: "семнадцать",
        18: "восемнадцать",
        19: "девятнадцать",
        20: "двадцать",
        30: "тридцать",
        40: "сорок",
        50: "пятьдесят пятьсят полтинник полтос",
        60: "шестьдесят",
        70: "семьдесят",
        80: "восемьдесят",
        90: "девяносто",
        100: "сто сотка сотку сотни сотню",
        200: "двести двухсот",
        250: "двестиписят",
        300: "триста трёхсот трехсот",
        400: "четыреста",
        500: "пятьсот пятисот",
        600: "шестьсот",
        700: "семьсот",
        800: "восемьсот",
        900: "девятьсот",
        1.5: "полтора полторы",
        500000: "полмиллиона",
        1000000: "лямон лимон мильон милион",
    }
    return {word: value for value, spelling in groups.items() for word in spelling.split()}


WORDS = make_words()
WORD_SCALES = {
    word: value
    for value, spelling in [
        (100, "сотен сотня сотни"),
        (1000, "тысяча тысячи тысячу тысяч тыща тыщи тыщу тыщ тыс"),
        (1000000, "миллион миллиона миллионов млн лям ляма лямов"),
    ]
    for word in spelling.split()
}
WORD_TOKEN = re.compile(r"[а-яё]+", re.I)
BARE_WORD_ZONES = re.compile(r"(?<!\w)(?:за|до|бюджет|максимум|готов|готова)\s*[:=]?\s*$", re.I)


@dataclass(frozen=True)
class Candidate:
    row_id: int
    chat_id: str
    message_index: int
    start: int
    end: int
    text: str
    value: Optional[float]
    kind: str


def parse_number(raw, scaled=False):
    compact = re.sub(r"\s", "", raw)
    if compact.isdecimal():
        return float(compact)
    parts = re.split(r"[.,]", compact)
    if len(parts) > 2 and all(len(part) == 3 for part in parts[1:]):
        return float("".join(parts))
    if len(parts) == 2:
        if not scaled and len(parts[1]) == 3:
            return float("".join(parts))
        return float(".".join(parts))
    return None


def scale_factor(text):
    normalized = text.strip().lower()
    if not normalized:
        return 1
    return 1_000_000 if re.fullmatch(MILLION, normalized) else 1000


def word_spans(text):
    tokens = list(WORD_TOKEN.finditer(text))
    for offset, token in enumerate(tokens):
        start = token.start()
        total, group = 0.0, 0.0
        last = None
        for match in tokens[offset : offset + 8]:
            end = match.end()
            word = match.group().lower()
            if last is not None and not re.fullmatch(SPACE + "+", text[last.end() : match.start()]):
                break
            factor = WORD_SCALES.get(word)
            value = WORDS.get(word)
            if factor:
                total += (group or 1) * factor
                group = 0.0
            elif value:
                if (
                    last is not None
                    and group
                    and value >= WORDS.get(last.group().lower(), math.inf)
                ):
                    # Conversational forms such as «два пятьсот» and «четыре триста».
                    if group < 10 and 100 <= value < 1000:
                        group *= 1000
                    else:
                        break
                group += value
            else:
                break

            currency = re.match(rf"{SPACE}*{MONEY}", text[end:], re.I)
            if currency:
                yield start, end + currency.end(), total + group, "words"
            if (
                total
                or last is not None
                or group >= 100
                or BARE_WORD_ZONES.search(text[max(0, start - 30) : start])
            ):
                yield start, end, total + group, "words"
            last = match


def numeric_spans(text):
    matches = list(NUMERIC.finditer(text))
    previous = None
    for match in matches:
        start, end = match.span()
        base_end = match.end("base")
        scale = scale_factor(match["scale"] or "")
        value = parse_number(match["base"], scaled=scale != 1)
        if value is not None:
            value *= scale
        yield start, end, value, "numeric"
        if end != base_end:
            yield start, base_end, parse_number(match["base"]), "numeric"
        scale_end = match.end("scale")
        if scale_end != -1 and scale_end != end:
            yield start, scale_end, value, "numeric"

        for variant_end in {end, scale_end} - {-1, base_end}:
            if text[variant_end : variant_end + 1] == ".":
                suffix = text[base_end:variant_end].strip().lower()
                if suffix in {"т", "р", "т.р", "т. р", "тыс", "тр", "руб", "млн", "мл"}:
                    yield start, variant_end + 1, value, "numeric"

        if previous is not None:
            prior_match, prior_value, prior_scale = previous
            gap = text[prior_match.end() : start]
            if RANGE_JOIN.fullmatch(gap):
                lower = prior_value
                right = value
                if prior_scale == 1 and scale != 1 and lower is not None:
                    lower = parse_number(prior_match["base"], scaled=True)
                    if lower is not None:
                        lower *= scale
                if scale == 1 and prior_scale != 1 and right is not None and right < 1000:
                    right = parse_number(match["base"], scaled=True) * prior_scale
                bounds = [bound for bound in (lower, right) if bound is not None]
                upper = max(bounds, default=None)
                yield prior_match.start(), end, upper, "range"
                yield start, end, right, "range_endpoint"
                if lower is not None and upper == lower and lower != right:
                    yield prior_match.start(), prior_match.end(), lower, "range_endpoint"
            elif (
                prior_scale >= 1000 and scale == 1 and prior_value is not None and value is not None
            ):
                if 0 < value < 1000 and re.fullmatch(SPACE + "+", gap):
                    yield (
                        prior_match.start(),
                        end,
                        prior_value + value * (prior_scale / 1000),
                        "numeric",
                    )
        previous = match, value, scale


def extract_candidates(dialogue, mode):
    if mode not in {"numeric", "extended"}:
        raise ValueError(f"unknown generator: {mode}")
    candidates = []
    for message_index, message in enumerate(dialogue.messages):
        if message.side:
            continue
        text = message.text
        masked = PLACEHOLDER.sub(lambda match: "|" * len(match.group()), text)
        spans = list(numeric_spans(masked))
        if mode == "extended":
            spans.extend(word_spans(masked))
        unique = {}
        for start, end, value, kind in spans:
            unique[start, end] = Candidate(
                dialogue.row_id,
                dialogue.chat_id,
                message_index,
                start,
                end,
                text[start:end],
                value,
                kind,
            )
        candidates.extend(unique[span] for span in sorted(unique))
    return candidates


def generate(dialogues, mode):
    return [extract_candidates(dialogue, mode) for dialogue in dialogues]


def covered(dialogue, candidates):
    return dialogue.target not in (None, NONE) and any(
        item.text == dialogue.target for item in candidates
    )


def coverage(dialogues, groups):
    partitions = {name: [0, 0, 0, 0] for name in (*VERTICALS, "overall")}
    for dialogue, candidates in zip(dialogues, groups):
        for name in (dialogue.vertical, "overall"):
            counts = partitions[name]
            counts[0] += 1
            counts[1] += len(candidates)
            counts[2] += dialogue.target not in (None, NONE)
            counts[3] += covered(dialogue, candidates)
    return {
        name: {
            "dialogues": count,
            "candidates": candidates,
            "price_dialogues": price,
            "covered": hits,
            "exact_coverage": ratio(hits, price),
            "mean_candidates": ratio(candidates, count),
        }
        for name, (count, candidates, price, hits) in partitions.items()
    }


CANDIDATE_FIELDS = tuple(field.name for field in fields(Candidate))


def save_candidates(path, groups):
    write_csv(path, CANDIDATE_FIELDS, (astuple(c) for group in groups for c in group))


def load_candidates(path, dialogues):
    groups = [[] for _ in dialogues]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CANDIDATE_FIELDS:
            raise ValueError(f"{path}: unexpected candidate columns")
        for row in reader:
            row_id, message_index, start, end = (
                int(row[key]) for key in ("row_id", "message_index", "start", "end")
            )
            if not 0 <= row_id < len(dialogues):
                raise ValueError(f"{path}: unexpected row_id {row_id}")
            dialogue = dialogues[row_id]
            if row["chat_id"] != dialogue.chat_id or not 0 <= message_index < len(
                dialogue.messages
            ):
                raise ValueError(f"{path}: candidate does not belong to row {row_id}")
            message = dialogue.messages[message_index]
            if (
                message.side
                or not 0 <= start < end <= len(message.text)
                or message.text[start:end] != row["text"]
            ):
                raise ValueError(f"{path}: invalid buyer span on row {row_id}")
            groups[row_id].append(
                Candidate(
                    row_id,
                    dialogue.chat_id,
                    message_index,
                    start,
                    end,
                    row["text"],
                    float(row["value"]) if row["value"] else None,
                    row["kind"],
                )
            )
    return groups

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")


@dataclass(frozen=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True)
class Dialogue:
    row_id: int
    chat_id: str
    vertical: str
    messages: Tuple[Message, ...]
    target: Optional[str]


def load_dialogues(path: Path, labelled: bool):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chat_id", "vertical", "payload"}
        if labelled:
            required.add("target")
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing columns {required - set(reader.fieldnames or ())}")

        dialogues = []
        for row_id, row in enumerate(reader):
            try:
                payload = json.loads(row["payload"])
                if not isinstance(payload, list) or any(
                    not isinstance(message, dict)
                    or type(message.get("side")) is not bool
                    or not isinstance(message.get("text"), str)
                    for message in payload
                ):
                    raise ValueError(
                        "payload must be a list of messages with boolean side and string text"
                    )
                target = row["target"] if labelled else None
                if not row["chat_id"] or row["vertical"] not in VERTICALS or target == "":
                    raise ValueError("invalid chat_id, vertical or target")
                messages = tuple(Message(message["side"], message["text"]) for message in payload)
                dialogues.append(
                    Dialogue(row_id, row["chat_id"], row["vertical"], messages, target)
                )
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, data row {row_id}: {error}") from error
    return dialogues


def write_csv(path: Path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def write_submission(path: Path, dialogues, predictions):
    if len(dialogues) != len(predictions):
        raise ValueError("prediction count differs from the number of test rows")
    pairs = list(zip(dialogues, predictions))
    if len({dialogue.chat_id for dialogue in dialogues}) != len(dialogues):
        raise ValueError("test chat_id values must be unique")
    for dialogue, prediction in pairs:
        if not prediction or (
            prediction != NONE
            and not any(
                not message.side and prediction in message.text for message in dialogue.messages
            )
        ):
            raise ValueError(f"{dialogue.chat_id}: prediction is not a buyer span")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, ("chat_id", "target_price"), ((d.chat_id, p) for d, p in pairs))
    with path.open(encoding="utf-8", newline="") as stream:
        written = list(csv.reader(stream))
    if written != [["chat_id", "target_price"]] + [[d.chat_id, p] for d, p in pairs]:
        raise ValueError("submission failed CSV round-trip validation")

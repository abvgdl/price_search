import csv
import hashlib
import io
import json
import math
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from .data import NONE, VERTICALS, load_dialogues
from .metrics import exact_macro_f1, ratio

BASELINE_F1 = 0.8138007996120098
E5_REVISION = "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open("rb") as stream:
        return [json.loads(line) for line in stream]


def resume_response_cache(stream):
    """Repair the last append while the caller holds the cache's exclusive lock."""
    stream.seek(0)
    records = []
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if line.endswith(b"\n"):
                raise ValueError(
                    f"Invalid complete record in {stream.name}, line {len(records) + 1}"
                ) from error
            path = Path(stream.name)
            with NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".incomplete-", delete=False
            ) as backup:
                backup.write(line)
            stream.truncate(offset)
            print(
                f"Resuming {path}: kept {len(records)} records, saved incomplete tail in {backup.name}",
                flush=True,
            )
            break
        if not isinstance(item, dict) or type(item.get("row_id")) is not int:
            raise ValueError(
                f"Unexpected response record in {stream.name}, line {len(records) + 1}"
            )
        records.append(item)
        if not line.endswith(b"\n"):
            stream.write(b"\n")
    stream.seek(0, 2)
    return records


def write_jsonl(path, rows):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(path)


def archive_members(path, members):
    with ZipFile(path) as archive:
        return {name: archive.read(member) for name, member in members.items()}


def span(candidate):
    return tuple(candidate[key] for key in ("message_index", "start", "end", "text"))


def identity(dialogue):
    return (dialogue.row_id, dialogue.chat_id, dialogue.vertical, dialogue.target)


def check_identities(dialogues, rows):
    if len(dialogues) != len(rows):
        raise ValueError("The candidate file does not cover the expected rows")
    for dialogue, row in zip(dialogues, rows):
        if identity(dialogue) != tuple(
            row[key] for key in ("row_id", "chat_id", "vertical", "target")
        ):
            raise ValueError(f"Candidate row {dialogue.row_id} belongs to a different dialogue")


def check_ranking(dialogue, candidates):
    for candidate in candidates:
        index, start, end, text = span(candidate)
        if not (0 <= index < len(dialogue.messages)):
            raise ValueError(f"Invalid source message in row {dialogue.row_id}")
        message = dialogue.messages[index]
        if (
            message.side
            or not (0 <= start < end <= len(message.text))
            or message.text[start:end] != text
        ):
            raise ValueError(f"Row {dialogue.row_id}: candidate is not the literal buyer span")
        if not math.isfinite(candidate["score"]):
            raise ValueError(f"Row {dialogue.row_id}: nonfinite score")
    if any(left["score"] < right["score"] for left, right in zip(candidates, candidates[1:])):
        raise ValueError(f"Row {dialogue.row_id}: ranking order changed")


def record(dialogue, candidates, emit, gate_score):
    check_ranking(dialogue, candidates)
    if emit and not candidates:
        raise ValueError("The gate cannot emit a price without any candidate")
    return {
        "row_id": dialogue.row_id,
        "chat_id": dialogue.chat_id,
        "vertical": dialogue.vertical,
        "target": dialogue.target,
        "candidates": candidates,
        "emit": emit,
        "gate_score": gate_score,
        "baseline": candidates[0]["text"] if emit else NONE,
    }


def replay_val(path, report_path):
    names = ("metrics.json", "thresholds.json", "val_rankings.jsonl")
    with ZipFile(report_path) as report:
        members = {Path(name).name: name for name in report.namelist()}
        artifacts = {name: report.read(members[name]) for name in names}
    metadata = json.loads(artifacts["metrics.json"])
    cutoffs = json.loads(artifacts["thresholds.json"])
    if (
        sha256(path) != metadata["data_sha256"]["val"]
        or metadata["checkpoint_revision"] != E5_REVISION
    ):
        raise ValueError("Use the original E5 report and its validation data")
    dialogues = load_dialogues(Path(path), labelled=True)
    ranked = [json.loads(line) for line in artifacts["val_rankings.jsonl"].splitlines()]
    check_identities(dialogues, ranked)
    records = []
    for dialogue, row in zip(dialogues, ranked):
        encoder, catboost = row["encoder_ranking"], row["catboost_ranking"]
        if Counter(map(span, encoder)) != Counter(map(span, catboost)):
            raise ValueError(f"E5 and CatBoost candidates differ in row {dialogue.row_id}")
        check_ranking(dialogue, catboost)
        score = catboost[0]["score"] * row["dialogue_probability"] if catboost else None
        emit = score is not None and score >= cutoffs["catboost"]
        if emit != (row["predictions"]["catboost_recalibrated"] != NONE):
            raise ValueError(f"CatBoost gate did not reproduce row {dialogue.row_id}")
        if (encoder[0]["text"] if encoder else "") != row["encoder_top"]:
            raise ValueError(f"E5 top-1 differs from the archive in row {dialogue.row_id}")
        records.append(record(dialogue, encoder, emit, score))
    metrics = exact_macro_f1(dialogues, [row["baseline"] for row in records])
    if not math.isclose(metrics["macro_f1"], BASELINE_F1, abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"The control macro-F1 differs from {BASELINE_F1}: {metrics['macro_f1']}")
    return records, metrics, metadata, cutoffs


def coverage(rows, k):
    groups = {
        name: Counter(targets=0, full=0, top_k=0, gated_misses=0, gated_wrong_top=0)
        for name in (*VERTICALS, "overall")
    }
    for row in rows:
        target = row["target"]
        if target in (NONE, None):
            continue
        choices = [item["text"] for item in row["candidates"]]
        for name in (row["vertical"], "overall"):
            groups[name].update(
                targets=1,
                full=target in choices,
                top_k=target in choices[:k],
                gated_misses=row["emit"] and target not in choices,
                gated_wrong_top=row["emit"] and target in choices and target != choices[0],
            )
    return {
        name: {
            **counts,
            "full_recall": ratio(counts["full"], counts["targets"]),
            "top_k_recall": ratio(counts["top_k"], counts["targets"]),
        }
        for name, counts in groups.items()
    }


def choose_k(rows, initial, max_loss):
    max_candidates = max((len(row["candidates"]) for row in rows), default=0)
    for size in range(initial, max(initial, max_candidates) + 1):
        details = coverage(rows, size)
        if all(
            ratio(group["full"] - group["top_k"], group["targets"]) <= max_loss
            for group in details.values()
        ):
            return size, details
    raise ValueError("Could not find a shortlist size within the coverage budget")


def oof_reference(path):
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("eval_oof/metrics.json"))
        with archive.open("eval_oof/train_oof_predictions.csv") as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")))
    return metadata, rows


def fold_manifest(train_path, reference_path, fold, per_vertical, seed, demo_ids):
    metadata, oof = oof_reference(reference_path)
    if sha256(train_path) != metadata["data_sha256"]["train"]:
        raise ValueError("Use the frozen training set for pilot selection")
    train = load_dialogues(Path(train_path), labelled=True)
    check_identities(train, [{**row, "row_id": int(row["row_id"])} for row in oof])
    heldout = [d for d, row in zip(train, oof) if int(row["fold"]) == fold]
    if not heldout:
        raise ValueError("The requested pilot fold is empty")
    heldout_chats = {d.chat_id for d in heldout}
    heldout_texts = {(d.vertical, d.messages) for d in heldout}
    training = [
        d.row_id
        for d in train
        if d.chat_id not in heldout_chats and (d.vertical, d.messages) not in heldout_texts
    ]
    if len(set(demo_ids)) != len(demo_ids) or not set(demo_ids).issubset(training):
        raise ValueError("Each demonstration must come from outside the held-out fold")
    rng = random.Random(seed)
    pilot = []
    # Guarantee coverage of each vertical and enough rows where decoding can change the answer.
    for vertical in VERTICALS:
        cohort = [d for d in heldout if d.vertical == vertical]
        accepted = [d.row_id for d in cohort if gate(oof[d.row_id])[0]]
        rejected = [d.row_id for d in cohort if not gate(oof[d.row_id])[0]]
        pilot.extend(rng.sample(accepted, per_vertical // 2))
        pilot.extend(rng.sample(rejected, per_vertical - per_vertical // 2))
    return {
        "data_sha256": metadata["data_sha256"],
        "fold": fold,
        "seed": seed,
        "fit": training,
        "heldout": [d.row_id for d in heldout],
        "pilot": sorted(pilot),
        "demo_ids": demo_ids,
    }


def gate(row, threshold=0.105):
    score = (
        float(row["catboost_score"]) * float(row["dialogue_probability"])
        if row["top_candidate"]
        else None
    )
    return score is not None and score >= threshold, score


def from_ranked(dialogues, ranked, scores):
    return [
        record(
            dialogue,
            [{**asdict(item.candidate), "score": item.score} for item in group],
            *gate(row),
        )
        for dialogue, group, row in zip(dialogues, ranked, scores)
    ]

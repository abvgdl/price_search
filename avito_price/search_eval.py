"""Generator ablation. E5 scores mentions, B validates the first occurrence of the top text."""

from collections import defaultdict

from .candidates import Candidate, generate
from .data import NONE, VERTICALS
from .metrics import exact_macro_f1, ratio
from .pair_eval import bootstrap

VARIANTS = {
    "G0": ("regex",),
    "G1": ("qa",),
    "G2": ("ner",),
    "G3": ("regex", "qa"),
    "G4": ("regex", "ner"),
    "G5": ("regex", "qa", "ner"),
}


def pools(ds, sources):
    regex = generate(ds, "extended")
    result = []
    for i, d in enumerate(ds):
        spans = {}

        def add(source, c):
            msg = d.messages[c.message_index]
            if msg.side or not c.text or msg.text[c.start : c.end] != c.text:
                raise ValueError(f"Bad buyer offsets in {d.chat_id}")
            key = c.message_index, c.start, c.end
            spans.setdefault(key, (c, []))[1].append(source)

        for c in regex[i]:
            add("regex", c)
        for source, groups in sources.items():
            for x in groups[i]:
                add(
                    source,
                    Candidate(
                        d.row_id,
                        d.chat_id,
                        x["message_index"],
                        x["start"],
                        x["end"],
                        x["text"],
                        None,
                        source,
                    ),
                )
        result.append([spans[k] for k in sorted(spans)])
    return result


def rank(pool, scores, allowed):
    first, best = {}, {}
    for i, ((candidate, origins), score) in enumerate(zip(pool, scores, strict=True)):
        if not set(allowed).intersection(origins):
            continue
        t = candidate.text
        first.setdefault(t, i)
        best[t] = max(score, best.get(t, -1))
    return [dict(text=t, e=best[t], index=first[t]) for t in sorted(best, key=lambda t: -best[t])]


def summarize(ds, base, rows, vertical):
    counts = defaultdict(int)
    for k in (
        "n",
        "prices",
        "covered",
        "size",
        "new",
        "lost",
        "new_first",
        "new_emitted",
        "false_prices",
        "fixed",
        "broken",
        "rejected_correct",
        "non_gold",
        "top1",
        "top3",
        "top5",
        "top8",
    ):
        counts[k] = 0
    for d, old, row in zip(ds, base, rows, strict=True):
        if vertical != "all" and d.vertical != vertical:
            continue
        gold = d.target
        seq = [c["text"] for c in row["order"]]
        previously = gold != NONE and any(x["text"] == gold for x in old["order"])
        hit = gold != NONE and gold in seq
        new = hit and not previously
        counts["n"] += 1
        counts["prices"] += gold != NONE
        counts["covered"] += hit
        counts["size"] += len(seq)
        counts["non_gold"] += len(seq) - hit
        counts["new"] += new
        counts["lost"] += previously and not hit
        counts["new_first"] += new and gold in seq[:1]
        counts["new_emitted"] += new and row["answer"] == gold
        counts["rejected_correct"] += hit and gold in seq[:1] and row["answer"] == NONE
        counts["false_prices"] += gold == NONE and row["answer"] != NONE
        counts["fixed"] += old["answer"] != gold == row["answer"]
        counts["broken"] += old["answer"] == gold != row["answer"]
        for k in (1, 3, 5, 8):
            counts[f"top{k}"] += hit and gold in seq[:k]
    c = counts
    return dict(
        c,
        coverage=ratio(c["covered"], c["prices"]),
        mean_size=ratio(c["size"], c["n"]),
        non_gold_share=ratio(c["non_gold"], c["size"]),
        top1_covered=ratio(c["top1"], c["covered"]),
        **{f"r{k}": ratio(c[f"top{k}"], c["prices"]) for k in (1, 3, 5, 8)},
    )


def evaluate(ds, variants, reference):
    results = {}
    base = variants["G0"]
    answers = [r["answer"] for r in base]
    control = exact_macro_f1(ds, answers)
    for name, rows in variants.items():
        pred = [r["answer"] for r in rows]
        m = exact_macro_f1(ds, pred)
        results[name] = dict(
            m,
            delta=m["macro_f1"] - control["macro_f1"],
            ci=bootstrap(ds, answers, pred, dict(bootstrap=5000), 42),
            ci_archived=bootstrap(ds, reference, pred, dict(bootstrap=5000), 42),
            search={v: summarize(ds, base, rows, v) for v in ("all", *VERTICALS)},
        )
    return results

"""BIO labels for mentions of the annotated buyer offer, not all monetary amounts."""

import torch


def labels(row):
    ids, offsets, pairs = row
    tags = [-100] * len(ids)
    for j in offsets:
        tags[j] = 0
    for a, b in sorted(pairs):
        if a and not any(tags[a : b + 1]):
            tags[a : b + 1] = [1] + [2] * (b - a)
    return tags


def loss(out, rows):
    logits = out.logits.float()
    tags = torch.tensor(
        [labels(r) + [-100] * (logits.size(1) - len(r[0])) for r in rows], device=logits.device
    )
    weights = logits.new_tensor([1.0, 10.0, 10.0])
    # Some windows contain only the seller. Their contribution is exactly zero.
    return torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), tags, weight=weights, reduction="sum"
    ) / weights[tags[tags != -100]].sum().clamp_min(1)


def decode(d, records, scores, cfg):
    spans = {}
    for (_, offsets, _), logits in zip(records, scores, strict=True):
        tags = [max(range(3), key=x.__getitem__) for x in logits]
        for j, (i, a, _, _, _) in offsets.items():
            if tags[j] != 1:
                continue
            end = j
            while end + 1 in offsets and offsets[end + 1][0] == i and tags[end + 1] == 2:
                end += 1
            if end - j >= cfg["tokens"]:
                continue
            b = offsets[end][2]
            text = d.messages[i].text[a:b]
            score = sum(logits[t][tags[t]] - logits[t][0] for t in range(j, end + 1)) / (
                end - j + 1
            )
            key = i, a, b
            if text and (key not in spans or score > spans[key]["score"]):
                spans[key] = dict(message_index=i, start=a, end=b, text=text, score=score)
    ranked = sorted(spans.values(), key=lambda x: -x["score"])
    keep = set(list(dict.fromkeys(r["text"] for r in ranked))[: cfg["top"]])
    return [r for r in ranked if r["text"] in keep]

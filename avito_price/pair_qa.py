"""Buyer-only offsets, marginal likelihood for repeated gold mentions."""

import math
import random
import re

import torch
from tqdm import tqdm

from .data import NONE
from .pair_io import batches, group, save
from .stage4_store import Store, digest


def windows(d, tok, cfg):
    text = d.vertical + "\n"
    ranges, gold = [], set()
    for i, m in enumerate(d.messages):
        text += "SELLER: " if m.side else "BUYER: "
        if not m.side:
            ranges.append((len(text), len(text) + len(m.text), i))
            if d.target not in (NONE, None):
                for match in re.finditer("(?=" + re.escape(d.target) + ")", m.text):
                    a = len(text) + match.start()
                    gold.add((a, a + len(d.target)))
        text += m.text + "\n"
    enc = tok(
        cfg["question"],
        text,
        truncation="only_second",
        max_length=cfg["length"],
        stride=cfg["stride"],
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    records, aligned = [], set()
    for k, ids in enumerate(enc["input_ids"]):
        offsets = {}
        for j, ((a, b), seq) in enumerate(zip(enc["offset_mapping"][k], enc.sequence_ids(k))):
            if seq != 1 or a == b:
                continue
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            for lo, hi, i in ranges:
                if lo <= a < b <= hi:
                    offsets[j] = (i, a - lo, b - lo, a, b)
                    break
        pairs = []
        for j, (_, _, _, a, _) in offsets.items():
            for x, y in gold:
                if x == a:
                    for last_token, (_, _, _, _, b) in offsets.items():
                        if b == y and j <= last_token < j + cfg["tokens"]:
                            pairs.append((j, last_token))
                            aligned.add((x, y))
        records.append((ids, offsets, pairs or [(0, 0)]))
    status = (
        "none"
        if d.target in (NONE, None)
        else "missing"
        if not gold
        else "unaligned"
        if not aligned
        else "aligned"
    )
    return records, status


def decode(d, records, scores, cfg):
    spans = {}
    for (_, offsets, _), (s, e) in zip(records, scores, strict=True):
        null = s[0] + e[0]
        for j, (i, a, _, _, _) in offsets.items():
            for last_token in range(j, j + cfg["tokens"]):
                if last_token not in offsets or offsets[last_token][0] != i:
                    break
                b = offsets[last_token][2]
                text = d.messages[i].text[a:b]
                if not text:
                    continue
                value = s[j] + e[last_token] - null
                pos = (i, a, b)
                if pos not in spans or value > spans[pos]["score"]:
                    spans[pos] = dict(
                        text=text,
                        message_index=i,
                        start=a,
                        end=b,
                        start_logit=s[j],
                        end_logit=e[last_token],
                        span_score=s[j] + e[last_token],
                        no_answer=null,
                        score=value,
                    )
    selected = {}
    for r in sorted(spans.values(), key=lambda x: -x["score"]):
        if len(selected) == cfg["top"] and r["text"] not in selected:
            continue
        selected.setdefault(r["text"], []).append(r)
    return [r for vals in selected.values() for r in vals]


def tensor(tok, rows):
    return tok.pad({"input_ids": [r[0] for r in rows]}, return_tensors="pt").to("cuda")


def marginal(out, rows):
    s, e = [x.float().log_softmax(-1) for x in (out.start_logits, out.end_logits)]
    return -torch.stack(
        [
            torch.logsumexp(torch.stack([s[i, a] + e[i, b] for a, b in pairs]), 0)
            for i, (_, _, pairs) in enumerate(rows)
        ]
    ).mean()


def qa(ds, train, root, config, kind="qa"):
    from transformers import RobertaForQuestionAnswering, RobertaTokenizerFast

    cfg = config["qa"]
    store = Store(root, kind)
    if kind == "ner":
        from transformers import RobertaForTokenClassification

        from .search_ner import decode as extract
        from .search_ner import loss

        factory, kwargs = RobertaForTokenClassification, {"num_labels": 3}
    else:
        factory, kwargs, loss, extract = RobertaForQuestionAnswering, {}, marginal, decode
    tok = RobertaTokenizerFast.from_pretrained(cfg["model"], revision=cfg["revision"])
    torch.manual_seed(config["seed"])
    net = factory.from_pretrained(cfg["model"], revision=cfg["revision"], **kwargs).cuda()
    if config.get("export_model"):
        tok.save_pretrained(store.root / "architecture")
        net.config.save_pretrained(store.root / "architecture")
    smoke = config["split"] == "smoke"
    if not smoke and not store.read("complete.json"):
        from collections import Counter

        fit, dev, status = [], [], Counter()
        for d in tqdm(train, desc=kind + " offsets"):
            rows, label = windows(d, tok, cfg)
            status[label] += 1
            if label in ("none", "aligned"):
                (dev if int(group(d)[:8], 16) % 10 == 0 else fit).extend(rows)
        save(store.root / "alignment.json", dict(status))
        fit.sort(key=lambda r: len(r[0]))
        dev.sort(key=lambda r: len(r[0]))
        bs = cfg["batch"]
        n = math.ceil(len(fit) / bs)
        total = n * cfg["epochs"]
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
        first, best, micro = 0, float("inf"), bs
        path = store.restore("resume")
        if path:
            state = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            first, best, micro = state["step"], state["best"], state["micro"]
            torch.cuda.set_rng_state(state["rng"])
            del state
        for epoch in range(cfg["epochs"]):
            order = list(range(n))
            random.Random(config["seed"] + epoch).shuffle(order)
            if first >= (epoch + 1) * n:
                continue
            net.train()
            for step, j in enumerate(tqdm(order, desc=f"{kind} {epoch + 1}"), epoch * n):
                if step < first:
                    continue
                chunk = fit[j * bs : (j + 1) * bs]
                warm = max(1, int(total * cfg["warmup"]))
                opt.param_groups[0]["lr"] = cfg["lr"] * min(
                    (step + 1) / warm, (total - step) / max(1, total - warm)
                )
                while True:
                    opt.zero_grad(set_to_none=True)
                    try:
                        for i in range(0, len(chunk), micro):
                            rows = chunk[i : i + micro]
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                value_loss = loss(net(**tensor(tok, rows)), rows)
                            (value_loss * (len(rows) / len(chunk))).backward()
                        break
                    except torch.cuda.OutOfMemoryError:
                        if micro == 1:
                            raise
                        micro //= 2
                        torch.cuda.empty_cache()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                if (step + 1) % config.get("save_steps", 50) == 0 and step + 1 < (epoch + 1) * n:
                    number = (store.read("resume.json") or {"epoch": 0})["epoch"] + 1
                    store.checkpoint(
                        "resume",
                        number,
                        lambda p: torch.save(
                            dict(
                                model=net.state_dict(),
                                opt=opt.state_dict(),
                                step=step + 1,
                                best=best,
                                micro=micro,
                                rng=torch.cuda.get_rng_state(),
                            ),
                            p,
                        ),
                    )
            net.eval()
            value = 0.0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(dev), micro):
                    rows = dev[i : i + micro]
                    value += loss(net(**tensor(tok, rows)), rows).item() * len(rows) / len(dev)
            print(kind, "epoch", epoch + 1, "dev loss", value, flush=True)
            store.save_json(f"epoch_{epoch + 1}.json", dict(loss=value, micro=micro))
            if value < best:
                best = value
                store.put("best.pt", lambda p: torch.save(net.state_dict(), p))
            number = (store.read("resume.json") or {"epoch": 0})["epoch"] + 1
            store.checkpoint(
                "resume",
                number,
                lambda p: torch.save(
                    dict(
                        model=net.state_dict(),
                        opt=opt.state_dict(),
                        step=(epoch + 1) * n,
                        best=best,
                        micro=micro,
                        rng=torch.cuda.get_rng_state(),
                    ),
                    p,
                ),
            )
        store.save_json("complete.json", dict(best=best, sha=digest(store.root / "best.pt")))
        del opt
    if not smoke:
        if digest(store.root / "best.pt") != store.read("complete.json")["sha"]:
            raise ValueError(f"Corrupt {kind} weights")
        net.load_state_dict(
            torch.load(store.root / "best.pt", map_location="cpu", weights_only=True)
        )
    net.eval()
    records = [windows(d, tok, cfg)[0] for d in ds]
    tasks = [(r[0], len(r[0]), r) for rows in records for r in rows]

    @torch.inference_mode()
    def forward(rows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(**tensor(tok, rows))
        if kind == "ner":
            return [x[: len(r[0])].float().tolist() for r, x in zip(rows, out.logits)]
        return [
            [a[: len(r[0])].float().tolist(), b[: len(r[0])].float().tolist()]
            for r, a, b in zip(rows, out.start_logits, out.end_logits)
        ]

    scores = iter(
        batches(
            root / (kind + ".db"),
            "smoke" if smoke else store.read("complete.json"),
            tasks,
            config["batch"],
            forward,
        )
    )
    return [extract(d, rows, [next(scores) for _ in rows], cfg) for d, rows in zip(ds, records)]

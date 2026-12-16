"""Binary and listwise E5/RoBERTa validators. The latter scores the NONE and price markers together."""

import random

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .data import NONE
from .encoder_ranker import END, ROLES, START, encode_dialogue_candidates

MODELS = {
    "small": ("intfloat/multilingual-e5-small", "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"),
    "base": ("intfloat/multilingual-e5-base", "d13f1b27baf31030b7fd040960d60d909913633f"),
    "ru": ("ai-forever/ruRoberta-large", "5192d064ca6ac67c14c40e017ce41612e010f05f"),
}
MARKERS = ["[NONE]"] + [f"[C{i}]" for i in range(1, 9)]


class ListModel(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(body.config.hidden_size, 1))

    def forward(self, positions, **inputs):
        h = self.body(**inputs).last_hidden_state
        selected = h[torch.arange(h.shape[0], device=h.device)[:, None], positions.clamp_min(0)]
        return self.head(selected).squeeze(-1).float().masked_fill(positions < 0, -1e9)


def create(spec, directory, pretrained=True):
    name, rev = MODELS[spec["size"]]
    joint = spec["kind"] == "list"
    if pretrained:
        if spec["size"] == "ru":
            from transformers import RobertaTokenizerFast

            tok = RobertaTokenizerFast.from_pretrained(name, revision=rev)
        else:
            tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True)
        tok.add_special_tokens(
            {
                "additional_special_tokens": [*ROLES.values(), START, END]
                + (MARKERS if joint else [])
            }
        )
        factory = AutoModel if joint else AutoModelForSequenceClassification
        body = factory.from_pretrained(name, revision=rev, use_safetensors=spec["size"] != "ru")
        body.resize_token_embeddings(len(tok), mean_resizing=False)
        directory.mkdir(parents=True, exist_ok=True)
        tok.save_pretrained(directory)
        body.config.save_pretrained(directory)
    else:
        tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        cfg = AutoConfig.from_pretrained(directory, local_files_only=True)
        body = (AutoModel if joint else AutoModelForSequenceClassification).from_config(cfg)
    return tok, ListModel(body) if joint else body


def list_parts(d, cs, tok, length):
    # Mark every start and end, including overlapping alternatives such as 500 and 500 ₽.
    def encode(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    prefix = [tok.cls_token_id, *encode(d.vertical)]
    markers = tok.convert_tokens_to_ids(MARKERS)
    blocks = [[markers[j + 1], *encode(c.text), tok.sep_token_id] for j, c in enumerate(cs)]
    budget = length - len(prefix) - 2 - sum(map(len, blocks))
    if budget < 1:
        raise ValueError(f"Candidate text exceeds token budget in {d.chat_id}")
    content = []
    anchor = 0
    for i, m in enumerate(d.messages):
        content.append(tok.convert_tokens_to_ids(ROLES[m.side]))
        events = {}
        for j, c in enumerate(cs):
            if c.message_index == i:
                assert not m.side and m.text[c.start : c.end] == c.text
                events.setdefault(c.start, []).append((1, j))
                events.setdefault(c.end, []).append((0, j))
        prev = 0
        for off, changes in sorted(events.items()):
            content.extend(encode(m.text[prev:off]))
            for opening, j in sorted(changes):
                if j == 0 and opening:
                    anchor = len(content)
                if opening:
                    content.extend([tok.convert_tokens_to_ids(START), markers[j + 1]])
                else:
                    content.extend([markers[j + 1], tok.convert_tokens_to_ids(END)])
            prev = off
        content.extend(encode(m.text[prev:]))
    left = max(0, min(anchor - budget // 2, len(content) - budget))
    return prefix + content[left : left + budget] + [tok.sep_token_id, markers[0]], blocks


def materialize(item, seed=None):
    if item["blocks"] is None:
        return item["ids"], None
    seq = item["ids"].copy()
    pos = [len(seq) - 1] + [-1] * 8
    order = list(range(len(item["blocks"])))
    if seed is not None:
        random.Random(seed + item["i"]).shuffle(order)
    for j in order:
        pos[j + 1] = len(seq)
        seq.extend(item["blocks"][j])
    return seq, pos


def examples(ds, rows, groups, ids, tok, spec):
    out = []
    for i in ids:
        d = ds[i]
        options = rows[i]["options"][: spec["k"]]
        if not options:
            continue
        cs = [groups[i][o["index"]] for o in options]
        assert [x.text for x in cs] == [o["text"] for o in options]
        if spec["kind"] == "list":
            prefix, blocks = list_parts(d, cs, tok, spec["length"])
            texts = [NONE] + [x.text for x in cs]
            y = texts.index(d.target) if d.target in texts else 0
            out.append(
                dict(
                    ids=prefix, blocks=blocks, i=i, j=0, y=y, n=len(prefix) + sum(map(len, blocks))
                )
            )
        else:
            seqs = encode_dialogue_candidates(d, cs, tok, spec["length"])
            for j, (c, seq) in enumerate(zip(cs, seqs)):
                out.append(
                    dict(ids=seq, blocks=None, i=i, j=j, y=int(c.text == d.target), n=len(seq))
                )
    return out


def forward(net, tok, batch, device, seed=None):
    data = [materialize(r, seed) for r in batch]
    inputs = tok.pad({"input_ids": [x[0] for x in data]}, return_tensors="pt").to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        if data[0][1] is not None:
            return net(**inputs, positions=torch.tensor([p for _, p in data], device=device))
        return net(**inputs).logits.float()

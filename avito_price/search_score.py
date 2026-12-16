from .data import NONE
from .encoder_ranker import encode_dialogue_candidates, load_tokenizer
from .pair_io import batches, read
from .search_eval import VARIANTS, pools, rank


def frozen_scores(inp, ds, groups):
    """Reuse the archived validator only for the identical buyer occurrence."""
    if ds[0].target is None:
        import csv

        with (inp / "test_scores.csv").open(encoding="utf-8") as f:
            values = [(r["chat_id"], r["e5_top"], r["probability"]) for r in csv.DictReader(f)]
    else:
        values = [
            (r["id"], r["options"][0]["text"], r["options"][0]["b"])
            if r["options"]
            else (r["id"], "", None)
            for r in read(inp / "ranked.json")
            if r["fold"] == -1
        ]
    result = {}
    for d, g, (uid, text, b) in zip(ds, groups, values, strict=True):
        assert d.chat_id == uid
        if text:
            j = next(j for j, (c, src) in enumerate(g) if c.text == text and "regex" in src)
            result[uid, j] = float(b)
    return result


def predict(folder, ds, sources, names, device="cuda", threshold=0.36):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification

    inp = folder / "inputs"
    tok = load_tokenizer(inp / "tokenizer", None)
    net = AutoModelForSequenceClassification.from_config(
        AutoConfig.from_pretrained(inp / "architecture")
    )
    net.eval()
    groups = pools(ds, sources)
    encoded = [
        encode_dialogue_candidates(d, [c for c, _ in g], tok, 256) for d, g in zip(ds, groups)
    ]

    @torch.inference_mode()
    def forward(rows):
        batch = tok.pad({"input_ids": rows}, return_tensors="pt").to(device)
        return net(**batch).logits.float().softmax(-1)[:, 1].tolist()

    def score(key, seqs):
        state = (
            load_file(str(inp / "checkpoint/model.safetensors"))
            if key == "e5"
            else torch.load(inp / "B_validator.pt", map_location="cpu", weights_only=True)
        )
        net.load_state_dict(state)
        net.to(device)
        return batches(folder / "scores.db", key, [(s, len(s), s) for s in seqs], 32, forward)

    values = iter(score("e5", [s for group in encoded for s in group]))
    ranked = {name: [] for name in names}
    tasks = []
    for d, g, seqs in zip(ds, groups, encoded):
        es = [next(values) for _ in g]
        for name in names:
            order = rank(g, es, VARIANTS[name])
            for item in order:
                c = g[item["index"]][0]
                item.update(message_index=c.message_index, start=c.start, end=c.end)
            ranked[name].append(dict(id=d.chat_id, order=order))
            if order:
                tasks.append(seqs[order[0]["index"]])
    archived = frozen_scores(inp, ds, groups)
    bs = iter(score("validator", tasks))
    for i in range(len(ds)):
        for name in names:
            r = ranked[name][i]
            r["recomputed_b"] = next(bs) if r["order"] else 0.0
            key = r["id"], r["order"][0]["index"] if r["order"] else -1
            r["archived_b"] = key in archived
            r["b"] = archived.get(key, r["recomputed_b"])
            for item in r["order"]:
                item.pop("index")
            r["answer"] = r["order"][0]["text"] if r["order"] and r["b"] >= threshold else NONE
    return ranked

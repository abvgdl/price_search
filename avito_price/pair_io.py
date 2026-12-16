import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

from tqdm import tqdm


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def group(d):
    return key([(m.side, m.text) for m in d.messages])


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def batches(db, namespace, tasks, size, forward):
    """Tasks are (cache identity, length, payload). Commit complete batches only."""
    import torch

    con = sqlite3.connect(str(db), timeout=120)
    con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
    ids, missing, result = [], {}, {}
    for identity, length, payload in tasks:
        uid = key([namespace, identity])
        ids.append(uid)
        hit = con.execute("SELECT v FROM cache WHERE k=?", (uid,)).fetchone()
        if hit:
            result[uid] = json.loads(hit[0])
        else:
            missing[uid] = (length, payload)
    order = sorted(missing, key=lambda uid: -missing[uid][0])
    offset = 0
    start = time.monotonic()
    with tqdm(total=len(order), desc=str(namespace)[:22]) as bar:
        while offset < len(order):
            block = order[offset : offset + size]
            try:
                values = forward([missing[u][1] for u in block])
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                torch.cuda.empty_cache()
                continue
            assert len(values) == len(block)
            with con:
                for uid, value in zip(block, values):
                    con.execute(
                        "INSERT OR REPLACE INTO cache VALUES (?,?)",
                        (uid, json.dumps(value, ensure_ascii=False, allow_nan=False)),
                    )
                    result[uid] = value
            offset += len(block)
            bar.update(len(block))
    con.close()
    print(
        "cache",
        len(ids) - len(order),
        "computed",
        offset,
        "batch",
        size,
        "items/s",
        round(offset / max(0.001, time.monotonic() - start), 2),
    )
    return [result[u] for u in ids]

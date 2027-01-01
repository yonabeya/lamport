"""Predeclared order and strict raw-file checks, independent of Metal."""

import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = "f1abd29bce8675f9c57a8d970e8a520b37f87b2a"
WEIGHTS = "f263fcc871b353eecbbbe92a79d63716744af731cc9ecc0e5724e5486f9e85b3"
HOST = "m5-ultra-80-fp16"
MODEL = "qwen3-0.6b-base"
BLOCKS, STEPS, VOCAB = 12, 64, 151936
BATCHES = {"fit": (4, 8, 12, 16), "hold": (6, 10, 14)}
LENGTHS = {"fit": (320, 1856, 3392), "hold": (576, 1088, 1600, 2112, 2624, 3136)}
MIXED = LENGTHS["hold"][1:-1]
SEED = 501033


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sequence(split, block):
    """Reverse both loop levels in each adjacent pair. Swap the short streams."""
    assert 0 <= block < BLOCKS
    gen = random.Random(SEED + block // 2 + (100 if split == "hold" else 0))
    batches = list(BATCHES[split])
    gen.shuffle(batches)
    schedule = {}
    for b in batches:
        rows = [(live, 0) for live in LENGTHS[split]]
        if split == "hold":
            rows.extend((live, -512 if block % 2 else 512) for live in MIXED)
        gen.shuffle(rows)
        schedule[b] = rows
    if block % 2:
        return {b: list(reversed(schedule[b])) for b in reversed(batches)}
    return schedule


def check_rows(rows, b, cells):
    seen = {}
    for row, (live, swing) in zip(rows, cells, strict=True):
        assert (row["batch"], row["live"], row["swing"]) == (b, live, swing)
        assert len(row["ns"]) == STEPS and all(type(t) is int and t > 0 for t in row["ns"])
        assert len(row["top"]) == b
        assert all(type(t) is int and 0 <= t < VOCAB for t in row["top"])
        hits, changes = 0, 0
        for s, top in enumerate(row["top"]):
            key = s, live + (swing if s % 2 else -swing)
            if key in seen:
                hits += 1
                changes += top != seen[key]
            else:
                seen[key] = top
        assert hits == row["repeat"] and changes == row["top_changes"]
        assert 0 <= row["different"] <= hits * VOCAB
        assert 0 <= row["max_abs"] < float("inf")
        assert (row["different"] == 0) == (row["max_abs"] == 0)
        assert row["different"] >= changes


def read_split(folder, split):
    start = None
    files = sorted(folder.glob("block-*.json"))
    expected = [folder / f"block-{k:02d}.json" for k in range(BLOCKS)]
    assert files == expected
    rows = []
    for k, path in enumerate(files):
        doc = json.loads(path.read_text("utf-8"))
        assert doc["llama"] == SOURCE and doc["weights"] == WEIGHTS
        assert doc["capture"] == digest(HERE / "capture.cpp")
        assert (doc["split"], doc["block"]) == (split, k)
        t, end = (datetime.fromisoformat(doc[key]) for key in ("start", "end"))
        assert t.tzinfo and t < end and (start is None or t >= start)
        start = end
        for group, (b, cells) in zip(doc["groups"], sequence(split, k).items(), strict=True):
            assert group["batch"] == b and group["metal"] == "Apple M5 Ultra"
            assert group["offloaded"] == [29, 29]
            assert re.fullmatch("[0-9a-f]{64}", group["stderr_sha256"])
            check_rows(group["rows"], b, cells)
            rows.extend(dict(block=k, **row) for row in group["rows"])
    return rows, start.date().isoformat()

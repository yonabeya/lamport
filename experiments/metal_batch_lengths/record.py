"""Read the predeclared schedule and collect one named split. No network access."""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from length_plan import BLOCKS, HERE, SOURCE, WEIGHTS, check_rows, digest, sequence


def now():
    return datetime.now(timezone.utc).isoformat()


def capture(home, split, k, logs):
    out = dict(
        split=split,
        block=k,
        capture=digest(HERE / "capture.cpp"),
        weights=WEIGHTS,
        llama=SOURCE,
        start=now(),
        groups=[],
    )
    for b, cells in sequence(split, k).items():
        path = logs / f"{split}-{k:02d}-b{b}.log"
        raw = "".join(f"{live} {swing}\n" for live, swing in cells)
        with path.open("xb") as err:
            run = subprocess.run(
                [home / "bench/capture", home / "q3-f16.gguf", str(b), str(k // 2)],
                input=raw.encode(),
                stdout=subprocess.PIPE,
                stderr=err,
                timeout=1800,
                check=True,
            )
        text = path.read_text("utf-8")
        assert "Apple M5 Ultra" in text
        assert re.search(r"offloaded 29/29 layers to GPU", text)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        check_rows(rows, b, cells)
        out["groups"].append(
            dict(
                batch=b,
                metal="Apple M5 Ultra",
                offloaded=[29, 29],
                stderr_sha256=digest(path),
                rows=rows,
            )
        )
    out["end"] = now()
    return out


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("fit", "hold"))
    p.add_argument("home", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    home = args.home.resolve()
    assert digest(home / "q3-f16.gguf") == WEIGHTS
    assert (home / "source-rev").read_text("utf-8").strip() == SOURCE
    folder = args.dest / args.split
    folder.mkdir(parents=True, exist_ok=True)
    logs = args.dest / "local-logs"
    logs.mkdir(parents=True, exist_ok=True)
    for i in range(BLOCKS):
        target = folder / f"block-{i:02d}.json"
        if target.exists():
            raise FileExistsError(target)
        out = capture(home, args.split, i, logs)
        with target.open("x", encoding="utf-8") as f:
            json.dump(out, f, separators=(",", ":"))
            f.write("\n")
        print(f"{args.split}: {i + 1}/{BLOCKS} blocks complete", flush=True)


if __name__ == "__main__":
    main()

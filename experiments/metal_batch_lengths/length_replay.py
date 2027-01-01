"""Generate the stock kit, prospective predictions or the uniform test corpus."""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from lamport import _core, machine, public
from length_plan import BATCHES, BLOCKS, HERE, HOST, LENGTHS, MODEL, ROOT, STEPS, read_split
from length_profile import MACHINE, check

sys.path.insert(0, str(ROOT))
from experiments.hackathon.score import _FilePredictor

CAL = f"{HOST}.calib.yaml"
BASE_URL = "https://github.com/yonabeya/lamport/tree"
ENV = "llama.cpp v1.3.0 f1abd29, Metal, macOS 27.3 (26C62), M5 Ultra, 80 GPU cores"


def specs(split):
    for b in BATCHES[split]:
        for live in LENGTHS[split]:
            yield dict(
                id=f"m5-f16-{split}-{b}-{live}",
                engine="llama.cpp",
                engine_version="v1.3.0",
                model=MODEL,
                machine=HOST,
                tp=1,
                concurrency=b,
                isl=live,
                osl=STEPS,
                metric="tpot",
                statistic="median",
                single_batch=True,
                weight_format="fp16",
                kv_format="fp16",
            )


def uniform(rows, split, omit=None):
    """Drop a whole reversal pair only for the predeclared sensitivity check."""
    result = []
    for s in specs(split):
        times = [
            sum(row["ns"]) / (STEPS * 1e9)
            for row in rows
            if row["batch"] == s["concurrency"]
            and row["live"] == s["isl"]
            and row["swing"] == 0
            and row["block"] // 2 != omit
        ]
        assert len(times) == BLOCKS - (2 if omit is not None else 0)
        result.append(dict(**s, value=median(times)))
    return result


def points(data):
    return [public.Point(**s, source=public.Source("", "local", "", "")) for s in data]


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, width=150)


def kit(folder, rows, omit=None):
    """Price the device portion at the midpoint, using only the fresh bandwidth fit."""
    base = dict(machine=HOST, environment=ENV, bandwidth=check())
    path = folder / "reads.yaml"
    write(path, base)
    fitted = folder / "reads.calib.yaml"
    fitted.write_text(_core.calibrate_fit(str(path)), encoding="utf-8")
    cm = _core.CostModel(
        str(ROOT / "models" / MODEL / "config.json"), str(MACHINE), "{}", str(fitted)
    )
    steps = []
    for p in points(uniform(rows, "fit", omit)):
        contexts = [p.isl + p.osl / 2] * p.concurrency
        state = json.dumps(dict(contexts=contexts, source_engine=p.engine))
        tick = json.loads(cm.step(public._plan(p, "unified"), state))
        assert tick["feasible"]
        (device,) = tick["stage_times"]
        assert math.isclose(tick["cycle"], device + tick["t_cpu"])
        steps.append(dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=device))
    write(folder / "measurements.yaml", dict(**base, steps=steps))


def predict(calibration):
    predictor = _FilePredictor(machine.load(MACHINE).data, calibration, HOST)
    inputs = points(dict(**s, value=math.nan) for s in specs("hold"))
    return {p.id: predictor.predict(p, np.zeros(0)) for p in inputs}


def freeze(where):
    predictions = predict(where / CAL)
    assert len(predictions) == 18 and all(0 < p < 1 for p in predictions.values())
    with (where / "predictions.json").open("x", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, allow_nan=False)
        f.write("\n")


def train(raw, where, omit=None):
    kit(where, raw, omit)
    cal = _core.calibrate_fit(str(where / "measurements.yaml"))
    (where / CAL).write_text(cal, encoding="utf-8")
    return predict(where / CAL)


def score_check():
    reference = json.loads((HERE / "frozen" / "predictions.json").read_text("utf-8"))
    raw, _ = read_split(HERE / "fit", "fit")
    with TemporaryDirectory() as tmp:
        regenerated = train(raw, Path(tmp))
    for candidate in (regenerated, predict(HERE / "frozen" / CAL)):
        assert candidate.keys() == reference.keys()
        assert all(math.isclose(v, candidate[k], rel_tol=1e-8) for k, v in reference.items())
    return reference


def heldout(dest, revision):
    assert re.fullmatch("[0-9a-f]{40}", revision)
    rows, date = read_split(HERE / "hold", "hold")
    source = dict(
        url=f"{BASE_URL}/{revision}/experiments/metal_batch_lengths/hold",
        kind="open-benchmark",
        date=date,
        evidence="raw-file",
    )
    write(dest, dict(points=[dict(**p, source=source, unit="s") for p in uniform(rows, "hold")]))


def main():
    if not __debug__:
        raise SystemExit("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="action", required=True)
    for action in ["kit", "freeze", "heldout"]:
        cmd = cli.add_parser(action)
        cmd.add_argument("path", type=Path)
        if action == "heldout":
            cmd.add_argument("revision")
    args = parser.parse_args()
    if args.action == "kit":
        args.path.mkdir(parents=True, exist_ok=True)
        kit(args.path, read_split(HERE / "fit", "fit")[0])
    elif args.action == "freeze":
        freeze(args.path)
    else:
        score_check()
        heldout(args.path, args.revision)


if __name__ == "__main__":
    main()

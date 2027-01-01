"""Rebuild the prospective score and the paired mixed-length diagnostic."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from length_plan import BATCHES, BLOCKS, HERE, MIXED, STEPS, read_split
from length_replay import predict, score_check, train, uniform


def mixed(rows):
    """Contrast three matched window means *inside* each block, in microseconds."""
    times = {
        (r["block"], r["batch"], r["live"], bool(r["swing"])): sum(r["ns"]) / (1000 * STEPS)
        for r in rows
    }
    assert len(times) == len(rows)
    for b in BATCHES["hold"]:
        for live in MIXED:
            a, z, ratio = [], [], []
            for k in range(BLOCKS):
                test = times[k, b, live, True]
                center = times[k, b, live, False]
                long = times[k, b, live + 512, False]
                a.append(abs(test - center))
                z.append(abs(test - long))
                ratio.append(test / center)
            gap = [x - y for x, y in zip(a, z, strict=True)]
            yield (
                b,
                live,
                median(ratio),
                median(a),
                median(z),
                median(gap),
                median(gap[::2]),
                median(gap[1::2]),
                sum(d > 0 for d in gap),
            )


def errors(observed, preds):
    assert len(observed) == len(preds) == 18
    return [100 * (preds[p["id"]] / p["value"] - 1) for p in observed]


def scores(fit, hold):
    raw = predict(None)
    for omit in [None, *range(BLOCKS // 2)]:
        if omit is None:
            pr = score_check()
        else:
            with TemporaryDirectory() as tmp:
                pr = train(fit, Path(tmp), omit)
        obs = uniform(hold, "hold", omit)
        err = errors(obs, pr)
        unc = errors(obs, raw)
        if omit is None:
            print("B live observed-ms predicted-ms signed-error-% uncal-error-%")
            for p, e, u in zip(obs, err, unc, strict=True):
                print(
                    p["concurrency"],
                    p["isl"],
                    f"{1e3 * p['value']:.4f}",
                    f"{1e3 * pr[p['id']]:.4f} {e:+.2f} {u:+.2f}",
                )
        label = "full" if omit is None else f"omit {omit * 2},{omit * 2 + 1}"
        print(
            label,
            "median, max, uncal. median (%):",
            f"{median(map(abs, err)):.3f} {max(map(abs, err)):.3f} {median(map(abs, unc)):.3f}",
        )


def details(rows, split):
    print(
        split,
        len(rows) * STEPS,
        "steps,",
        sum(r["repeat"] for r in rows),
        "logit vectors,",
        sum(r["different"] for r in rows),
        "unequal entries, max abs",
        max(r["max_abs"] for r in rows),
        "changed top tokens",
        sum(r["top_changes"] for r in rows),
    )
    print("block medians over the same uniform grid (ms)")
    print(
        *(
            round(
                median(
                    sum(r["ns"]) / (STEPS * 1e6) for r in rows if r["block"] == k and not r["swing"]
                ),
                3,
            )
            for k in range(BLOCKS)
        )
    )


def main():
    if not __debug__:
        raise SystemExit("Enable assertions.")
    fit, _ = read_split(HERE / "fit", "fit")
    hold, _ = read_split(HERE / "hold", "hold")
    details(fit, "fit")
    details(hold, "hold")
    scores(fit, hold)
    print("B live mixed/mean to-mean to-long gap even-gap odd-gap long-wins (us)")
    for b, live, ratio, *rest, wins in mixed(hold):
        print(b, live, f"{ratio:.4f}", *(f"{v:.1f}" for v in rest), wins)


if __name__ == "__main__":
    main()

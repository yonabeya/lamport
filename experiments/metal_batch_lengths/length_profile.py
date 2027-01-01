"""Reduce the fresh MPS FP16 captures using the M5 Pro probe's original grid."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import yaml
from length_plan import HERE, HOST, ROOT

sys.path.insert(0, str(ROOT))
from experiments.m5_pro import replay as mps

MACHINE = ROOT / "machines" / f"{HOST}.yaml"
DEVICE = HERE / "device"


def collect(directory):
    caps, reads, systems = [], [], set()
    times = {key: [] for key in mps.GRID}
    for run in range(3):
        doc = json.loads((directory / f"run-{run}.json").read_text("utf-8"))
        assert (doc["run"], doc["warmups"]) == (run, 3)
        assert (doc["gpu"], doc["gpu_cores"], doc["devices"]) == ("Apple M5 Ultra", 80, 1)
        assert doc["unified"] is True and doc["physical"] == 96 << 30
        assert 0 < doc["recommended"] < doc["physical"]
        caps.append(doc["recommended"])
        systems.add(doc["os"])
        grid = mps.GRID
        order = [grid[(5 * i + 6 * run) % len(grid)] for i in range(len(grid))]
        for key, row in zip(order, doc["samples"], strict=True):
            assert row["case"] == key
            mps.validate(row)
            samples = row["ns"][3:]
            times[key].append(median(samples))
            if key.startswith("read-"):
                size = int(key.split("-")[1]) << 20
                reads.extend(dict(tier="unified", bytes=size, seconds=t / 1e9) for t in samples)
    assert len(systems) == 1 and len(reads) == 99
    ns = {key: int(median(v)) for key, v in times.items()}
    return min(caps), ns, reads


def source(detail):
    return dict(
        ref=f"experiments/metal_batch_lengths/device/run-*.json. {detail}",
        confidence="measured",
    )


def document(capacity, ns):
    bw, peak, eff = mps.fit(ns)
    device = dict(
        paths=[
            dict(
                id="soc",
                read_bytes_per_s=bw,
                source=source("Metal read-320. Logical input bytes per GPU second."),
            )
        ],
        tiers=[
            dict(
                name="unified",
                kind="lpddr",
                path="soc",
                capacity_bytes=capacity,
                kv_formats=["fp16"],
                uses=["weights", "kv", "scratch"],
                source=source("Minimum recommendedMaxWorkingSetSize on one shared GPU."),
            )
        ],
        compute=dict(
            peak_flops_per_s={"fp16": float(peak)},
            efficiency=eff,
            source=source(
                "experiments/m5_pro/replay.py fit on fresh MPS FP16 operations. "
                "Best measured dense rate. Group work per GPU second divided by that rate."
            ),
        ),
    )
    package = dict(
        level="package",
        devices=1,
        bytes_per_s=0,
        hop_ns=0,
        source=source("One visible GPU. No inter-device communication."),
    )
    return {
        "schema": "machine-v1",
        "name": HOST,
        "description": "Apple M5 Ultra, 80 GPU cores, 96 GiB unified. Resident Metal/MPS FP16.",
        "cost_kind": "layerwise",
        "device_count": 1,
        "device": device,
        "topology": [package],
        "capabilities": {"hal_level": 0, "decode_from_host": False},
        "source": source(
            "Metal GPU identity and system_profiler core count. See length_profile.py."
        ),
    }


def check(directory=DEVICE, write=False):
    cap, ns, reads = collect(directory)
    doc = document(cap, ns)
    raw = yaml.safe_dump(doc, sort_keys=False).encode("utf-8")
    if write:
        with MACHINE.open("xb") as f:
            f.write(raw)
    assert raw == MACHINE.read_bytes()
    return reads


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=DEVICE, type=Path)
    parser.add_argument("--write", action="store_true", help="Create a new profile if absent")
    args = parser.parse_args()
    print(f"Validated {len(check(args.directory, args.write))} reads, {MACHINE.name}")

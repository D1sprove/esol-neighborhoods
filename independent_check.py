"""Uncapped, independent full-sort audit. Run after million_check.py.

Computes intersection and union popcounts from the fixed-width binary file
without calling RDKit, the blockwise search implementation or its verifier.
This verifies the ordered answers, not preprocessing or memory ceilings.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CACHE = ROOT / "data" / "guacamol-dense.bin"
RECORD = np.dtype([("group", "<u4"), ("fp", "<u8", 32)])
N, Q, K, TILE = 1_000_000, 32, 5, 8192


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def full_sort(queries, library):
    hits = []
    shared = []
    ties_a = ties_b = 0
    groups = library["group"]
    for query in queries:
        scores = np.empty(len(library), dtype=np.float64)
        for i in range(0, len(library), TILE):
            rows = library["fp"][i:i + TILE]
            both = np.bitwise_count(rows & query["fp"]).sum(axis=1)
            either = np.bitwise_count(rows | query["fp"]).sum(axis=1)
            if np.any(either == 0):
                raise ValueError("Zero Tanimoto denominator in benchmark")
            scores[i:i + TILE] = both / either
        # Ties retain the increasing, zero-based library IDs.
        order = np.argsort(-scores, kind="stable")
        def hit(j):
            return (-float(scores[j]), int(j), int(groups[j]))
        a = [hit(j) for j in order[:K]]
        reps = {}
        for j in order:
            gid = int(groups[j])
            if gid not in reps:
                reps[gid] = hit(j)
                if len(reps) == K + 1:
                    break
        b = list(reps.values())
        if len(b) < K + 1:
            raise ValueError("Need six distinct scaffolds for the tie diagnostic")
        ties_a += int(scores[order[K - 1]] == scores[order[K]])
        ties_b += int(b[K - 1][0] == b[K][0])
        hits.append([a, b[:K]])
        shared.append(len(set(a) & set(b[:K])))
    return hits, shared, ties_a, ties_b


def main():
    setup = read_json("large_setup.json")
    size = CACHE.stat().st_size
    with CACHE.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if size != RECORD.itemsize * (Q + N) or digest != setup["sha256"]:
        raise ValueError("Unexpected fingerprint cache")
    fp = np.memmap(CACHE, dtype=RECORD, mode="r")
    hits, shared, ties_a, ties_b = full_sort(fp[:Q], fp[Q:])
    signature = hashlib.sha256(json.dumps(hits).encode()).hexdigest()
    checked = []
    for block, name in [(1024, "limited_scan_small.json"), (4096, "limited_scan.json")]:
        ref = read_json(name)
        expected = dict(n=N, queries=Q, k=K, pairs_per_scan=N * Q,
                        file_bytes=size, verified=Q, block=block, shared=sum(shared),
                        signature=signature, verifier="separate-lanes")
        for field, value in expected.items():
            if ref.get(field) != value:
                raise AssertionError(f"{name} disagrees on {field}")
        checked.append(block)
    import csv
    with (OUT / "memory_grid.csv").open(encoding="utf8") as f:
        grid = list(csv.DictReader(f))
    required = {(0, 1024), (0, 4096)} if grid[0]["cap_mib"] == "0" else {
        (cap, block) for cap in (48, 96) for block in (1024, 4096)}
    if len(grid) != len(required) or {(int(row["cap_mib"]), int(row["block"])) for row in grid} != required:
        raise AssertionError("Missing or duplicate block/cap combination")
    for row in grid:
        if (row["signature"] != signature or int(row["verified"]) != Q
                or row["verifier"] != "separate-lanes"):
            raise AssertionError("Configuration differs from full sort")
    summary = dict(matching_configurations=len(grid), n=N, queries=Q, k=K, pairs=N * Q, cache_sha256=digest,
                   signature=signature, matching_blocks=checked, shared=sum(shared),
                   equal_lists=shared.count(K), ties_at_k_A=ties_a, ties_at_k_B=ties_b,
                   method="NumPy popcount and stable full sort", memory_capped=False)
    (OUT / "independent_check.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print("PASS: independent full sort agrees with all configurations.")
    print(summary)


if __name__ == "__main__":
    main()

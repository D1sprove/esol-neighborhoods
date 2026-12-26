"""Local check: python stream_topk.py demo
Streaming protocol (POSIX): python stream_topk.py emit | python stream_topk.py mapper |
    LC_ALL=C sort | python stream_topk.py reducer
Each input line contains [training_block, queries]. Each row is [id, smi, scaffold, fold].
Each output line is query_id TAB [ordinary, diverse], with [similarity, id, scaffold] hits.
"""
import csv
import json
import sys
from itertools import groupby
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
K, BLOCK = 5, 128


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def reference():
    return {int(r["id"]): r for r in read_rows("predictions.csv")
            if r["split"] == "scaffold" and r["seed"] == "2026"}


def emit(ref):
    rows = sorted([int(r["id"]), r["smi"], r["scaffold"], int(ref[int(r["id"])]["fold"])]
                  for r in read_rows("molecules.csv"))
    for fold in range(1, 6):
        train = [r for r in rows if r[3] != fold]
        queries = [r for r in rows if r[3] == fold]
        for start in range(0, len(train), BLOCK):
            yield json.dumps([train[start:start + BLOCK], queries])


def top(hits, distinct):
    # A discarded representative already trails K different scaffolds in this
    # block. Their global representatives can only be better, so it cannot win.
    kept, seen = [], set()
    for hit in sorted(hits, key=lambda h: (-h[0], h[1])):
        if distinct and hit[2] in seen:
            continue
        kept.append(hit)
        seen.add(hit[2])
        if len(kept) == K:
            break
    return kept


def encode(key, lists):
    return str(key) + "\t" + json.dumps(lists, separators=(",", ":"))


def mapper(lines):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(row):
        return gen.GetFingerprint(Chem.MolFromSmiles(row[1]))

    for line in lines:
        train, queries = json.loads(line)
        fingerprints = [fp(r) for r in train]
        for q in queries:
            scores = DataStructs.BulkTanimotoSimilarity(fp(q), fingerprints)
            hits = [[s, r[0], r[2]] for s, r in zip(scores, train)]
            yield encode(q[0], [top(hits, False), top(hits, True)])


def reducer(lines):
    for key, group in groupby(lines, key=lambda line: line.split("\t", 1)[0]):
        ordinary, diverse = [], []
        for line in group:
            a, b = json.loads(line.split("\t", 1)[1])
            ordinary = top(ordinary + a, False)
            diverse = top(diverse + b, True)
        yield encode(key, [ordinary, diverse])


def demo():
    ref = reference()
    inputs = list(emit(ref))
    sizes = [(len(t), len(q)) for t, q in map(json.loads, inputs)]
    mapped = sorted(mapper(inputs))  # local simulation of the key shuffle
    counts = [0, 0]
    for line in mapped:
        for j, hits in enumerate(json.loads(line.split("\t", 1)[1])):
            if len(hits) > K:
                raise ValueError("Too many hits per block")
            counts[j] += len(hits)
    seen, matches = set(), 0
    for line in reducer(mapped):
        key, data = line.split("\t", 1)
        i = int(key)
        if i in seen:
            raise ValueError(f"Duplicate output key {i}")
        seen.add(i)
        actual = [[hit[1] for hit in hits] for hits in json.loads(data)]
        expected = [list(map(int, ref[i][field].split())) for field in
                    ("ordinary_ids", "diverse_ids")]
        matches += actual == expected
    if seen != set(ref) or matches != 801 or len(mapped) != sum(q for _, q in sizes):
        raise ValueError(f"Only {matches} exact matches, {len(seen)} distinct query IDs")
    stats = dict(mode="local_streaming_simulation", split="scaffold", seed=2026,
                 k=K, block_size=BLOCK, training_blocks=len(inputs),
                 similarity_pairs=sum(t*q for t, q in sizes), mapper_rows=len(mapped),
                 max_candidate_slots=2*K*len(mapped), ordinary_sent=counts[0],
                 diverse_sent=counts[1], total_sent=sum(counts),
                 reducer_rows=len(seen), exact_matches_both_lists=matches)
    result = json.dumps(stats, indent=2)
    (RESULTS / "stream_check.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "demo":
        demo()
    elif mode in ("emit", "mapper", "reducer"):
        lines = {"emit": lambda: emit(reference()), "mapper": lambda: mapper(sys.stdin),
                 "reducer": lambda: reducer(sys.stdin)}[mode]()
        for record in lines:
            print(record)
    else:
        sys.exit("Usage: python stream_topk.py {demo|emit|mapper|reducer}")
